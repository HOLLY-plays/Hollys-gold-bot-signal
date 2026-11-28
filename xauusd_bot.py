"""
XAUUSD signal bot for Telegram.

Strategy: 9/21 EMA crossover on 15m candles, filtered by RSI(14).
Stop loss = 1.5 x ATR, take profit = 3 x ATR (1:2 risk/reward).

Setup:
    pip install "python-telegram-bot[job-queue]" yfinance pandas
    export TELEGRAM_BOT_TOKEN="123456:ABC..."   (get it from @BotFather)
    python xauusd_bot.py

Commands: /start  /subscribe  /unsubscribe  /signal  /status

Not financial advice. Signals are automated and can be wrong.
"""
import asyncio
import json
import logging
import os
from pathlib import Path

import pandas as pd
import yfinance as yf
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
SYMBOL = "GC=F"          # gold futures (free data). Price differs slightly from spot XAUUSD.
INTERVAL = "15m"
CHECK_EVERY_SECONDS = 900
SUBS_FILE = Path("subscribers.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xauusd")


def load_subs() -> set:
    if SUBS_FILE.exists():
        return set(json.loads(SUBS_FILE.read_text()))
    return set()


def save_subs(subs: set) -> None:
    SUBS_FILE.write_text(json.dumps(sorted(subs)))


def compute_signal():
    """Return a dict describing the latest closed-candle state, with 'side' set on a fresh crossover."""
    df = yf.download(SYMBOL, period="5d", interval=INTERVAL, progress=False, auto_adjust=True)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()

    close = df["Close"]
    ema_fast = close.ewm(span=9, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)

    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - close.shift()).abs(),
         (df["Low"] - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Use the last CLOSED candle (-2); the final row is still forming.
    i, p = -2, -3
    entry = float(close.iloc[i])
    a = float(atr.iloc[i])
    r = float(rsi.iloc[i])
    crossed_up = ema_fast.iloc[p] <= ema_slow.iloc[p] and ema_fast.iloc[i] > ema_slow.iloc[i]
    crossed_down = ema_fast.iloc[p] >= ema_slow.iloc[p] and ema_fast.iloc[i] < ema_slow.iloc[i]

    side = None
    if crossed_up and r < 70:
        side = "BUY"
    elif crossed_down and r > 30:
        side = "SELL"

    sl = entry - 1.5 * a if side == "BUY" else entry + 1.5 * a
    tp = entry + 3.0 * a if side == "BUY" else entry - 3.0 * a

    return {
        "side": side,
        "time": str(df.index[i]),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "rsi": r,
        "atr": a,
        "trend": "up" if ema_fast.iloc[i] > ema_slow.iloc[i] else "down",
    }


def format_signal(s: dict) -> str:
    emoji = "🟢" if s["side"] == "BUY" else "🔴"
    return (
        f"{emoji} XAUUSD {s['side']}\n"
        f"Entry: {s['entry']:.2f}\n"
        f"Stop loss: {s['sl']:.2f}\n"
        f"Take profit: {s['tp']:.2f}\n"
        f"RSI: {s['rsi']:.1f} | ATR: {s['atr']:.2f}\n"
        f"Candle: {s['time']}\n\n"
        "Not financial advice. Manage your risk."
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "XAUUSD signal bot.\n"
        "/subscribe - get signals automatically\n"
        "/unsubscribe - stop signals\n"
        "/signal - current market state\n"
        "/status - bot info\n\n"
        "Signals are automated, not financial advice."
    )


async def subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs.add(update.effective_chat.id)
    save_subs(subs)
    await update.message.reply_text("Subscribed. You'll get a message on each new signal.")


async def unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs.discard(update.effective_chat.id)
    save_subs(subs)
    await update.message.reply_text("Unsubscribed.")


async def signal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = await asyncio.to_thread(compute_signal)
    if not s:
        await update.message.reply_text("No market data right now (market may be closed).")
    elif s["side"]:
        await update.message.reply_text(format_signal(s))
    else:
        await update.message.reply_text(
            f"No fresh signal. Trend: {s['trend']}, price {s['entry']:.2f}, RSI {s['rsi']:.1f}."
        )


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        f"Symbol: {SYMBOL}\nTimeframe: {INTERVAL}\n"
        f"Subscribers: {len(load_subs())}\nChecks every {CHECK_EVERY_SECONDS // 60} min."
    )


async def scheduled_check(context: ContextTypes.DEFAULT_TYPE):
    try:
        s = await asyncio.to_thread(compute_signal)
    except Exception:
        log.exception("Signal check failed")
        return
    if not s or not s["side"]:
        return
    if context.bot_data.get("last_sent") == s["time"]:
        return  # already sent for this candle
    context.bot_data["last_sent"] = s["time"]
    for chat_id in load_subs():
        try:
            await context.bot.send_message(chat_id, format_signal(s))
        except Exception:
            log.exception("Failed to send to %s", chat_id)


def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("subscribe", subscribe))
    app.add_handler(CommandHandler("unsubscribe", unsubscribe))
    app.add_handler(CommandHandler("signal", signal_cmd))
    app.add_handler(CommandHandler("status", status))
    app.job_queue.run_repeating(scheduled_check, interval=CHECK_EVERY_SECONDS, first=10)
    log.info("Bot running")
    app.run_polling()


if __name__ == "__main__":
    main()
