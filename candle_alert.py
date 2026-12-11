"""
Candle pattern alerts -> Telegram
Port of the Pine indicator "All candlestick patterns" (default settings).

Enabled patterns (same as the indicator's defaults):
  Abandoned Baby, Doji, Dragonfly Doji, Engulfing, Hammer
Only CLOSED candles are checked, so alerts never repaint.
"""
import os
import json
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

API_KEY = os.environ["TWELVE_DATA_KEY"]
TG_TOKEN = os.environ["TELEGRAM_TOKEN"]
TG_CHAT = os.environ["TELEGRAM_CHAT_ID"]

SYMBOL = os.environ.get("SYMBOL", "XAU/USD")
INTERVAL = os.environ.get("INTERVAL", "15min")
INTERVAL_MIN = int(INTERVAL.replace("min", ""))

# Same as the indicator's "Detect Trend Based On" input:
#   "SMA50" (default) | "SMA50_SMA200" | "NONE"
TREND_RULE = os.environ.get("TREND_RULE", "SMA50")

# Same as the indicator's "Pattern Type" input: "Bullish" | "Bearish" | "Both"
CANDLE_TYPE = os.environ.get("CANDLE_TYPE", "Both")

# Turn patterns on/off here (same as the indicator's checkboxes)
ENABLED = {
    "Abandoned Baby": True,
    "Doji": True,
    "Dragonfly Doji": True,
    "Engulfing": True,
    "Hammer": True,
}

# Indicator constants (unchanged)
C_LEN = 14
SHADOW_PERCENT = 5.0
SHADOW_EQUALS_PERCENT = 100.0
DOJI_BODY_PERCENT = 5.0
FACTOR = 2.0

STATE_FILE = "last_alert.json"
IST = timezone(timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------- data
def get_candles():
    r = requests.get(
        "https://api.twelvedata.com/time_series",
        params={
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "outputsize": 320,       # enough history for SMA200 / EMA warm-up
            "timezone": "UTC",
            "apikey": API_KEY,
        },
        timeout=30,
    )
    data = r.json()
    if "values" not in data:
        raise RuntimeError(f"Twelve Data error: {data}")
    df = pd.DataFrame(data["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df = df.sort_values("time").reset_index(drop=True)
    # drop the candle that is still forming
    now = datetime.now(timezone.utc)
    df = df[df["time"] + pd.Timedelta(minutes=INTERVAL_MIN) <= now].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- indicator logic
def sh(s, n):
    """Pine's series[n] (value n bars ago); missing history = False/NaN."""
    if s.dtype == bool:
        return s.shift(n, fill_value=False)
    return s.shift(n)


def compute_patterns(df):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    # ---- trend
    if TREND_RULE == "SMA50":
        sma50 = c.rolling(50).mean()
        down_trend = c < sma50
        up_trend = c > sma50
    elif TREND_RULE == "SMA50_SMA200":
        sma50 = c.rolling(50).mean()
        sma200 = c.rolling(200).mean()
        down_trend = (c < sma50) & (sma50 < sma200)
        up_trend = (c > sma50) & (sma50 > sma200)
    else:  # no detection
        down_trend = pd.Series(True, index=df.index)
        up_trend = pd.Series(True, index=df.index)

    # ---- candle parts
    body_hi = np.maximum(c, o)
    body_lo = np.minimum(c, o)
    body = body_hi - body_lo
    body_avg = body.ewm(span=C_LEN, adjust=False).mean()
    small_body = body < body_avg
    long_body = body > body_avg
    up_sh = h - body_hi
    dn_sh = body_lo - l
    has_up_sh = up_sh > SHADOW_PERCENT / 100 * body
    white = o < c
    black = o > c
    rng = h - l
    hl2 = (h + l) / 2

    with np.errstate(divide="ignore", invalid="ignore"):
        a = (np.abs(up_sh - dn_sh) / dn_sh * 100) < SHADOW_EQUALS_PERCENT
        b = (np.abs(dn_sh - up_sh) / up_sh * 100) < SHADOW_EQUALS_PERCENT
    shadow_equals = (up_sh == dn_sh) | (a & b)

    is_doji_body = (rng > 0) & (body <= rng * DOJI_BODY_PERCENT / 100)
    doji = is_doji_body & shadow_equals
    dragonfly = is_doji_body & (up_sh <= body)
    gravestone = is_doji_body & (dn_sh <= body)

    # ---- patterns: name -> (direction, boolean series)
    p = {}

    p["Doji"] = ("Neutral", doji & ~dragonfly & ~gravestone)

    p["Dragonfly Doji"] = ("Bullish", dragonfly)

    p["Engulfing (Bullish)"] = ("Bullish",
        down_trend & white & long_body & sh(black, 1) & sh(small_body, 1)
        & (c >= sh(o, 1)) & (o <= sh(c, 1))
        & ((c > sh(o, 1)) | (o < sh(c, 1))))

    p["Engulfing (Bearish)"] = ("Bearish",
        up_trend & black & long_body & sh(white, 1) & sh(small_body, 1)
        & (c <= sh(o, 1)) & (o >= sh(c, 1))
        & ((c < sh(o, 1)) | (o > sh(c, 1))))

    p["Hammer"] = ("Bullish",
        small_body & (body > 0) & (body_lo > hl2)
        & (dn_sh >= FACTOR * body) & ~has_up_sh & down_trend)

    p["Abandoned Baby (Bullish)"] = ("Bullish",
        sh(down_trend, 2) & sh(black, 2) & sh(is_doji_body, 1)
        & (sh(l, 2) > sh(h, 1)) & white & (sh(h, 1) < l))

    p["Abandoned Baby (Bearish)"] = ("Bearish",
        sh(up_trend, 2) & sh(white, 2) & sh(is_doji_body, 1)
        & (sh(h, 2) < sh(l, 1)) & black & (sh(l, 1) > h))

    return p


def group_of(name):
    return name.split(" (")[0]


def wanted(name, direction):
    if not ENABLED.get(group_of(name), False):
        return False
    if direction == "Neutral" or CANDLE_TYPE == "Both":
        return True
    return direction == CANDLE_TYPE


# ---------------------------------------------------------------- state / telegram
def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def send_telegram(text):
    requests.post(
        f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
        data={"chat_id": TG_CHAT, "text": text},
        timeout=30,
    )


# ---------------------------------------------------------------- main
def main():
    df = get_candles()
    if len(df) < 60:
        print("Not enough closed candles")
        return

    patterns = compute_patterns(df)

    state = load_state()
    last_done = state.get("last_candle")  # ISO string of last checked candle open time

    # check every closed candle we haven't checked yet (max 4), so a late cron run misses nothing
    if last_done:
        new_idx = [i for i in range(len(df)) if df["time"].iloc[i].isoformat() > last_done]
    else:
        new_idx = [len(df) - 1]
    new_idx = new_idx[-4:]

    for i in new_idx:
        row = df.iloc[i]
        close_ist = (row["time"] + pd.Timedelta(minutes=INTERVAL_MIN)).tz_convert(IST)
        for name, (direction, series) in patterns.items():
            if bool(series.iloc[i]) and wanted(name, direction):
                emoji = {"Bullish": "🟢", "Bearish": "🔴"}.get(direction, "⚪")
                send_telegram(
                    f"{emoji} {name}\n"
                    f"{SYMBOL} {INTERVAL}\n"
                    f"Candle closed: {close_ist:%d %b %H:%M} IST\n"
                    f"O {row['open']} H {row['high']} L {row['low']} C {row['close']}"
                )
                print("Sent:", name, row["time"])

    state["last_candle"] = df["time"].iloc[-1].isoformat()
    save_state(state)


if __name__ == "__main__":
    main()
