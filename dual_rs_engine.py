"""Weekly comparative-strength calculations for the Dual RS scanner."""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGNALS = ("FRESH BUY", "HOLD", "FRESH SELL", "WAIT", "AVOID", "NEUTRAL", "DATA UNAVAILABLE")


def clean_close(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce").copy()
    dates = pd.DatetimeIndex(pd.to_datetime(values.index))
    # Yahoo daily bars carry local trading dates rather than UTC timestamps.
    values.index = dates.tz_localize(None).normalize()
    values = values[~values.index.duplicated(keep="last")].sort_index()
    return values.where(np.isfinite(values) & (values > 0)).dropna()


def week_cutoff(now=None, preview=False) -> pd.Timestamp:
    """Latest allowed W-FRI bucket, using India time and a post-close buffer."""
    stamp = pd.Timestamp.now(tz="Asia/Kolkata") if now is None else pd.Timestamp(now)
    stamp = stamp.tz_localize("Asia/Kolkata") if stamp.tzinfo is None else stamp.tz_convert("Asia/Kolkata")
    friday = stamp.tz_localize(None).to_period("W-FRI").end_time.normalize()
    if preview or stamp.tz_localize(None) >= friday + pd.Timedelta(hours=16):
        return friday
    return friday - pd.Timedelta(days=7)


def benchmark_sessions(nifty: pd.Series, cutoff: pd.Timestamp) -> pd.Series:
    """Weekly benchmark final trade dates; no fabricated or forward-filled data."""
    nifty = clean_close(nifty)
    days = pd.Series(nifty.index, index=nifty.index)
    sessions = days.resample("W-FRI").last()
    return sessions.loc[sessions.index <= cutoff]


def relative_series(stock: pd.Series, nifty: pd.Series, sessions: pd.Series) -> pd.DataFrame:
    """Match actual NSE sessions, then calculate RS at 16 and 52 weekly lags."""
    stock, nifty = clean_close(stock), clean_close(nifty)
    # Reindex on the benchmark's final trading session so a stale stock cannot
    # silently be compared to a fresh benchmark. Missing weeks remain missing.
    week_dates = pd.DatetimeIndex(sessions)
    s = pd.Series(stock.reindex(week_dates).to_numpy(), index=sessions.index)
    n = pd.Series(nifty.reindex(week_dates).to_numpy(), index=sessions.index)
    ratio = s / n
    frame = pd.DataFrame({"Close": s, "RS 16W": ratio / ratio.shift(16) - 1,
                          "RS 52W": ratio / ratio.shift(52) - 1})
    frame["SMA 30W"] = s.rolling(30, min_periods=30).mean()
    return frame.replace([np.inf, -np.inf], np.nan)


def classify_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Generate transitions, not repeated buys/sells; exact zero is neutral.

    A neutral value alone does not establish an entry/exit. Missing data
    resets the state; never infer fresh entries or exits across a data gap.
    The first valid observation is a baseline, not a historical trade.
    """
    active = None
    last_event = None
    dates, labels, events = [], [], []
    for date, row in frame.iterrows():
        a, b = row["RS 16W"], row["RS 52W"]
        if not (np.isfinite(a) and np.isfinite(b)):
            active = None
            last_event = None
            label = "DATA UNAVAILABLE"
        elif a > 0 and b > 0:
            label = "FRESH BUY" if active is False else "HOLD"
            active = True
        elif a < 0 or b < 0:
            if active is True:
                label = "FRESH SELL"
            elif a < 0 and b < 0:
                label = "AVOID"
            else:
                label = "WAIT"
            active = False
        else:
            label = "NEUTRAL"
            # At exact zero retain the previous known position state.
        if label in ("FRESH BUY", "FRESH SELL"):
            last_event = (label, date)
        labels.append(label)
        events.append(last_event[0] if last_event else "")
        dates.append(last_event[1] if last_event else pd.NaT)
    result = frame.copy()
    result["Signal"] = labels
    result["Last Signal"] = events
    result["Signal Week"] = pd.to_datetime(dates)
    return result
