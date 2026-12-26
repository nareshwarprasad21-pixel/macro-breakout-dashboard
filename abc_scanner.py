"""Daily ABC Bollinger Band/RSI scanner using the dashboard's shared OHLC engine."""
from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.parse import quote
import re

import numpy as np
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]
DEFAULTS = dict(left=2, right=2, min_gap=3, max_gap=40, tolerance=1.0,
                max_change=10.0, second_above_30=False, pairing="Nearest qualifying",
                rr=2.0, hold=30, cost=0.2)


def completed_daily(daily, now=None):
    """Validate raw OHLC and exclude today's developing NSE candle before 15:30 IST."""
    if daily is None or daily.empty or not set(OHLC).issubset(daily.columns):
        return pd.DataFrame(columns=OHLC)
    d = daily[OHLC].copy()
    idx = pd.to_datetime(d.index, errors="coerce")
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    d.index = idx.normalize()
    d = d.loc[~d.index.isna()].sort_index()
    d = d.loc[~d.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d = d.loc[(d > 0).all(axis=1) & (d.High >= d[["Open", "Close", "Low"]].max(axis=1))
              & (d.Low <= d[["Open", "Close"]].min(axis=1))]
    now = now or datetime.now(ZoneInfo("Asia/Kolkata"))
    today = pd.Timestamp(now.date())
    return d.loc[d.index <= today] if (now.hour, now.minute) >= (15, 30) else d.loc[d.index < today]


def indicators(d):
    d = d.copy()
    d["BB Mid"] = d.Close.rolling(20, min_periods=20).mean()
    sd = d.Close.rolling(20, min_periods=20).std(ddof=0)
    d["BB Lower"], d["BB Upper"] = d["BB Mid"] - 2 * sd, d["BB Mid"] + 2 * sd
    prices = d.Close.to_numpy(dtype=float)
    rsi = np.full(len(prices), np.nan)
    if len(prices) >= 15:
        change = np.diff(prices)
        gain, loss = np.maximum(change, 0), np.maximum(-change, 0)
        g, l = gain[:14].mean(), loss[:14].mean()
        for i in range(14, len(prices)):
            if i > 14:
                g, l = (13*g + gain[i-1])/14, (13*l + loss[i-1])/14
            rsi[i] = (50 if g == 0 else 100) if l == 0 else 100 - 100/(1 + g/l)
    d["RSI"] = rsi
    return d


def classify(change, tolerance, max_change):
    if abs(change) <= tolerance + 1e-9:
        return "B"
    if abs(change) > max_change + 1e-9:
        return None
    return "A" if change > 0 else "C"


def simulate(d, confirm, low1, low2, cfg):
    """Next open entry; no look-ahead. Worst-case stop first on same-bar collision."""
    stop = min(low1, low2)
    result = {"Entry Date": None, "Entry": np.nan, "Stop": stop, "Target": np.nan,
              "Exit Date": None, "Exit": np.nan, "Outcome": "Awaiting entry", "Net Return %": np.nan}
    i = confirm + 1
    if i >= len(d):
        return result
    entry = float(d.Open.iloc[i])
    result.update({"Entry Date": d.index[i].date(), "Entry": entry})
    if entry <= stop:
        result["Outcome"] = "Skipped: gap below stop"
        return result
    target = entry + (entry - stop)*cfg["rr"]
    result.update({"Target": target, "Outcome": "Open"})
    for j in range(i, min(i + cfg["hold"], len(d))):
        bar = d.iloc[j]
        if bar.Open <= stop:
            outcome, exit_price = "Stop", float(bar.Open)
        elif bar.Open >= target:
            outcome, exit_price = "Target", float(bar.Open)
        elif bar.Low <= stop:
            outcome, exit_price = "Stop", stop
        elif bar.High >= target:
            outcome, exit_price = "Target", target
        elif j == i + cfg["hold"] - 1:
            outcome, exit_price = "Time exit", float(bar.Close)
        else:
            continue
        result.update({"Exit Date": d.index[j].date(), "Exit": exit_price, "Outcome": outcome,
                       "Net Return %": (exit_price/entry - 1)*100 - cfg["cost"]})
        break
    return result


def detect_abc(daily, config=None):
    """Find strict OI pivots, and timestamp each signal on its confirmation candle."""
    cfg = {**DEFAULTS, **(config or {})}
    if cfg["min_gap"] > cfg["max_gap"] or cfg["tolerance"] > cfg["max_change"]:
        raise ValueError("Min gap must not exceed max gap; B tolerance must not exceed max change.")
    d = indicators(completed_daily(daily))
    if len(d) < 20 + cfg["right"]:
        return []
    low, close = d.Low.to_numpy(), d.Close.to_numpy()
    rsi, lower, upper = d.RSI.to_numpy(), d["BB Lower"].to_numpy(), d["BB Upper"].to_numpy()
    pivots, out = [], []
    left, right = cfg["left"], cfg["right"]
    for i in range(max(19, left), len(d)-right):
        if not (np.isfinite(rsi[i]) and np.isfinite(lower[i])):
            continue
        # Ties use the rightmost equal low, avoiding duplicate pivots.
        if not ((low[i-left:i] >= low[i]).all() and (low[i+1:i+right+1] > low[i]).all()):
            continue
        if lower[i] < close[i] < upper[i]:
            candidates = pivots[-1:] if cfg["pairing"] == "Previous pivot only" else reversed(pivots)
            for j in candidates:
                gap = i-j
                if gap > cfg["max_gap"]:
                    break
                if gap < cfg["min_gap"]:
                    continue
                if not (close[j] < lower[j] and rsi[j] < 30 and rsi[i] > rsi[j]
                        and (not cfg["second_above_30"] or rsi[i] > 30)):
                    continue
                change = (low[i]/low[j]-1)*100
                cls = classify(change, cfg["tolerance"], cfg["max_change"])
                if cls is None:
                    continue
                k = i + right
                out.append({
                    "Class": cls, "Bottom 1": d.index[j].date(), "Bottom 2": d.index[i].date(),
                    "Confirmed": d.index[k].date(), "Wick 1": float(low[j]), "Wick 2": float(low[i]),
                    "Wick Change %": float(change), "Close 1": float(close[j]), "Close 2": float(close[i]),
                    "Lower BB 1": float(lower[j]), "Lower BB 2": float(lower[i]), "Upper BB 2": float(upper[i]),
                    "RSI 1": float(rsi[j]), "RSI 2": float(rsi[i]), "Gap Sessions": gap,
                    "Signal Age": len(d)-1-k, "Data Through": d.index[-1].date(),
                    **simulate(d, k, low[j], low[i], cfg),
                })
                break
        pivots.append(i)
    return out


def normalize_symbol(value):
    return re.sub(r"\.NS$", "", re.sub(r"^NSE:", "", str(value).strip().upper()))


def csv_groups(file):
    """Read daily TradingView or multi-symbol OHLC CSV without invented observations."""
    frame = pd.read_csv(file)
    frame.columns = [str(x).strip().lower().lstrip("\ufeff") for x in frame.columns]
    date_col = "date" if "date" in frame else "time" if "time" in frame else None
    if date_col is None or not set(x.lower() for x in OHLC).issubset(frame.columns):
        raise ValueError("CSV must contain date (or time), open, high, low, close; symbol is optional.")
    values = frame[date_col]
    if pd.api.types.is_numeric_dtype(values):
        dates = pd.to_datetime(values, unit="s", errors="coerce")
    else:
        dates = pd.to_datetime(values, errors="coerce")
    frame.index = dates
    frame["symbol"] = frame["symbol"].map(normalize_symbol) if "symbol" in frame else normalize_symbol(file.name.rsplit(".", 1)[0])
    result = {}
    for symbol, group in frame.groupby("symbol"):
        if re.fullmatch(r"[A-Z0-9&._-]{1,32}", symbol):
            result[symbol] = completed_daily(group.rename(columns={x.lower(): x for x in OHLC}))
    if not result:
        raise ValueError("No valid NSE symbol groups found.")
    return result


def summary_table(result):
    rows = []
    for cls in ["All", "A", "B", "C"]:
        sub = result if cls == "All" else result[result.Class == cls]
        closed = sub[sub["Net Return %"].notna()]
        rows.append({"Class": cls, "Signals": len(sub), "Closed": len(closed),
                     "Target Hit": int((sub.Outcome == "Target").sum()),
                     "Stop Hit": int((sub.Outcome == "Stop").sum()),
                     "Time Exit": int((sub.Outcome == "Time exit").sum()),
                     "Open / Skipped": len(sub)-len(closed),
                     "Win Rate %": float((closed["Net Return %"] > 0).mean()*100) if len(closed) else np.nan,
                     "Avg Net Return %": float(closed["Net Return %"].mean()) if len(closed) else np.nan})
    return pd.DataFrame(rows)


def render_abc_page(load_nifty500, download_prices, extract_one):
    import streamlit as st

    st.title("📉 ABC Daily Scanner — BB Outside–Inside + RSI")
    st.caption("Nifty 500 · Daily · BB(20 SMA, 2 SD) · Wilder RSI(14), 70/30 · Closing-based OI; wick-based A/B/C")
    with st.expander("Mandatory setup rules", expanded=True):
        st.markdown(
            "| Condition | A class | B class | C class |\n|---|---|---|---|\n"
            "| First bottom | Close below lower BB | Close below lower BB | Close below lower BB |\n"
            "| Second bottom | Close strictly inside BB | Close strictly inside BB | Close strictly inside BB |\n"
            "| Wick low comparison | Higher low | Equal within tolerance | Lower low |\n"
            "| RSI at first / second pivot | Below 30 / higher | Below 30 / higher | Below 30 / higher |"
        )
        st.caption("Signal confirmed only after right-side daily candles close. RSI 70 is reference only; RSI is compared at price pivot candles.")
    mode = st.radio("Data source", ["Shared dashboard OHLC — Nifty 500", "Upload daily OHLC CSV"], horizontal=True, key="abc_source")
    selected = None
    uploads = None
    period = "5y"
    if mode.startswith("Shared"):
        try:
            universe = load_nifty500()
        except Exception as exc:
            st.error(f"Nifty 500 constituent list unavailable: {exc}")
            st.info("Switch to Upload daily OHLC CSV to scan your own historical data.")
            return
        a, b, c = st.columns(3)
        sectors = a.multiselect("Industry (optional)", sorted(universe["Industry"].dropna().unique()), key="abc_sector")
        size = b.selectbox("Universe size", ["All", 50, 100, 200], key="abc_size")
        period = c.selectbox("History", ["1y", "2y", "5y", "10y", "max"], index=2, key="abc_period")
        selected = universe[universe.Industry.isin(sectors)].copy() if sectors else universe.copy()
        if size != "All":
            selected = selected.head(size)
        st.caption(f"{len(selected)} constituent symbols selected. Current membership used historically causes survivorship bias.")
    else:
        uploads = st.file_uploader("Upload daily OHLC CSV (multiple allowed)", type="csv", accept_multiple_files=True, key="abc_upload")
        st.caption("Columns: symbol,date,open,high,low,close (symbol optional for ticker-named CSV; TradingView time column supported). Daily rows only.")
        st.download_button("CSV header template", "symbol,date,open,high,low,close\n", "abc_ohlc_template.csv", "text/csv", key="abc_template")
    with st.expander("Scanner parameters & backtest assumptions", expanded=True):
        a,b,c,d = st.columns(4)
        left = a.number_input("Pivot left", 1, 10, 2, key="abc_left")
        right = b.number_input("Pivot right", 1, 10, 2, key="abc_right")
        min_gap = c.number_input("Minimum bottom gap", 1, 150, 3, key="abc_min_gap")
        max_gap = d.number_input("Maximum bottom gap", 1, 250, 40, key="abc_max_gap")
        a,b,c = st.columns(3)
        tol = a.number_input("B equal low tolerance %", 0.0, 10.0, 1.0, 0.1, key="abc_tol")
        max_change = b.number_input("Max wick change %", 0.0, 100.0, 10.0, 0.5, key="abc_max_change")
        pairing = c.selectbox("Pairing", ["Nearest qualifying", "Previous pivot only"], key="abc_pairing")
        recover = st.checkbox("Require second RSI above 30", value=False, key="abc_recover")
        a,b,c = st.columns(3)
        rr = a.number_input("Target R multiple", 0.5, 10.0, 2.0, 0.5, key="abc_rr")
        hold = b.number_input("Maximum holding sessions", 1, 252, 30, key="abc_hold")
        cost = c.number_input("Round-trip cost %", 0.0, 5.0, 0.2, 0.05, key="abc_cost")
        st.caption("Independent long-trade simulation: next open after confirmation; stop = lower wick; target = entry + R × risk; gap fills at open; stop first if both hit on same bar. No portfolio allocation, taxes, liquidity or dividend model.")
    cfg = dict(left=int(left), right=int(right), min_gap=int(min_gap), max_gap=int(max_gap), tolerance=float(tol),
               max_change=float(max_change), pairing=pairing, second_above_30=recover, rr=float(rr), hold=int(hold), cost=float(cost))
    scope = tuple(selected.Ticker.tolist()) if selected is not None else tuple((f.name, f.size) for f in (uploads or []))
    valid = min_gap <= max_gap and tol <= max_change
    if not valid:
        st.error("Minimum gap must not exceed maximum gap, and tolerance must not exceed maximum wick change.")
    if st.button("Run ABC daily scan", type="primary", use_container_width=True, disabled=not valid, key="abc_run"):
        rows, errors, loaded, dates = [], [], 0, []
        requested = 0
        progress = st.progress(0, text="Preparing OHLC data…")

        def process(symbol, daily, company="", industry="", source="Shared Yahoo Finance OHLC"):
            nonlocal loaded
            try:
                daily = completed_daily(daily)
                if len(daily) < max(30, 20 + cfg["right"]):
                    raise ValueError("Insufficient valid completed daily OHLC")
                signals = detect_abc(daily, cfg)
                loaded += 1
                dates.append(daily.index[-1].date())
                url = "https://www.tradingview.com/chart/?symbol=" + quote("NSE:"+symbol, safe="") + "&interval=D"
                rows.extend({"Symbol": symbol, "Company": company, "Industry": industry,
                             "Source": source, "TradingView": url, **r} for r in signals)
            except Exception as exc:
                errors.append({"Symbol": symbol, "Error": str(exc)})

        if selected is not None:
            requested = len(selected)
            for start in range(0, requested, 50):
                batch = selected.iloc[start:start+50]
                tickers = batch.Ticker.tolist()
                try:
                    raw = download_prices(tickers, period=period)
                except Exception as exc:
                    errors.extend({"Symbol": r.Symbol, "Error": str(exc)} for r in batch.itertuples())
                    progress.progress(min(1.0, (start+len(batch))/max(1, requested)), text="Batch download failed; continuing…")
                    continue
                for i, (_, item) in enumerate(batch.iterrows(), start=start+1):
                    try:
                        daily = extract_one(raw, item.Ticker, len(tickers))
                        process(item.Symbol, daily, item["Company Name"], item.Industry)
                    except Exception as exc:
                        errors.append({"Symbol": item.Symbol, "Error": str(exc)})
                    progress.progress(i/max(1, requested), text=f"Scanning {i}/{requested}: {item.Symbol}")
        elif uploads:
            imported = {}
            for file in uploads:
                try:
                    for symbol, daily in csv_groups(file).items():
                        if symbol in imported:
                            imported[symbol] = pd.concat([imported[symbol], daily])
                        else:
                            imported[symbol] = daily
                except Exception as exc:
                    errors.append({"Symbol": file.name, "Error": str(exc)})
            requested = len(imported)
            for i, (symbol, daily) in enumerate(imported.items(), start=1):
                process(symbol, daily, source="Uploaded CSV")
                progress.progress(i/max(1, requested), text=f"Scanning {i}/{requested}: {symbol}")
        else:
            errors.append({"Symbol": "CSV", "Error": "No files uploaded"})
        progress.empty()
        result = pd.DataFrame(rows)
        if not result.empty:
            result = result.sort_values(["Confirmed", "Symbol"], ascending=[False, True])
        st.session_state["abc_result"] = {"data": result, "errors": errors, "requested": requested,
                                          "loaded": loaded, "dates": dates, "config": cfg, "source": mode, "period": period, "scope": scope}

    saved = st.session_state.get("abc_result")
    if saved is None:
        st.info("Run a scan to load real daily OHLC. No sample or fabricated signals are displayed.")
        return
    if saved["config"] != cfg or saved["source"] != mode or saved.get("scope") != scope or (selected is not None and saved["period"] != period):
        st.warning("Controls changed. Results below use the previous run settings; run again to apply changes.")
    a,b,c,d = st.columns(4)
    a.metric("Requested", saved["requested"]); b.metric("OHLC loaded", saved["loaded"])
    c.metric("Not loaded / invalid", max(0, saved["requested"]-saved["loaded"]))
    d.metric("Latest data", str(max(saved["dates"])) if saved["dates"] else "N/A")
    if saved["dates"]:
        st.caption(f"Last candle dates range from {min(saved['dates'])} to {max(saved['dates'])}. Latest signals use available sessions per symbol, not an exchange-calendar guarantee.")
    if saved["errors"]:
        with st.expander(f"Data errors ({len(saved['errors'])})", expanded=saved["loaded"] == 0):
            st.dataframe(pd.DataFrame(saved["errors"]), use_container_width=True, hide_index=True)
    if saved["loaded"] == 0:
        st.error("No usable OHLC loaded. No market conclusion can be drawn.")
        return
    data = saved["data"]
    if data.empty:
        st.info("No matching signals in the successfully loaded data under the run parameters.")
        return
    a,b,c = st.columns(3)
    view = a.selectbox("View", ["Latest", "Historical", "Backtest"], key="abc_view")
    classes = b.multiselect("Class", ["A", "B", "C"], default=["A", "B", "C"], key="abc_classes")
    recent = c.number_input("Latest N available sessions", 1, 60, 5, key="abc_latest")
    a,b,c = st.columns(3)
    symbol = a.text_input("Search NSE symbol", key="abc_symbol").strip().upper()
    start_date = b.date_input("Confirmed from", value=data.Confirmed.min(), key="abc_start")
    end_date = c.date_input("Confirmed through", value=data.Confirmed.max(), key="abc_end")
    show = data[data.Class.isin(classes) & data.Confirmed.between(start_date, end_date)].copy()
    if view == "Latest":
        show = show[show["Signal Age"] < recent]
    if symbol:
        show = show[show.Symbol.str.contains(symbol, regex=False)]
    stats = st.columns(3)
    for col, cls in zip(stats, ["A", "B", "C"]):
        col.metric(f"{cls} Class", int((show.Class == cls).sum()))
    if view == "Backtest":
        st.caption(f"Run assumptions: {saved['config']['rr']}R · {saved['config']['hold']} sessions · {saved['config']['cost']}% round-trip cost. Win rate uses only closed trades with positive net return.")
        st.dataframe(summary_table(show), use_container_width=True, hide_index=True)
        cols = ["Symbol", "Class", "Confirmed", "Entry Date", "Entry", "Stop", "Target", "Exit Date", "Exit", "Outcome", "Net Return %", "TradingView"]
    else:
        cols = ["Symbol", "Class", "Bottom 1", "Bottom 2", "Confirmed", "Wick 1", "Wick 2",
                "Wick Change %", "Close 1", "Lower BB 1", "Close 2", "Lower BB 2", "Upper BB 2",
                "RSI 1", "RSI 2", "Gap Sessions", "Signal Age", "Data Through", "TradingView"]
    st.dataframe(show[cols], use_container_width=True, hide_index=True,
                 column_config={"TradingView": st.column_config.LinkColumn("Chart", display_text="Open daily chart")})
    st.download_button("Export filtered signals & trade audit CSV", show.to_csv(index=False).encode("utf-8"),
                       f"abc_{view.lower()}_signals.csv", "text/csv", key="abc_export")
    st.caption("Provider OHLC can be delayed, adjusted or unavailable; compare against TradingView before relying on a match. Screenshot labels were visually reviewed in the standalone scanner; exact historical OHLC validation remains outstanding.")
