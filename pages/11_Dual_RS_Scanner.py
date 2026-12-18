import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

from dual_rs_engine import (SIGNALS, benchmark_sessions, classify_history, clean_close,
                            relative_series, week_cutoff)

st.set_page_config(page_title="Dual RS Scanner", page_icon="📊", layout="wide")

BENCHMARK = "^NSEI"
CONSTITUENT_URLS = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://www.nseindia.com/content/indices/ind_nifty500list.csv",
)
BATCH = 40


def parse_universe(data):
    cols = {str(c).strip().casefold(): c for c in data.columns}
    if "symbol" not in cols:
        raise ValueError("CSV must contain a Symbol column from the NIFTY 500 constituent list.")
    symbols = data[cols["symbol"]].astype(str).str.strip().str.upper().str.replace(r"\.NS$", "", regex=True)
    valid = symbols.str.fullmatch(r"[A-Z0-9&.-]+") & ~symbols.isin(["NAN", "NONE", "SYMBOL"])
    out = pd.DataFrame({"Symbol": symbols, "Industry": data[cols["industry"]].fillna("Unknown")
                        if "industry" in cols else "Unknown"})
    out = out[valid].drop_duplicates("Symbol").reset_index(drop=True)
    if not 490 <= len(out) <= 510:
        raise ValueError(f"Expected a complete NIFTY 500 list; found {len(out)} valid unique symbols.")
    out["Ticker"] = out["Symbol"] + ".NS"
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def load_universe():
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*",
               "Referer": "https://www.niftyindices.com/"}
    failures = []
    for url in CONSTITUENT_URLS:
        try:
            response = requests.get(url, headers=headers, timeout=12)
            response.raise_for_status()
            return parse_universe(pd.read_csv(io.StringIO(response.text))), url
        except Exception as exc:
            failures.append(type(exc).__name__)
    raise RuntimeError("Official constituent list could not be retrieved (" + ", ".join(failures) + ").")


@st.cache_data(ttl=900, show_spinner=False)
def download_closes(symbols):
    # Close is split-adjusted by Yahoo but not dividend-adjusted; do not compare
    # dividend-adjusted stock data to a price-only benchmark by default.
    kwargs = dict(tickers=list(symbols), period="3y", interval="1d", auto_adjust=False,
                  group_by="ticker", progress=False, threads=8)
    try:
        raw = yf.download(**kwargs, timeout=20)
    except TypeError:
        raw = yf.download(**kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame()
    result = {}
    for ticker in symbols:
        try:
            if not isinstance(raw.columns, pd.MultiIndex):
                if len(symbols) != 1:
                    continue
                close = raw["Close"]
            elif ticker in raw.columns.get_level_values(0):
                close = raw[ticker]["Close"]
            elif ticker in raw.columns.get_level_values(-1):
                close = raw.xs(ticker, axis=1, level=-1)["Close"]
            else:
                continue
            if not isinstance(close, pd.Series):
                continue
            series = clean_close(close)
            if not series.empty:
                result[ticker] = series
        except (KeyError, ValueError, TypeError):
            continue
    return pd.DataFrame(result).sort_index()


def scan(universe, preview):
    cutoff = week_cutoff(preview=preview)
    confirmed_cutoff = week_cutoff()
    b = download_closes((BENCHMARK,))
    if b.empty or BENCHMARK not in b:
        raise RuntimeError("NIFTY 50 benchmark history unavailable. Try refreshing later.")
    nifty = b[BENCHMARK].dropna()
    sessions = benchmark_sessions(nifty, cutoff)
    if len(sessions) < 54 or cutoff not in sessions.index or pd.isna(sessions.loc[cutoff]):
        raise RuntimeError("Latest requested NIFTY 50 week or its historical data is unavailable. No signals generated.")
    # Prevent a delayed midweek/Friday-morning feed from being passed off as
    # finalized when the clock has passed the selected week cutoff. A public
    # holiday may legitimately produce a Thursday or Wednesday close.
    as_of = pd.Timestamp(sessions.loc[cutoff])
    if (cutoff - as_of).days > 3 and cutoff <= confirmed_cutoff:
        raise RuntimeError("Benchmark's last trading session is unusually early for this week; final signals withheld.")
    mode = "PROVISIONAL" if cutoff > confirmed_cutoff else "CONFIRMED"
    rows, histories = [], {}
    progress = st.progress(0, text="Loading stock prices…")
    try:
        for offset in range(0, len(universe), BATCH):
            block = universe.iloc[offset:offset+BATCH]
            try:
                prices = download_closes(tuple(block["Ticker"]))
            except Exception:
                prices = pd.DataFrame()
            for _, item in block.iterrows():
                sym, ticker = item["Symbol"], item["Ticker"]
                row = {"Symbol": sym, "Industry": item["Industry"], "Signal": "DATA UNAVAILABLE",
                       "Close": np.nan, "RS 16W": np.nan, "RS 52W": np.nan,
                       "Last Signal": "", "Signal Week": "", "30W SMA": "N/A",
                       "Week Ending": cutoff.date().isoformat(),
                       "Price As Of": "", "Mode": mode,
                       "Chart": "https://www.tradingview.com/chart/?symbol=NSE:" + requests.utils.quote(sym, safe="")}
                if ticker in prices:
                    hist = classify_history(relative_series(prices[ticker].dropna(), nifty, sessions))
                    histories[sym] = hist
                    last = hist.iloc[-1]
                    for key in ("Signal", "Close", "RS 16W", "RS 52W", "Last Signal"):
                        row[key] = last[key]
                    if pd.notna(last["Close"]):
                        row["Price As Of"] = as_of.date().isoformat()
                    if pd.notna(last["Signal Week"]):
                        row["Signal Week"] = last["Signal Week"].date().isoformat()
                    if pd.notna(last["SMA 30W"]) and pd.notna(last["Close"]):
                        row["30W SMA"] = "Above" if last["Close"] > last["SMA 30W"] else (
                            "Below" if last["Close"] < last["SMA 30W"] else "At")
                rows.append(row)
            done = min(offset+BATCH, len(universe))
            progress.progress(done/len(universe), text=f"Scanned {done} / {len(universe)} stocks")
    finally:
        progress.empty()
    return pd.DataFrame(rows), histories, cutoff, as_of, mode


st.title("Dual Relative Strength Scanner")
st.caption("NIFTY 500 · Weekly close · NSE:NIFTY benchmark · 16W and 52W comparative RS")
with st.expander("Strategy rules and data method"):
    st.markdown("""
- **FRESH BUY:** both RS values turn positive after a non-bullish state.
- **HOLD:** both RS values remain positive.
- **FRESH SELL:** either RS becomes negative after a bullish state.
- **WAIT:** one is negative; **AVOID:** both negative, without a fresh exit.
- **NEUTRAL:** exactly zero, without a negative reading; zero alone does not trigger an entry or exit.
- **DATA UNAVAILABLE:** missing required prices or insufficient history; no inferred signal across gaps.

RS(n) = (Stock close / Stock close n weeks ago) / (NIFTY close / NIFTY close n weeks ago) − 1.

The first valid historical observation establishes a baseline, not a new trade.
A 30-week SMA comparison is shown for reference only. It does not change your RS signals.
Prices come from Yahoo Finance daily closes, aligned with the benchmark's final trading session each week. They may differ from TradingView because of vendor adjustments or delays. Confirm weekly close and your risk management rules before trading.
""")
try:
    universe, source = load_universe()
except Exception as exc:
    st.warning(str(exc))
    st.markdown("[Download official NIFTY 500 constituent CSV](https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv) and upload it to scan.")
    upload = st.file_uploader("NIFTY 500 constituents CSV", type=["csv"])
    if upload is None:
        st.stop()
    try:
        universe = parse_universe(pd.read_csv(upload))
        source = "User-supplied CSV (check membership is current)"
    except Exception as err:
        st.error(str(err))
        st.stop()

st.caption(f"Constituents: {len(universe)} unique symbols · Source: {source}")
settings1, settings2 = st.columns([2, 1])
with settings1:
    mode_choice = st.radio("Weekly candle", ["Completed week (confirmed)", "Current week (preview)"], horizontal=True)
with settings2:
    refresh = st.button("Clear cached prices", help="Use before rerunning if the market has just closed.")
    if refresh:
        download_closes.clear()
        load_universe.clear()
        st.session_state.pop("dual_rs_result", None)
        st.rerun()

if st.button(f"Run scan on all {len(universe)} stocks", type="primary", use_container_width=True):
    st.session_state.pop("dual_rs_result", None)
    try:
        st.session_state["dual_rs_result"] = scan(universe, mode_choice.startswith("Current"))
        st.session_state["dual_rs_mode"] = mode_choice
    except Exception as exc:
        st.error(f"Scan stopped: {exc}")

if "dual_rs_result" not in st.session_state:
    st.info("Press Run scan to evaluate every constituent. A full scan may take several minutes.")
    st.stop()

results, histories, cutoff, as_of, mode = st.session_state["dual_rs_result"]
if st.session_state.get("dual_rs_mode") != mode_choice:
    st.warning("Displayed data is from the previous run. Run the scan again to apply the selected candle mode.")
st.caption(f"Week ending {cutoff:%d %b %Y} · Benchmark close date {as_of:%d %b %Y} · {mode} · Yahoo Finance")
if mode == "PROVISIONAL":
    st.warning("Current weekly candle is developing; signals may change before the market closes.")
elif cutoff != week_cutoff():
    st.warning("These results are from an earlier completed week. Run scan again to update.")

counts = results["Signal"].value_counts()
valid = len(results) - counts.get("DATA UNAVAILABLE", 0)
m = st.columns(5)
for col, label, value in zip(m, ["Fresh Buy", "Hold", "Fresh Sell", "Available", "Unavailable"],
    [counts.get("FRESH BUY", 0), counts.get("HOLD", 0), counts.get("FRESH SELL", 0),
     f"{valid}/{len(results)}", counts.get("DATA UNAVAILABLE", 0)]):
    col.metric(label, value)
if valid < len(results):
    st.warning(f"{len(results)-valid} stocks lack sufficient, aligned data. They are shown as unavailable rather than as trading signals.")

f1, f2, f3 = st.columns([1, 1, 1])
with f1:
    selected = st.multiselect("Signals", list(SIGNALS), default=[])
with f2:
    industries = st.multiselect("Industry", sorted(results["Industry"].astype(str).unique()))
with f3:
    query = st.text_input("Search symbol", placeholder="PERSISTENT")

shown = results.copy()
if selected:
    shown = shown[shown["Signal"].isin(selected)]
if industries:
    shown = shown[shown["Industry"].isin(industries)]
if query.strip():
    shown = shown[shown["Symbol"].str.contains(query.strip().upper(), regex=False)]
priority = {name: i for i, name in enumerate(SIGNALS)}
shown = shown.assign(_priority=shown.Signal.map(priority)).sort_values(
    ["_priority", "RS 16W", "RS 52W"], ascending=[True, False, False]).drop(columns="_priority")
st.caption(f"Showing {len(shown)} of {len(results)} scanned stocks")


def rs_color(value):
    if pd.isna(value) or value == 0:
        return ""
    return "color: #16a34a; font-weight: 600" if value > 0 else "color: #dc2626; font-weight: 600"


def signal_color(value):
    if value in ("FRESH BUY", "HOLD"):
        return "color: #16a34a; font-weight: 700"
    if value in ("FRESH SELL", "AVOID"):
        return "color: #dc2626; font-weight: 700"
    return ""


columns = ["Symbol", "Signal", "RS 16W", "RS 52W", "Close", "Last Signal", "Signal Week",
           "30W SMA", "Industry", "Mode", "Price As Of", "Week Ending", "Chart"]
styled = shown[columns].style.map(rs_color, subset=["RS 16W", "RS 52W"]).map(signal_color, subset=["Signal"])
st.dataframe(styled, hide_index=True, use_container_width=True, height=480, column_config={
    "RS 16W": st.column_config.NumberColumn("RS 16W", format="%.4f"),
    "RS 52W": st.column_config.NumberColumn("RS 52W", format="%.4f"),
    "Close": st.column_config.NumberColumn("Weekly Close", format="₹%.2f"),
    "Chart": st.column_config.LinkColumn("Chart", display_text="TradingView"),
})
e1, e2 = st.columns(2)
e1.download_button("Download filtered CSV", shown[columns].to_csv(index=False).encode("utf-8"),
                   "dual_rs_filtered.csv", "text/csv", use_container_width=True)
e2.download_button("Download complete scan CSV", results[columns].to_csv(index=False).encode("utf-8"),
                   "dual_rs_nifty500.csv", "text/csv", use_container_width=True)

if histories:
    st.subheader("Relative strength chart")
    options = sorted(histories)
    sym = st.selectbox("Stock", options, index=options.index("PERSISTENT") if "PERSISTENT" in options else 0)
    hist = histories[sym].dropna(subset=["RS 16W", "RS 52W"], how="all")
    if hist.empty:
        st.info("Insufficient historical weekly closes for this chart.")
    else:
        fig = go.Figure()
        for field, color in [("RS 16W", "#159657"), ("RS 52W", "#2563eb")]:
            fig.add_trace(go.Scatter(x=hist.index, y=hist[field], mode="lines", name=field,
                                     line=dict(color=color, width=2), connectgaps=False))
        fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af")
        for event, color, symbol in [("FRESH BUY", "#16a34a", "triangle-up"),
                                     ("FRESH SELL", "#dc2626", "triangle-down")]:
            dates = hist.index[hist.Signal == event]
            fig.add_trace(go.Scatter(x=dates, y=[0]*len(dates), mode="markers", name=event,
                                     marker=dict(color=color, symbol=symbol, size=11)))
        fig.update_layout(height=380, margin=dict(t=20, l=10, r=10, b=10),
                          hovermode="x unified", yaxis_title="Comparative RS", xaxis_title="Weekly close")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Chart uses the scan's selected price series and signal history, not live TradingView values.")
