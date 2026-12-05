import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

SECTORS = {
    # Core sectoral indices
    "NIFTY Auto": "^CNXAUTO",
    "NIFTY Bank": "^NSEBANK",
    "NIFTY Consumer Durables": "NIFTY_CONSR_DURBL.NS",
    "NIFTY Financial Services": "NIFTY_FIN_SERVICE.NS",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY Healthcare": "NIFTY_HEALTHCARE.NS",
    "NIFTY IT": "^CNXIT",
    "NIFTY Media": "^CNXMEDIA",
    "NIFTY Metal": "^CNXMETAL",
    "NIFTY Oil & Gas": "NIFTY_OIL_AND_GAS.NS",
    "NIFTY Pharma": "^CNXPHARMA",
    "NIFTY Private Bank": "NIFTY_PVT_BANK.NS",
    "NIFTY PSU Bank": "^CNXPSUBANK",
    "NIFTY Realty": "^CNXREALTY",

    # Broad sector / economy and high-priority thematic indices
    "NIFTY Commodities": "^CNXCMDT",
    "NIFTY Consumption": "^CNXCONSUM",
    "NIFTY Energy": "^CNXENERGY",
    "NIFTY Infrastructure": "^CNXINFRA",
    "NIFTY Services Sector": "^CNXSERVICE",
    "NIFTY Defence Basket": "DEFENCE_BASKET",
    "NIFTY India Digital": "NIFTY_IND_DIGITAL.NS",
    "NIFTY India Manufacturing": "NIFTY_INDIA_MFG.NS",
}
BENCHMARK = "^NSEI"
DEFENCE_TICKER = "DEFENCE_BASKET"
DEFENCE_CONSTITUENTS = [
    "HAL.NS", "BEL.NS", "SOLARINDS.NS", "BHARATFORG.NS", "MAZDOCK.NS",
    "BDL.NS", "COCHINSHIP.NS", "GRSE.NS", "DATAPATTNS.NS", "MTARTECH.NS",
    "BEML.NS", "ASTRAMICRO.NS", "PARAS.NS", "ZENTEC.NS", "DCXINDIA.NS",
    "DYNAMATECH.NS", "MIDHANI.NS", "IDEAFORGE.NS", "CYIENTDLM.NS",
]

def load_defence_basket(period):
    """Build a free equal-weight Defence basket from current constituents."""
    raw = yf.download(
        DEFENCE_CONSTITUENTS,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        return pd.Series(dtype=float, name=DEFENCE_TICKER)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.dropna(how="all")
    returns = prices.pct_change(fill_method=None)
    # Require at least half the basket to have a price on a date.
    minimum = max(3, len(DEFENCE_CONSTITUENTS) // 2)
    basket_returns = returns.mean(axis=1, skipna=True).where(returns.notna().sum(axis=1) >= minimum)
    first_valid = basket_returns.first_valid_index()
    if first_valid is None:
        return pd.Series(dtype=float, name=DEFENCE_TICKER)
    basket = (1.0 + basket_returns.loc[first_valid:].fillna(0.0)).cumprod() * 100.0
    basket.name = DEFENCE_TICKER
    return basket

def load_official_yahoo_defence(years):
    """Read the official index ticker through Yahoo's raw chart endpoint."""
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.DateOffset(years=max(2, years + 1))
    response = requests.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/NIFTY_IND_DEFENCE.NS",
        params={
            "period1": int(start.timestamp()),
            "period2": int(end.timestamp()),
            "interval": "1d",
            "events": "history",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    result = response.json().get("chart", {}).get("result") or []
    if not result:
        return pd.Series(dtype=float, name=DEFENCE_TICKER)
    item = result[0]
    timestamps = item.get("timestamp") or []
    quotes = (item.get("indicators", {}).get("quote") or [{}])[0]
    closes = quotes.get("close") or []
    if not timestamps or len(timestamps) != len(closes):
        return pd.Series(dtype=float, name=DEFENCE_TICKER)
    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
    series = pd.Series(pd.to_numeric(closes, errors="coerce"), index=dates, name=DEFENCE_TICKER)
    return series.dropna().sort_index().loc[lambda x: ~x.index.duplicated(keep="last")]

def load_official_nse_defence(years):
    """Fetch official NIFTY India Defence daily closes from NSE India."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/136 Safari/537.36",
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/reports-indices-historical-index-data",
    }
    session = requests.Session()
    session.get("https://www.nseindia.com/", headers=headers, timeout=15)

    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=max(2, years + 1))
    records = []
    cursor = start

    # NSE's historical endpoint is most reliable with roughly one-year chunks.
    while cursor <= end:
        chunk_end = min(cursor + pd.DateOffset(years=1) - pd.Timedelta(days=1), end)
        response = session.get(
            "https://www.nseindia.com/api/historical/indicesHistory",
            params={
                "indexType": DEFENCE_NSE_NAME,
                "from": cursor.strftime("%d-%m-%Y"),
                "to": chunk_end.strftime("%d-%m-%Y"),
            },
            headers=headers,
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        records.extend(payload.get("data", {}).get("indexCloseOnlineRecords", []))
        cursor = chunk_end + pd.Timedelta(days=1)

    if not records:
        return pd.Series(dtype=float, name=DEFENCE_TICKER)

    frame = pd.DataFrame(records)
    if "EOD_TIMESTAMP" not in frame or "EOD_CLOSE_INDEX_VAL" not in frame:
        return pd.Series(dtype=float, name=DEFENCE_TICKER)

    dates = pd.to_datetime(frame["EOD_TIMESTAMP"], errors="coerce", dayfirst=True)
    values = pd.to_numeric(
        frame["EOD_CLOSE_INDEX_VAL"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    series = pd.Series(values.to_numpy(), index=dates, name=DEFENCE_TICKER)
    return series[~series.index.isna()].dropna().sort_index().loc[lambda x: ~x.index.duplicated(keep="last")]

@st.cache_data(ttl=1200, show_spinner=False)
def load_weekly(years):
    """Download daily prices first, then build Friday weekly closes.

    Yahoo does not consistently return interval="1wk" history for newer Indian
    indices (notably NIFTY India Defence). Daily data is more complete and the
    local resample keeps every sector on the same weekly calendar.
    """
    tickers = [BENCHMARK] + [ticker for ticker in SECTORS.values() if ticker != DEFENCE_TICKER]
    period = {0.5:"1y", 1:"2y", 2:"3y", 3:"5y", 5:"10y"}.get(years, "5y")
    raw = yf.download(
        tickers,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    if raw.empty:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": BENCHMARK})

    # yfinance can omit a valid NSE index from a large multi-ticker request.
    # Retry every missing ticker individually so official indices such as
    # NIFTY India Defence remain official index data (no ETF proxy).
    missing = [ticker for ticker in tickers if ticker not in close.columns or close[ticker].dropna().empty]
    for ticker in missing:
        try:
            one = yf.download(
                ticker,
                period=period,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if one.empty:
                continue
            if isinstance(one.columns, pd.MultiIndex):
                one_close = one["Close"]
                one_close = one_close.iloc[:, 0] if isinstance(one_close, pd.DataFrame) else one_close
            else:
                one_close = one["Close"]
            one_close.name = ticker
            if ticker in close.columns:
                close[ticker] = one_close
            else:
                close = close.join(one_close, how="outer")
        except Exception:
            continue

    # The official Yahoo quote exists but its history is often empty. Use the
    # official NSE index-history endpoint—not an ETF—when that happens.
    # Free, transparent Defence proxy: equal-weight return basket of current
    # constituent stocks. This enables line chart and 4W/13W/26W/52W RS.
    try:
        defence = load_defence_basket(period)
        if not defence.empty:
            close = close.join(defence, how="outer")
    except Exception:
        pass

    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.sort_index()
    close = close.loc[close[BENCHMARK].notna()]
    dates = close.groupby(close.index.to_period("W-FRI")).apply(lambda x: x.index[-1])
    close = close.loc[list(dates)]
    return close.tail(max(55, int(years * 53) + 4))


def metrics(close, ticker):
    b=close[BENCHMARK]
    s=close[ticker] if ticker in close else pd.Series(np.nan,index=b.index)
    ratio=s/b
    def rs(w, offset=0):
        if len(b)<=w+offset: return np.nan
        i,j=-1-offset,-1-offset-w
        if not all(pd.notna(v) and v>0 for v in (s.iloc[i],s.iloc[j],b.iloc[i],b.iloc[j])): return np.nan
        return 100*(s.iloc[i]/s.iloc[j]-b.iloc[i]/b.iloc[j])
    r4,r13,r26,r52=[rs(w) for w in (4,13,26,52)]
    prev=rs(4,4)
    sma=ratio.rolling(30,min_periods=30).mean()
    strength=100*(ratio.iloc[-1]/sma.iloc[-1]-1)
    momentum=100*(ratio.iloc[-1]/ratio.iloc[-5]-1) if len(ratio)>=5 else np.nan
    def state(x,y):
        if not np.isfinite(x) or not np.isfinite(y): return "DATA UNAVAILABLE"
        return ("LEADING" if y>0 else "WEAKENING") if x>0 else ("IMPROVING" if y>0 else "LAGGING")
    status=state(strength,momentum)
    prior=state(100*(ratio.iloc[-2]/sma.iloc[-2]-1),100*(ratio.iloc[-2]/ratio.iloc[-6]-1)) if len(ratio)>=6 else "DATA UNAVAILABLE"
    score=sum(v*w for v,w in zip((r4,r13,r26,r52),(.20,.30,.30,.20))) if all(np.isfinite(v) for v in (r4,r13,r26,r52)) else np.nan
    return {"Status":status,"Previous Status":prior,"New Leader":prior=="IMPROVING" and status=="LEADING","4W RS":r4,"13W RS":r13,"26W RS":r26,"52W RS":r52,"Previous 4W RS":prev,"Acceleration":r4-prev,"RS vs 30 SMA %":strength,"4W Ratio Momentum %":momentum,"RS Score":score}

def render_rotation():
    st.subheader("Shared Sector Rotation Engine")
    if st.button("Refresh sector data",key="shared_refresh"):
        load_weekly.clear()
    try:
        close=load_weekly(2)
        if close.empty or BENCHMARK not in close: raise ValueError("Benchmark unavailable")
        rows=[dict(Sector=name,**metrics(close,ticker)) for name,ticker in SECTORS.items()]
        scores=pd.DataFrame(rows).sort_values("RS Score",ascending=False)
        scores["Rank"]=scores["RS Score"].rank(ascending=False,method="min").astype("Int64")
        st.caption(f"Common weekly closing session: {close.index[-1]:%d %b %Y}. Yahoo price data; current week may be partial. Defence Basket is a proxy, not an official index.")
        st.dataframe(scores.round(2),hide_index=True,use_container_width=True)
        st.caption("RS = sector return minus NIFTY return (percentage points). Score weights 20/30/30/20 for 4/13/26/52 weeks. Missing endpoints are not filled. Status uses ratio vs 30-week SMA and 4-week ratio momentum; heuristic, not backtested.")
        st.markdown("### How to read sector rotation / Sector की स्थिति कैसे समझें")
        st.markdown("""
| Status | RS Ratio vs Weekly 30 SMA | 4W Ratio Momentum | Meaning |
|---|---|---|---|
| 🟢 LEADING | Above | Positive | NIFTY के मुकाबले मजबूत और momentum सकारात्मक |
| 🔵 IMPROVING | Below | Positive | अभी SMA के नीचे, लेकिन relative strength सुधर रही है |
| 🟠 WEAKENING | Above | Negative or zero | अभी SMA के ऊपर, लेकिन momentum कमजोर है |
| 🔴 LAGGING | Below or equal | Negative or zero | Relative strength कमजोर है |
| DATA UNAVAILABLE | — | — | पर्याप्त data नहीं है |
""")
        st.caption("RS Ratio = Sector Index / NIFTY 50. Positive 4W momentum means the ratio has risen over four weeks. At exactly the 30 SMA, the engine uses the below-or-equal branch.")
        st.subheader("Improving → Leading transitions")
        st.dataframe(scores.loc[scores["New Leader"],["Sector","Previous Status","Status","Acceleration","RS Score"]],hide_index=True,use_container_width=True)
        valid=scores.dropna(subset=["RS vs 30 SMA %","4W Ratio Momentum %"])
        fig=go.Figure()
        for status,g in valid.groupby("Status"):
            fig.add_scatter(x=g["RS vs 30 SMA %"],y=g["4W Ratio Momentum %"],text=g["Sector"],mode="markers+text",textposition="top center",name=status)
        fig.add_hline(y=0);fig.add_vline(x=0)
        fig.update_layout(title="Simplified rotation quadrants (not proprietary RRG)",xaxis_title="RS ratio vs 30 SMA (%)",yaxis_title="4W ratio momentum (%)",height=520)
        st.plotly_chart(fig,use_container_width=True)
        available=[n for n,t in SECTORS.items() if t in close and close[t].notna().sum()>30]
        if not available: return
        chosen=st.selectbox("Weekly RS ratio + 30 SMA",available,key="shared_ratio")
        ratio=close[SECTORS[chosen]]/close[BENCHMARK]
        current=metrics(close,SECTORS[chosen])
        status=current["Status"]
        icons={"LEADING":"🟢","IMPROVING":"🔵","WEAKENING":"🟠","LAGGING":"🔴","DATA UNAVAILABLE":"⚪"}
        explanations={"LEADING":"RS ratio 30 SMA के ऊपर है और 4W momentum positive है।","IMPROVING":"RS ratio 30 SMA के नीचे या बराबर है, लेकिन 4W momentum positive है।","WEAKENING":"RS ratio 30 SMA के ऊपर है, लेकिन 4W momentum negative या zero है।","LAGGING":"RS ratio 30 SMA के नीचे या बराबर है और 4W momentum negative या zero है।","DATA UNAVAILABLE":"पर्याप्त aligned data उपलब्ध नहीं है।"}
        c1,c2,c3=st.columns(3)
        c1.metric("Current sector status",icons[status]+" "+status)
        c2.metric("RS vs 30 SMA",f'{current["RS vs 30 SMA %"]:+.2f}%' if pd.notna(current["RS vs 30 SMA %"]) else "N/A")
        c3.metric("4W Ratio Momentum",f'{current["4W Ratio Momentum %"]:+.2f}%' if pd.notna(current["4W Ratio Momentum %"]) else "N/A")
        st.info(f"{chosen}: {explanations[status]}")
        if current["New Leader"]:
            st.success("New Leader: पिछले सप्ताह IMPROVING से इस सप्ताह LEADING में आया है।")
        st.line_chart(pd.DataFrame({"RS ratio":ratio,"30 SMA":ratio.rolling(30).mean()}))
        st.caption("RS ratio line का SMA से ऊपर या नीचे होना strength बताता है; 4W momentum दिशा बताता है। केवल crossover से Leading की पुष्टि नहीं होती।")
        weeks=st.selectbox("Comparison weeks",[4,13,26,52],index=2,key="shared_period")
        start=st.date_input("Comparison baseline (weekly close on or before date)",value=close.index[-1-weeks].date(),min_value=close.index[0].date(),max_value=close.index[-1].date(),key=f"shared_base_{weeks}")
        window=close.loc[close.index>=close.index[close.index<=pd.Timestamp(start)][-1]]
        selected=st.multiselect("Compare indices",available,default=available[:6],key="shared_compare")
        fig=go.Figure(); audit=[]
        for name,t in [("NIFTY 50",BENCHMARK)]+[(n,SECTORS[n]) for n in selected]:
            s=window[t]
            if pd.notna(s.iloc[0]) and pd.notna(s.iloc[-1]) and s.iloc[0]>0:
                pct=100*(s/s.iloc[0]-1)
                fig.add_scatter(x=pct.index,y=pct,name=name,mode="lines")
                audit.append({"Index":name,"Start close":s.iloc[0],"End close":s.iloc[-1],"Return %":pct.iloc[-1]})
        st.caption(f"Comparison: {window.index[0].date()} to {window.index[-1].date()}")
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(pd.DataFrame(audit),hide_index=True,use_container_width=True)
    except Exception as exc:
        st.warning(f"Sector rotation unavailable: {exc}")
