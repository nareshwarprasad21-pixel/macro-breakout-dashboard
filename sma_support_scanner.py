import pandas as pd
import streamlit as st

def render_sma_page(load_nifty500, download_prices, extract_one):
    st.title("30 / 200 SMA Daily Support Scanner")
    st.caption("NIFTY 500 | Completed daily candles | Rising SMA | Bullish support")
    def reset_settings():
        st.session_state.update({"sma_periods_reset": [30, 200], "strict_sma_slope_v2": 20, "sma_near_reset": 0.5, "sma_depth_reset": 8.0, "sma_patterns_reset": ["King", "Hammer", "Normal green"]})
        st.session_state["sma_sectors"] = []
        st.session_state.pop("sma_scan_result_strict_v2", None)
        st.session_state.pop("sma_scan_result_sectors_v3", None)

    st.button("Reset to default settings", on_click=reset_settings)
    try:
        universe = load_nifty500().copy()
    except Exception as exc:
        st.error(f"NIFTY 500 constituent list unavailable: {exc}")
        return

    # The dashboard loader uses the official NSE Indices constituent CSV.
    # Its Industry field supplies the published classification; never guess missing labels.
    universe = universe.dropna(subset=["Ticker"]).drop_duplicates("Ticker").copy()
    industry = universe.get("Industry", pd.Series(index=universe.index, dtype="object"))
    universe["Sector"] = industry.fillna("").astype(str).str.strip().replace("", "Unknown")
    sector_options = sorted(universe["Sector"].unique().tolist())
    if "Unknown" in sector_options:
        st.warning("Some constituents have no published sector label; they are marked Unknown.")
    if "sma_sectors" in st.session_state:
        st.session_state["sma_sectors"] = [s for s in st.session_state["sma_sectors"] if s in sector_options]
    selected_sectors = st.multiselect("Select sectors (All Sectors by default)", sector_options, key="sma_sectors", placeholder="All Sectors – NIFTY 500", help="Select one or more sectors, or clear the selection to scan all NIFTY 500 stocks. Source: NSE Indices constituent CSV (Industry field).")
    scan_universe = universe[universe["Sector"].isin(selected_sectors)] if selected_sectors else universe
    tickers = scan_universe["Ticker"].tolist()
    sector_by_ticker = scan_universe.set_index("Ticker")["Sector"].to_dict()
    st.caption(f"Scan universe: {len(tickers)} stocks | {', '.join(selected_sectors) if selected_sectors else 'All Sectors'}")

    periods = st.multiselect("SMA", [30, 200], default=[30, 200], key="sma_periods_reset")
    slope = st.slider("Consecutive rising SMA sessions", 5, 60, 20, key="strict_sma_slope_v2")
    st.caption("Strict trend: SMA must rise every session for the selected period; flat or falling days invalidate the setup.")
    near = st.slider("Maximum low above SMA (%)", 0.0, 3.0, 0.5, 0.1, key="sma_near_reset")
    depth = st.slider("Maximum wick penetration below SMA (%)", 0.0, 15.0, 8.0, 0.5, key="sma_depth_reset")
    patterns = st.multiselect("Candle type", ["King", "Hammer", "Normal green"], default=["King", "Hammer", "Normal green"], key="sma_patterns_reset")
    st.caption("King: body >= 70% of range. Hammer: lower wick >= 2x body, upper wick <= body. Other bullish candles: normal. Prior close must be above prior SMA.")
    if st.button(f"Scan {len(tickers)} NIFTY 500 stocks", type="primary", disabled=not tickers):
        rows, missing, valid = [], [], 0
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        cutoff = now.date() if (now.hour, now.minute) >= (15, 30) else (now - pd.Timedelta(days=1)).date()
        try:
            raw = download_prices(tickers, period="2y")
            data = {}
            for ticker in tickers:
                d = extract_one(raw, ticker, len(tickers))
                if d.empty or not {"Open","High","Low","Close"}.issubset(d.columns):
                    missing.append(ticker)
                    continue
                d = d[["Open","High","Low","Close"]].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
                d = d.loc[pd.to_datetime(d.index).date <= cutoff]
                if not d.empty:
                    data[ticker] = d
                else:
                    missing.append(ticker)
            latest = max((pd.Timestamp(d.index[-1]).date() for d in data.values()), default=None)
            for ticker, d in data.items():
                if pd.Timestamp(d.index[-1]).date() != latest:
                    missing.append(ticker)
                    continue
                if len(d) < max(periods, default=30) + slope:
                    missing.append(ticker)
                    continue
                valid += 1
                o,h,l,c = map(float, d.iloc[-1][["Open","High","Low","Close"]])
                if c <= o or h <= l:
                    continue
                body = c-o
                pattern = "Hammer" if o-l >= 2*body and h-c <= body else ("King" if body/(h-l) >= .7 else "Normal green")
                if pattern not in patterns:
                    continue
                for n in periods:
                    ma = d.Close.rolling(n).mean()
                    m, old = float(ma.iloc[-1]), float(ma.iloc[-1-slope])
                    rising = bool(ma.diff().iloc[-slope:].gt(0).all())
                    if rising and c > m and d.Close.iloc[-2] >= ma.iloc[-2] and -depth <= (l/m-1)*100 <= near:
                        symbol = ticker.removesuffix(".NS")
                        rows.append({"Symbol":symbol,"Sector":sector_by_ticker[ticker],"Date":str(latest),"SMA":n,"Close":round(c,2),"SMA value":round(m,2),"Low":l,"Low vs SMA %":round((l/m-1)*100,2),"Slope %":round((m/old-1)*100,2),"Consecutive rising sessions":slope,"Candle":pattern,"Chart":"https://www.tradingview.com/chart/?symbol=NSE%3A"+symbol})
            st.session_state["sma_scan_result_sectors_v3"] = (pd.DataFrame(rows), valid, missing, latest, len(tickers), tuple(selected_sectors), tuple(sorted(scan_universe["Sector"].unique())))
        except Exception as exc:
            st.error(f"Scan failed: {exc}")
            return
    if "sma_scan_result_sectors_v3" in st.session_state:
        result, valid, missing, latest, total, scanned_sectors, universe_sectors = st.session_state["sma_scan_result_sectors_v3"]
        st.write("Last scan sectors: " + (", ".join(scanned_sectors) if scanned_sectors else "All Sectors"))
        if set(scanned_sectors) != set(selected_sectors):
            st.info("Sector selection changed. Run the scan again to update results.")
        st.write(f"Last scan: {latest} | Valid stocks: {valid}/{total} | Missing or stale: {len(missing)}")
        st.caption("Yahoo Finance data may be delayed or incomplete. Latest available session may not be today's session. Results reflect settings at last scan.")
        if missing:
            with st.expander("Missing / stale symbols"):
                st.write(", ".join(missing))
        counts = (result.groupby("Sector")["Symbol"].nunique() if not result.empty else pd.Series(dtype="int64"))
        summary = counts.reindex(universe_sectors, fill_value=0).rename_axis("Sector").reset_index(name="Matched stocks")
        st.subheader("Sector-wise matched stocks")
        st.caption("Unique stocks per sector; a stock matching both SMAs is counted once.")
        st.dataframe(summary.sort_values(["Matched stocks", "Sector"], ascending=[False, True]), hide_index=True, use_container_width=True)
        if result.empty:
            st.info("No matches in available data." if valid else "No usable data.")
        else:
            st.dataframe(result, hide_index=True, use_container_width=True, column_config={"Chart":st.column_config.LinkColumn("TradingView")})
            st.download_button("Download CSV", result.to_csv(index=False), "sma_support.csv", "text/csv")
