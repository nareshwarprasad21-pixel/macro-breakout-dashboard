import streamlit as st
import pandas as pd
import yfinance as yf
import math
st.title("Stock Specific Strategy Engine")
capital=st.number_input("Portfolio capital",min_value=1.0,value=50000.0)
risk=st.number_input("Portfolio risk per trade (%)",min_value=0.01,max_value=100.0,value=1.0)
tol=st.number_input("Support tolerance (%)",min_value=0.0,value=0.5)/100
cip_tol=st.number_input("SMA to CIP support tolerance (%)",min_value=0.0,value=0.5)/100
tata_pv=st.text_input("Tata Motors Passenger Vehicles NSE symbol",value="TMPV")
tata_cv=st.text_input("Tata Motors Commercial Vehicles NSE symbol",value="TMCV")
apollo="APOLLOTYRE"
cip_min=st.number_input("Minimum CIP resistance candles",min_value=1,max_value=20,value=1)
cip_max=st.number_input("Maximum CIP resistance candles",min_value=int(cip_min),max_value=20,value=20)
cross_tf=st.selectbox("HAL / Indian Hotels timeframe",["D","W","Both"])
bb_n=st.number_input("Bollinger period",min_value=2,value=20)
bb_k=st.number_input("Bollinger deviations",min_value=0.1,value=2.0)
target=st.number_input("Backtest target in R (0 = no fixed target)",min_value=0.0,value=0.0)
st.caption("Signals use completed candles. Historical entries use next candle open; stop is signal candle low (previous candle at entry). Independent tests per stock/timeframe, not a combined portfolio. Costs excluded.")
rules=[("ZEEL","D",30,"SMA"),("TATASTEEL","D",30,"CIP"),("TITAN","D",55,"SMA"),("BPCL","D",121,"SMA"),("HINDALCO","D",140,"SMA"),("BRITANNIA","D",20,"SMA"),("HDFCAMC","D",30,"SMA"),("INFY","D",30,"SMA"),("INFY","W",30,"SMA"),("PIDILITIND","W",120,"SMA"),("PIDILITIND","M",30,"SMA")]
rules += [(s,"W",89,"Channel") for s in ["ASIANPAINT","KOTAKBANK","GRASIM","TCS","TATACONSUM"]]
rules += [(s,t,5,"Cross") for s in ["HAL","INDHOTEL"] for t in (["D","W"] if cross_tf=="Both" else [cross_tf])]
rules += [("RELIANCE","W",bb_n,"BB exit"),("BHARTIARTL","W",bb_n,"BB exit"),("BHARTIARTL","D",bb_n,"BB exit"),("ATUL","W",bb_n,"BB")]
rules += [(s.strip().upper(),t,44,"SMA") for s in dict.fromkeys([tata_pv,tata_cv]) if s.strip() for t in ["D","W"]]
rules += [(apollo,"W",bb_n,"BB")]
rules += [(s,"75m",30,"CIP") for s in sorted(set(x[0] for x in rules))]
master=pd.DataFrame(rules,columns=["Symbol","TF","Period","Strategy"])
st.caption("Cross strategy: confirmed bullish crossover on an earlier candle, then green support on 5 or 10 SMA while 5 SMA remains above 10 SMA.")
st.dataframe(master)
@st.cache_data(ttl=900)
def load(symbol,tf):
    intr=tf=="75m"
    d=yf.download(symbol+".NS",period="60d" if intr else "10y",interval="15m" if intr else "1d",auto_adjust=True,progress=False)
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    d=d[["Open","High","Low","Close"]].dropna()
    now=pd.Timestamp.now(tz="Asia/Kolkata")
    if intr:
        d.index=d.index.tz_convert("Asia/Kolkata") if d.index.tz is not None else d.index.tz_localize("Asia/Kolkata")
        d=d.between_time("09:15","15:29")
        g=d.resample("75min",origin="start_day",offset="9h15min")
        counts=g.Close.count()
        d=g.agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
        d=d[(counts.reindex(d.index)==5)&(d.index+pd.Timedelta(minutes=75)<=now)]
    else:
        if len(d) and d.index[-1].date()==now.date() and now.hour*60+now.minute<930: d=d.iloc[:-1]
        if tf in ["W","M"]:
            d=d.resample("W-FRI" if tf=="W" else pd.offsets.MonthEnd()).agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
            d=d[d.index.date<now.date()]
    return d
def signals(d,n,kind):
    o,h,l,c=[d[x] for x in ["Open","High","Low","Close"]]
    a=c.rolling(n).mean()
    green=c>o
    def touch(v): return (l<=v*(1+tol))&(l>=v*(1-tol))&(c>=v)
    buy=green&touch(a)&(a>a.shift())
    sell=pd.Series(False,index=d.index)
    cip=sell.copy()
    if kind=="CIP":
        for window in range(int(cip_min),int(cip_max)+1):
            resistance=h.shift(1).rolling(window).max()
            breakout=(c>resistance)&(c.shift()<=resistance)
            level=resistance.where(breakout).ffill().shift()
            # Invalidate a broken support until another breakout occurs.
            epoch=breakout.shift(1,fill_value=False).cumsum()
            broken=(c<level*(1-tol)).groupby(epoch).cummax()
            cip |= buy&touch(level)&((a-level).abs()/level<=cip_tol)&~broken
    elif kind=="Channel":
        upper=h.rolling(n).mean(); lower=l.rolling(n).mean()
        buy=green&(touch(upper)|touch(lower)|((l>=lower)&(l<=upper)&(c>=lower)))
        a=upper
    elif kind=="Cross":
        b=c.rolling(10).mean()
        cross=(a>b)&(a.shift(1)<=b.shift(1))
        regime=(a<=b).cumsum()
        crossed=cross.groupby(regime).cummax()
        buy=green&(touch(a)|touch(b))&(a>b)&crossed.shift(1,fill_value=False)&crossed
    elif kind.startswith("BB"):
        sd=c.rolling(n).std(ddof=0)
        upper=a+bb_k*sd; a=a-bb_k*sd
        buy=green&touch(a)
        if kind=="BB exit": sell=(c<o)&(h>=upper*(1-tol))&(c<=upper)
    return a,buy.fillna(False),sell.fillna(False),cip.fillna(False)
def size(entry,stop,equity):
    return max(0,min(math.floor(equity*risk/100/(entry-stop)),math.floor(equity/entry))) if entry>stop>0 and equity>0 else 0
def test(d,buy,sell,cip):
    equity=capital; peak=capital; dd=0; trades=[]; pos=None
    for i in range(1,len(d)):
        bar=d.iloc[i]
        if pos is None and buy.iloc[i-1]:
            e=float(bar.Open); sl=float(d.Low.iloc[i-1]); q=size(e,sl,equity)
            if q: pos=(e,sl,q,d.index[i],bool(cip.iloc[i-1]))
        if pos:
            e,sl,q,date,con=pos
            tp=e+target*(e-sl)
            x=None
            if bar.Open<=sl: x=bar.Open
            elif sell.iloc[i-1]: x=bar.Open
            elif bar.Low<=sl: x=sl
            elif target>0 and bar.High>=tp: x=max(tp,bar.Open)
            if x is not None:
                pnl=(x-e)*q; equity+=pnl
                trades.append({"Entry date":date,"Exit date":d.index[i],"Entry":e,"SL":sl,"Exit":x,"Qty":q,"PnL":pnl,"CIP":con})
                pos=None
        mark=equity if pos is None else equity+(bar.Close-pos[0])*pos[2]
        peak=max(peak,mark); dd=max(dd,(peak-mark)/peak)
    return trades,dd,pos
selected=st.multiselect("Symbols to scan",sorted(master.Symbol.unique()),default=sorted(master.Symbol.unique()))
if st.button("Run scanner and backtest"):
    rows=[]; history=[]
    for s,tf,n,kind in rules:
        if s not in selected: continue
        try:
            d=load(s,tf)
            if len(d)<n+1: raise ValueError("Insufficient candles")
            a,buy,sell,cip=signals(d,n,kind)
            e=float(d.Close.iloc[-1]); sl=float(d.Low.iloc[-1])
            q=size(e,sl,capital) if buy.iloc[-1] else 0
            trades,dd,pos=test(d,buy,sell,cip)
            p=[t["PnL"] for t in trades]
            rows.append({"Stock":s,"TF":tf,"Strategy":kind,"Period":n,"As of":str(d.index[-1]),"Status":"High confluence" if cip.iloc[-1] else "Buy setup" if buy.iloc[-1] else "Sell setup" if sell.iloc[-1] else "Waiting","Close":e,"Indicator":a.iloc[-1],"Indicative SL":sl,"Qty":q,"Investment":q*e,"Closed trades":len(p),"Win %":100*sum(x>0 for x in p)/len(p) if p else None,"Realized return %":100*sum(p)/capital,"Drawdown %":100*dd,"Open trade":pos is not None})
            history.extend(dict(t,Stock=s,TF=tf,Strategy=kind) for t in trades)
        except Exception as exc:
            rows.append({"Stock":s,"TF":tf,"Strategy":kind,"Status":"Data unavailable: "+str(exc)})
    st.dataframe(pd.DataFrame(rows))
    st.dataframe(pd.DataFrame(history))
    st.caption("CIP approximation: breakout above prior 1–20 bar highs (adjustable), retest near rising SMA; invalidated on close below support tolerance. 75-minute history limited by provider. Live quantities indicative; recalculate using actual entry. Stop first if both stop and target touched in same candle.")
