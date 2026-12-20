import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss
from .candle_features import add_candle_features, CANDLE_FEATURES

FEATURES = ["r1","r5","r20","r60","mom63","mom126","mom252","sma20","sma50",
            "sma200","rsi","atrpct","vol20","volratio","range","gap","rel20","rel60",
            *CANDLE_FEATURES]

DIRECTION_CUTOFF = 0.53   # directional decision threshold used across the app

def features(prices, spy):
    sp = spy["Close"].pct_change()
    frames = []
    for ticker, d in prices.items():
        if ticker == "SPY": continue
        c,h,l,o,v = d.Close,d.High,d.Low,d.Open,d.Volume
        prev = c.shift()
        tr = pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        r = c.pct_change()
        x = pd.DataFrame(index=d.index)
        x["r1"],x["r5"],x["r20"],x["r60"] = r,r.rolling(5).sum(),c.pct_change(20),c.pct_change(60)
        x["mom63"],x["mom126"],x["mom252"] = c/c.shift(63)-1,c/c.shift(126)-1,c/c.shift(252)-1
        for n in [20,50,200]: x[f"sma{n}"] = c/c.rolling(n).mean()-1
        delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
        dn=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
        x["rsi"]=100-100/(1+up/dn.replace(0,np.nan))
        x["atrpct"]=atr/c; x["vol20"]=r.rolling(20).std()*np.sqrt(252)
        x["volratio"]=v/v.rolling(20).mean(); x["range"]=(h-l)/c; x["gap"]=o/prev-1
        x["rel20"]=c.pct_change(20)-sp.reindex(x.index).rolling(20).sum()
        x["rel60"]=c.pct_change(60)-sp.reindex(x.index).rolling(60).sum()
        x["Ticker"]=ticker; x["Close"]=c; x["Open"]=o; x["High"]=h; x["Low"]=l
        x["Volume"]=v; x["ATR"]=atr
        x = add_candle_features(x)
        frames.append(x)
    return pd.concat(frames).sort_index()

def label_data(p, horizon, tp_mult, sl_mult):
    p=p.copy().reset_index().rename(columns={"index":"Date"})
    p["_row"]=np.arange(len(p))
    yd=np.full(len(p),np.nan); ytp=np.full(len(p),np.nan); yr=np.full(len(p),np.nan)
    for ticker,g in p.groupby("Ticker",sort=False):
        g=g.sort_values("Date")
        rows=g["_row"].to_numpy()
        for i in range(len(g)-horizon-1):
            entry=float(g.iloc[i+1].Open); atr=float(g.iloc[i].ATR)
            if not np.isfinite(entry+atr) or entry<=0 or atr<=0: continue
            tp,sl=entry+tp_mult*atr,entry-sl_mult*atr
            result=0
            for j in range(i+1,min(i+horizon+1,len(g))):
                hi,lo=float(g.iloc[j].High),float(g.iloc[j].Low)
                if hi>=tp and lo<=sl: result=0; break
                if lo<=sl: result=0; break
                if hi>=tp: result=1; break
            row=int(rows[i])
            yd[row]=float(g.iloc[i+horizon].Close>entry)
            ytp[row]=result
            yr[row]=float((g.iloc[i+horizon].Close-entry)/atr)
    p["yd"],p["ytp"],p["yr"]=yd,ytp,yr
    return p.set_index("Date").drop(columns=["_row"])

def train_predict(panel,horizon,tp_mult,sl_mult,test_fraction=.2):
    d=label_data(panel,horizon,tp_mult,sl_mult).dropna(subset=["yd","ytp","yr"])
    dates=sorted(d.index.unique())
    if len(d)<250 or len(dates)<50: raise ValueError("Insufficient labeled data. Add tickers or use longer history.")
    split=dates[int(len(dates)*(1-test_fraction))]
    tr,te=d[d.index<split],d[d.index>=split]
    if len(tr)<100 or len(te)<30: raise ValueError("Insufficient chronological train/test data.")
    def clf():
        return make_pipeline(SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=150,learning_rate=.06,max_leaf_nodes=15,
                                           l2_regularization=2,random_state=42))
    dm,tm=clf(),clf()
    dm.fit(tr[FEATURES],tr.yd.astype(int)); tm.fit(tr[FEATURES],tr.ytp.astype(int))
    dp=dm.predict_proba(te[FEATURES])[:,1]; tp=tm.predict_proba(te[FEATURES])[:,1]
    metrics={"train_rows":len(tr),"test_rows":len(te),"split":str(split.date()),
             "direction_accuracy":accuracy_score(te.yd.astype(int),dp>=DIRECTION_CUTOFF),
             "direction_auc":roc_auc_score(te.yd.astype(int),dp) if te.yd.nunique()>1 else np.nan,
             "tp_auc":roc_auc_score(te.ytp.astype(int),tp) if te.ytp.nunique()>1 else np.nan,
             "tp_brier":brier_score_loss(te.ytp.astype(int),tp)}
    rm=make_pipeline(SimpleImputer(strategy="median"),
        HistGradientBoostingRegressor(max_iter=150,learning_rate=.06,max_leaf_nodes=15,
                                      l2_regularization=2,random_state=42))
    dm.fit(d[FEATURES],d.yd.astype(int)); tm.fit(d[FEATURES],d.ytp.astype(int)); rm.fit(d[FEATURES],d.yr)
    latest=panel.sort_index().groupby("Ticker",sort=False).tail(1).copy()
    latest["P_Up"]=dm.predict_proba(latest[FEATURES])[:,1]
    latest["P_TP_First"]=tm.predict_proba(latest[FEATURES])[:,1]
    latest["Expected_Return"]=rm.predict(latest[FEATURES])*(latest["ATR"]/latest["Close"])
    latest["Entry_Reference"]=latest.Close
    latest["TP"]=latest.Close+tp_mult*latest.ATR
    latest["SL"]=latest.Close-sl_mult*latest.ATR
    return latest.sort_values(["P_TP_First","P_Up"],ascending=False),metrics