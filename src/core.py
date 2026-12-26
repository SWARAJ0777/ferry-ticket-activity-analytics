import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor

SEASON={12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"}

def load(src):
    d=pd.read_csv(src)
    d.columns=[c.strip().lower().replace(" ","_") for c in d.columns]
    need={"timestamp","sales_count","redemption_count"}
    if need-set(d.columns): raise ValueError(f"Missing columns: {need-set(d.columns)}")
    d["timestamp"]=pd.to_datetime(d.timestamp,errors="coerce")
    for c in ["sales_count","redemption_count"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d.dropna(subset=list(need))
    d=d[(d.sales_count>=0)&(d.redemption_count>=0)]
    return features(d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True))

def features(d):
    start=d.timestamp-pd.Timedelta("15min")  # timestamp marks interval END
    d["date"]=start.dt.normalize(); d["year"]=start.dt.year; d["month"]=start.dt.month; d["hour"]=start.dt.hour
    d["weekday"]=start.dt.day_name(); d["day_type"]=np.where(start.dt.dayofweek>=5,"Weekend","Weekday")
    d["season"]=d.month.map(SEASON)
    d["period"]=pd.cut(d.hour,[-1,5,11,16,20,23],labels=["Night","Morning","Afternoon","Evening","Night "]).astype(str).str.strip()
    d["total"]=d.sales_count+d.redemption_count
    d["pressure"]=d.redemption_count/(d.sales_count+1)
    d["oli"]=(d.total/max(d.total.quantile(.99),1)).clip(upper=1)*100
    return d

def runs(d,mask,min_len=4):
    """Runs of flagged, time-contiguous intervals."""
    m=d.loc[mask,["timestamp","total"]]
    g=(m.timestamp.diff()!=pd.Timedelta("15min")).cumsum()
    r=m.groupby(g).agg(start=("timestamp","first"),end=("timestamp","last"),intervals=("total","size"),tickets=("total","sum"))
    r["start"]-=pd.Timedelta("15min"); r["hours"]=r.intervals/4
    return r[r.intervals>=min_len].sort_values("intervals",ascending=False).reset_index(drop=True)

def daily(d): return d.groupby("date")[["sales_count","redemption_count","total"]].sum()

def kpis(d,high,low):
    day=daily(d)
    return {"Tickets sold":int(d.sales_count.sum()),"Tickets redeemed":int(d.redemption_count.sum()),
      "Average daily activity":round(day.total.mean()),"Congestion pressure index (mean OLI)":round(d.oli.mean(),1),
      "High-activity intervals %":round((d.total>=high).mean()*100,1),"Low-activity intervals %":round((d.total<=low).mean()*100,1),
      "Weekend activity %":round(d.loc[d.day_type=="Weekend","total"].sum()/max(d.total.sum(),1)*100,1),
      "Daily variability (CV)":round(day.total.std()/day.total.mean(),2) if len(day)>1 else 0}

def anomalies(d):
    day=daily(d)
    x=np.column_stack([np.log1p(day.total),day.index.month,day.index.dayofweek])
    day["anomaly"]=IsolationForest(contamination=.01,random_state=0).fit_predict(x)==-1
    return day

def forecast(d,test_days=365):
    s=daily(d).total.asfreq("D")  # unrecorded days stay NaN
    x=pd.DataFrame({"doy":s.index.dayofyear,"dow":s.index.dayofweek,"t":np.arange(len(s)),"lag364":s.shift(364)},index=s.index)
    ok=s.notna(); cut=s.index[-test_days]
    tr,te=ok&(s.index<cut),ok&(s.index>=cut)&x.lag364.notna()
    p=HistGradientBoostingRegressor(random_state=0,max_iter=150,learning_rate=.05).fit(x[tr],s[tr]).predict(x[te])
    out=pd.DataFrame({"actual":s[te],"model":p,"same_day_last_year":x.lag364[te]})
    score={k:{"MAE":round((out[k]-out.actual).abs().mean()),"RMSE":round(((out[k]-out.actual)**2).mean()**.5)} for k in ["model","same_day_last_year"]}
    return out,score
