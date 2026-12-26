import pandas as pd, plotly.express as px, streamlit as st
from src import core
st.set_page_config("Ferry activity analytics",layout="wide")

@st.cache_data
def get(src): return core.load(src)

st.title("Jack Layton Terminal ferry ticket activity")
st.caption("Ticket activity, not passenger occupancy or vessel utilisation. Alerts are analytical flags, not confirmed incidents.")
src="data/tickets.csv"
up=st.sidebar.file_uploader("Ticket CSV (optional)",type="csv")
try: all_data=get(up or src)
except (FileNotFoundError,ValueError) as e: st.info(f"Upload the ticket CSV to begin. {e}"); st.stop()

lo_d,hi_d=all_data.date.min().date(),all_data.date.max().date()
start=st.sidebar.date_input("Start date",lo_d,lo_d,hi_d); end=st.sidebar.date_input("End date",hi_d,lo_d,hi_d)
d=all_data[all_data.date.between(pd.Timestamp(start),pd.Timestamp(end))]
for col,label in [("year","Year"),("month","Month"),("season","Season"),("day_type","Day type"),("period","Time of day")]:
    pick=st.sidebar.multiselect(label,sorted(all_data[col].unique()))
    if pick: d=d[d[col].isin(pick)]
hp=st.sidebar.slider("High-activity percentile",80,99,95); lp=st.sidebar.slider("Low-activity percentile",5,50,25)
mins=st.sidebar.slider("Sustained run (15-min intervals)",2,24,4)
high,low=all_data.total.quantile(hp/100),all_data.total.quantile(lp/100)
cat=st.sidebar.multiselect("Activity category",["High","Normal","Low"])
base=d  # unfiltered by category, so percentages and runs stay meaningful
if cat:
    lab=pd.Series("Normal",index=d.index).mask(d.total<=low,"Low").mask(d.total>=high,"High"); d=d[lab.isin(cat)]
if d.empty: st.warning("No records match these filters. Widen the date range or clear a filter."); st.stop()

tabs=st.tabs(["Overview","Timeline","Congestion","Low activity","Seasons and time","Advanced","Data"])
def show(f): st.plotly_chart(f,width="stretch")
def heat(frame,col,title):
    order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    p=frame.pivot_table(index="weekday",columns="hour",values=col,aggfunc="mean").reindex(order)
    show(px.imshow(p,aspect="auto",color_continuous_scale="Teal",title=title,labels={"color":title}))

with tabs[0]:
    k=list(core.kpis(base,high,low).items())
    for row in (k[:4],k[4:]):
        for c,(n,v) in zip(st.columns(4),row): c.metric(n,f"{v:,}")
    y=d.groupby("year")[["sales_count","redemption_count"]].sum().reset_index()
    show(px.bar(y,x="year",y=["sales_count","redemption_count"],barmode="group",title="Tickets by year (2015 starts in May)"))
with tabs[1]:
    g=st.radio("Granularity",["Daily","Hourly","15-minute"],horizontal=True)
    s=d.set_index("timestamp")[["sales_count","redemption_count"]]
    if g!="15-minute": s=d.groupby(d.date if g=="Daily" else (d.timestamp-pd.Timedelta("15min")).dt.floor("h"))[["sales_count","redemption_count"]].sum()
    if len(s)>5000: st.caption("Showing the latest 5,000 points. Narrow the dates to see earlier ones."); s=s.tail(5000)
    show(px.line(s,title=f"{g} sales and redemptions"))
    r=core.daily(d).total.asfreq("D").rolling(30,min_periods=7)
    show(px.line(pd.DataFrame({"30-day mean":r.mean(),"30-day std dev":r.std()}),title="Rolling daily activity"))
with tabs[2]:
    heat(d,"oli","Mean operational load index")
    runs=core.runs(base,base.total>=high,mins)
    if len(runs): st.warning(f"{len(runs):,} sustained runs at or above {high:,.0f} tickets per interval.")
    st.dataframe(runs.head(100),width="stretch")
    spike=all_data.total.quantile(.999); st.write(f"Spikes above {spike:,.0f} (99.9th percentile): {(d.total>spike).sum()}")
with tabs[3]:
    heat(base.assign(low=(base.total<=low)*100),"low","Low-activity intervals (%)")
    st.dataframe(core.runs(base,base.total<=low,mins).head(100),width="stretch")
    st.caption("Low ticket activity alone does not justify cutting service. Gaps in the data are not counted as idle.")
with tabs[4]:
    day=d.groupby(["year","season","date"]).total.sum().groupby(["year","season"]).mean().reset_index()
    show(px.bar(day,x="year",y="total",color="season",barmode="group",title="Average daily activity by season"))
    means=day.groupby("season").total.mean()
    threshold=st.number_input("Seasonal variation alert (highest ÷ lowest)",1.0,50.0,3.0)
    if len(means)>1 and means.max()/means.min()>=threshold: st.warning(f"{means.idxmax()} is {means.max()/means.min():.1f} times {means.idxmin()}.")
    for col in ["month","hour","period","day_type","weekday"]:
        show(px.bar(d.groupby(col).total.mean().reset_index(),x=col,y="total",title=f"Mean tickets per interval by {col.replace('_',' ')}"))
with tabs[5]:
    if len(core.daily(d))<60: st.info("Select at least 60 days for anomaly detection.")
    else:
        a=core.anomalies(d); show(px.scatter(a.reset_index(),x="date",y="total",color="anomaly",title="Isolation Forest unusual days"))
    st.subheader("Forecast backtest, last 365 days (all data)")
    if st.button("Run forecast backtest"):
        out,score=core.forecast(all_data); st.table(score); show(px.line(out,title="Actual and predicted daily activity"))
with tabs[6]:
    st.write(f"{len(d):,} records. Showing the first 1,000.")
    st.dataframe(d.head(1000),width="stretch")
    st.download_button("Download daily totals",core.daily(d).to_csv(),"daily_totals.csv")
    st.markdown("**Definitions:** total = sales + redemptions; redemption pressure = redemptions / (sales + 1); OLI = total / 99th percentile × 100, capped at 100; high and low thresholds are percentiles of all recorded intervals. Capacity utilisation is not computed because capacity and boarding data are unavailable.")
