from scipy.stats import mannwhitneyu
from src import core
d=core.load("data/tickets.csv"); day=core.daily(d); hi,lo=d.total.quantile(.95),d.total.quantile(.25)
print(hi,lo,core.kpis(d,hi,lo))
full=(d.timestamp.max()-d.timestamp.min())//__import__("pandas").Timedelta("15min")+1
print("coverage",len(d)/full,len(day),"off-grid",(d.timestamp.dt.minute%15!=0).sum())
for c in ["year","season","hour","day_type"]: print(d.groupby([c,"date"]).total.sum().groupby(c).agg(["sum","mean"]).round().to_string())
w=day.index.dayofweek>=5; print("MW p",mannwhitneyu(day.total[w],day.total[~w]).pvalue,day.total[w].median(),day.total[~w].median())
print(core.runs(d,d.total>=hi).head(5).to_string()); print(day.total.nlargest(3)); print(core.forecast(d)[1])
