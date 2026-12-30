"""Backtest forecasts, analyse 2026 budget vs actual, build the 2027 budget and risk view."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
warnings.filterwarnings("ignore")
CR = 1e7  # 1 crore
s = pd.read_csv("data/sales_weekly.csv", parse_dates=["week"])
s["month"] = s.week.dt.to_period("M").dt.to_timestamp()
s["revenue"] = s.units*s.net_price; s["cogs"] = s.units*s.unit_cost
opex = pd.read_csv("data/opex_monthly.csv", parse_dates=["month"])
m = s.groupby(["month","region","product"])[["units","revenue","cogs"]].sum().reset_index()
# Note: weeks are assigned to the month they start in, so months hold 4 or 5 weeks.
m["weeks"] = m.month.map(s.groupby("month").week.nunique())
m["rate"] = m.units/m.weeks
wide = m.pivot_table(index="month", columns=["region","product"], values="rate")
weeks = s.groupby("month").week.nunique()

def future_weeks(idx):  # number of Mondays in each month (known in advance)
    return pd.Series([len(pd.date_range(d, d+pd.offsets.MonthEnd(0), freq="W-MON")) for d in idx], idx)

def seasonal_naive(train, idx):
    growth = train.iloc[-12:].sum()/train.iloc[-24:-12].sum()
    return pd.DataFrame(train.iloc[-12:].values*growth.values, idx, train.columns)

def holt_winters(train, idx):
    return pd.DataFrame({c: ExponentialSmoothing(train[c], trend="add", damped_trend=True, seasonal="mul",
           seasonal_periods=12, initialization_method="estimated").fit().forecast(len(idx)).values
           for c in train.columns}, index=idx).rename_axis(columns=train.columns.names)

def gradient_boost(train, idx):
    """Predict year-on-year growth from month and recent growth, pooled across all series."""
    ratio = np.log(train/train.shift(12)).dropna()
    def feats(hist, month, j): return [month, j, hist[-3:, j].mean(), hist[-12:, j].mean() if len(hist)>=12 else hist[:, j].mean()]
    X, y, R = [], [], ratio.values
    for t in range(3, len(R)):
        for j in range(R.shape[1]):
            X.append(feats(R[:t], ratio.index[t].month, j)); y.append(R[t, j])
    model = HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=150, random_state=0).fit(X, y)
    hist, vals = R.copy(), train.values.copy()
    for d in idx:
        pred = model.predict([feats(hist, d.month, j) for j in range(R.shape[1])])
        hist = np.vstack([hist, pred]); vals = np.vstack([vals, vals[-12]*np.exp(pred)])
    return pd.DataFrame(vals[-len(idx):], idx, train.columns)

models = {"Seasonal naive": seasonal_naive, "Holt-Winters": holt_winters, "Gradient boosting": gradient_boost}
acc = []
for year in (2025, 2026):
    train, test = wide[wide.index.year < year], wide[wide.index.year == year]
    for name, f in models.items():
        pred = f(train, test.index)
        a, p = test.mul(weeks[test.index], axis=0), pred.mul(weeks[test.index], axis=0)
        acc.append((year, name, np.abs(a-p).values.sum()/a.values.sum(), p.values.sum()/a.values.sum()-1))
acc = pd.DataFrame(acc, columns=["test_year","model","WAPE","bias"])
best = acc[acc.test_year==2025].sort_values("WAPE").model.iloc[0]  # chosen BEFORE looking at 2026

def build_budget(year):
    train = wide[wide.index.year < year]
    idx = pd.date_range(f"{year}-01-01", periods=12, freq="MS")
    units = models[best](train, idx).mul(future_weeks(idx), axis=0).stack([0,1]).rename("units").reset_index()
    units.columns = ["month","region","product","units"]
    last = m[m.month.dt.year == year-1].groupby(["region","product"])[["units","revenue","cogs"]].sum()
    rates = pd.DataFrame({"price": last.revenue/last.units*1.04, "cost": last.cogs/last.units*1.05})
    b = units.join(rates, on=["region","product"])
    b["revenue"] = b.units*b.price; b["cogs"] = b.units*b.cost
    ox = opex[opex.month.dt.year == year-1].copy()
    ox["month"] += pd.DateOffset(years=1); ox["amount"] *= 1.07
    return b, ox

# 2026: budget (built only from 2023-25) versus actual
b26, ox26 = build_budget(2026)
act = m[m.month.dt.year == 2026].groupby(["region","product"])[["units","revenue","cogs"]].sum()
bud = b26.groupby(["region","product"])[["units","revenue","cogs"]].sum()
v = act.join(bud, lsuffix="_act", rsuffix="_bud")
ap, bp = v.revenue_act/v.units_act, v.revenue_bud/v.units_bud
avg_bp = v.revenue_bud.sum()/v.units_bud.sum()
bridge = {"Budget revenue": v.revenue_bud.sum(),
          "Volume": (v.units_act.sum()-v.units_bud.sum())*avg_bp,
          "Mix": (v.units_act*bp).sum()-v.units_act.sum()*avg_bp,
          "Price": (v.units_act*(ap-bp)).sum(),
          "Actual revenue": v.revenue_act.sum()}
assert abs(sum(list(bridge.values())[:4])-bridge["Actual revenue"]) < 1
bridge = pd.Series(bridge)/CR
prod_var = v.groupby("product")[["revenue_bud","revenue_act"]].sum()/CR
prod_var["variance_pct"] = prod_var.revenue_act/prod_var.revenue_bud-1

def pnl(b, ox):
    r = b.groupby("month")[["revenue","cogs"]].sum()
    r["gross_profit"] = r.revenue-r.cogs
    r["opex"] = ox.groupby("month").amount.sum()
    r["operating_profit"] = r.gross_profit-r.opex
    return r

b27, ox27 = build_budget(2027); base = pnl(b27, ox27)
rev, cogs, ox = base.revenue.sum(), base.cogs.sum(), base.opex.sum()
def profit(vol=0, price=0, cost=0, opx=0): return (rev*(1+vol)*(1+price)-cogs*(1+vol)*(1+cost)-ox*(1+opx))/CR
scen = pd.DataFrame([(n, rev*(1+a)*(1+b)/CR, profit(a,b,c,d)) for n,a,b,c,d in
        [("Downside",-.10,-.02,.04,.02),("Base",0,0,0,0),("Upside",.08,.01,-.01,.03)]],
        columns=["scenario","revenue_cr","operating_profit_cr"])
sens = pd.DataFrame({f"volume {x:+.0%}": [profit(x,p) for p in (-.05,-.025,0,.025,.05)] for x in (-.10,-.05,0,.05,.10)},
                    index=[f"price {p:+.1%}" for p in (-.05,-.025,0,.025,.05)])
rng = np.random.default_rng(1); N = 10000
sim = profit(rng.normal(0,.06,N), rng.normal(0,.02,N), rng.normal(0,.03,N), rng.normal(0,.02,N))
# Indirect cash view: 45-day receivables on the 30% of revenue sold on credit, 25% tax paid monthly
ar = base.revenue*.30*45/30
cash = base[["operating_profit"]].copy()
cash["tax"] = base.operating_profit.clip(lower=0)*.25
cash["change_receivables"] = ar.diff().fillna(0)
cash["cash_flow"] = cash.operating_profit-cash.tax-cash.change_receivables

p26a = (act.revenue.sum()-act.cogs.sum()-opex[opex.month.dt.year==2026].amount.sum())/CR
p26b = (bud.revenue.sum()-bud.cogs.sum()-ox26.amount.sum())/CR
with pd.ExcelWriter("outputs/fpa_report.xlsx", engine="openpyxl") as w:
    for name, df, idx in [("Model accuracy",acc,False),("Bridge 2026 (Cr)",bridge.rename("INR_crore").to_frame(),True),
        ("Product variance (Cr)",prod_var,True),("Budget 2027 P&L",base,True),("Scenarios",scen,False),
        ("Sensitivity (Cr)",sens,True),("Cash flow 2027",cash,True),("Budget 2027 detail",b27,False)]:
        df.to_excel(w, sheet_name=name, index=idx)
        ws = w.sheets[name]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 22
            for c in col[1:]:
                head = str(col[0].value)
                if head in ("WAPE","bias","variance_pct"): c.number_format = "0.0%"
                elif head in ("month",): c.number_format = "mmm-yyyy"
                elif isinstance(c.value, float): c.number_format = "#,##0.00"

fig, ax = plt.subplots(2,2, figsize=(14,9))
hist = s.groupby("month").revenue.sum()/CR
ax[0,0].plot(hist, label="Actual"); ax[0,0].plot(base.revenue/CR, "--", label="2027 budget"); ax[0,0].legend(); ax[0,0].set_title("Monthly revenue (INR crore)")
ax[0,1].bar(["Volume","Mix","Price"], bridge[["Volume","Mix","Price"]]); ax[0,1].axhline(0,color="k",lw=.8); ax[0,1].set_title("2026 revenue variance drivers (INR crore)")
acc.pivot(index="model", columns="test_year", values="WAPE").plot.bar(ax=ax[1,0], rot=0); ax[1,0].set_title("Forecast error (WAPE)"); ax[1,0].set_xlabel("")
ax[1,1].hist(sim, bins=50); ax[1,1].set_title("2027 operating profit simulation (INR crore)")
plt.tight_layout(); plt.savefig("outputs/dashboard.png", dpi=130)

p5, p50, p95 = np.percentile(sim,[5,50,95])
tbl = "\n".join(f"| {r.test_year} | {r.model} | {r.WAPE:.1%} | {r.bias:+.1%} |" for r in acc.itertuples())
sc = "\n".join(f"| {r.scenario} | {r.revenue_cr:.1f} | {r.operating_profit_cr:.1f} |" for r in scen.itertuples())
open("outputs/SUMMARY.md","w").write(f"""# Management summary (synthetic data)

## 2026 budget vs actual
Budget revenue was INR {bridge['Budget revenue']:.1f} crore and actual was INR {bridge['Actual revenue']:.1f} crore ({bridge['Actual revenue']/bridge['Budget revenue']-1:+.1%}).
Drivers (INR crore): volume {bridge['Volume']:+.2f}, mix {bridge['Mix']:+.2f}, price {bridge['Price']:+.2f}.

Operating profit: budget INR {p26b:.2f} crore, actual INR {p26a:.2f} crore.

## Forecast accuracy
Model used for budgets: **{best}**, selected on the 2025 holdout.

| Test year | Model | WAPE | Bias |
|---|---|---|---|
{tbl}

## 2027 budget
| Scenario | Revenue (INR crore) | Operating profit (INR crore) |
|---|---|---|
{sc}

Monte Carlo (10,000 runs): median operating profit {p50:.1f} crore, 90% range {p5:.1f} to {p95:.1f} crore, probability of loss {np.mean(sim<0):.1%}.
""")
print(open("outputs/SUMMARY.md").read()); print(prod_var.round(3))
