import sqlite3, pandas as pd
con = sqlite3.connect("data/novabrew.db")
pd.read_csv("data/sales_weekly.csv").to_sql("sales", con, if_exists="replace", index=False)
pd.read_csv("data/opex_monthly.csv").to_sql("opex", con, if_exists="replace", index=False)
for q in open("sql/analysis.sql").read().split(";"):
    if q.strip(): print(pd.read_sql(q, con).head(10), "\n")
