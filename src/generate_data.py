"""Create synthetic NovaBrew data (2023-2026). All figures are invented. Currency: INR."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
regions = {"North": 1.15, "South": 1.30, "East": .80, "West": 1.20, "Central": .65}
# product: (price, unit cost, base weekly units)
products = {"Brewer-Basic": (3500, 2300, 40), "Brewer-Pro": (9000, 5600, 16), "Espresso-Max": (24000, 15500, 5),
            "Grinder-Mini": (2200, 1350, 35), "Grinder-Burr": (6500, 4000, 14), "Capsules": (450, 230, 420),
            "Beans-1kg": (1100, 700, 180), "Service-Plan": (1800, 600, 30)}
channels = {"Online": (.45, .0050), "Retail": (.35, .0005), "B2B": (.20, .0022)}  # share, weekly growth
season = {1:.92,2:.90,3:.96,4:.95,5:.97,6:.94,7:.93,8:1.0,9:1.05,10:1.20,11:1.25,12:1.18}
rows = []
for t, week in enumerate(pd.date_range("2023-01-02", "2026-12-28", freq="W-MON")):
    for region, rf in regions.items():
        for product, (price, cost, base) in products.items():
            for channel, (share, growth) in channels.items():
                promo = int(rng.random() < .08)
                discount = rng.uniform(.10, .20) if promo else rng.uniform(0, .04)
                mu = base*rf*share*season[week.month]*(1+growth*t)*(1.30 if promo else 1)*rng.lognormal(0, .12)
                units = rng.poisson(mu)
                years = week.year-2023
                net = round(price*1.04**years*(1-discount), 2)
                unit_cost = round(cost*1.05**years*rng.normal(1, .015), 2)
                rows.append((week.date(), region, product, channel, units, net, unit_cost, promo))
sales = pd.DataFrame(rows, columns="week region product channel units net_price unit_cost promo".split())
sales.to_csv("data/sales_weekly.csv", index=False)
depts = {"Salaries": 5.2e6, "Marketing": 2.3e6, "Rent": 1.05e6, "IT": .7e6, "Logistics": 1.3e6, "Admin": .5e6}
opex = [(m.date(), d, round(v*1.07**(m.year-2023)*rng.normal(1, .04)*(1.25 if d=="Marketing" and m.month>=10 else 1)))
        for m in pd.date_range("2023-01-01", "2026-12-01", freq="MS") for d, v in depts.items()]
pd.DataFrame(opex, columns=["month","department","amount"]).to_csv("data/opex_monthly.csv", index=False)
print(len(sales), "sales rows")
