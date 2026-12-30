-- Run after: python src/load_sqlite.py
-- 1. Yearly revenue and gross margin by region
SELECT substr(week,1,4) AS year, region, ROUND(SUM(units*net_price)/1e7,2) AS revenue_cr,
       ROUND(1-SUM(units*unit_cost)/SUM(units*net_price),3) AS gross_margin
FROM sales GROUP BY 1,2 ORDER BY 1,2;
-- 2. Promotion effect by channel
SELECT channel, promo, ROUND(AVG(units),1) AS avg_units, ROUND(AVG(net_price),0) AS avg_price
FROM sales GROUP BY 1,2 ORDER BY 1,2;
-- 3. Year-on-year growth by product
WITH y AS (SELECT substr(week,1,4) AS year, product, SUM(units*net_price) AS rev FROM sales GROUP BY 1,2)
SELECT year, product, ROUND(rev/LAG(rev) OVER (PARTITION BY product ORDER BY year)-1,3) AS yoy FROM y ORDER BY product, year;
