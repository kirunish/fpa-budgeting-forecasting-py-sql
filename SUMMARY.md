# Management summary (synthetic data)

## 2026 budget vs actual
Budget revenue was INR 47.0 crore and actual was INR 47.0 crore (-0.0%).
Drivers (INR crore): volume -0.68, mix +0.67, price -0.00.

Operating profit: budget INR 0.84 crore, actual INR 0.80 crore.

## Forecast accuracy
Model used for budgets: **Seasonal naive**, selected on the 2025 holdout.

| Test year | Model | WAPE | Bias |
|---|---|---|---|
| 2025 | Seasonal naive | 7.1% | +1.4% |
| 2025 | Holt-Winters | 7.3% | -0.5% |
| 2025 | Gradient boosting | 7.3% | +2.1% |
| 2026 | Seasonal naive | 6.3% | +1.5% |
| 2026 | Holt-Winters | 5.6% | -1.1% |
| 2026 | Gradient boosting | 6.3% | +2.1% |

## 2027 budget
| Scenario | Revenue (INR crore) | Operating profit (INR crore) |
|---|---|---|
| Downside | 47.9 | -2.6 |
| Base | 54.3 | 2.0 |
| Upside | 59.2 | 4.0 |

Monte Carlo (10,000 runs): median operating profit 1.9 crore, 90% range -1.2 to 5.2 crore, probability of loss 16.0%.
