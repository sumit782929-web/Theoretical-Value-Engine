# Indian Market Quant Research Engine

Research code for NSE equities, stock futures and Nifty options. Not investment advice.

## What it does
- Builds split, bonus and rights adjusted daily prices
- Estimates a theoretical daily price from market and industry moves
- Tests price, volume and quarterly results signals with costs
- Prices stock futures (cost of carry) and Nifty options (Black-76, Heston comparison)

## Results (backtests, 0.10% cost)
| Test | Outcome |
|---|---|
| 5-day price gap rules | Negative after costs |
| 20-day price rules | Failed the robustness checks |
| Quarterly results ranking | About +3% a year long-short, modest |
| Boosted trees | +7.8% a year 2015-26, only +0.1% in 2023-26 |
| Boosted trees, futures stocks only, 2022-26 | -2.2% a year |
| Heston vs quadratic volatility curve | Quadratic fit was better |

## Limits
Today's industry labels and company list are used in places, financials may be revised,
and the futures-only test uses cash prices without margin or lot sizes.

## Run
Data is not included. Put your own files in `data/`, using the file names the scripts expect.

    pip install -r requirements.txt
    python run_all.py
    python screen.py top
    python slow_test.py
    python ml_test.py
    python full_stats.py
    python heston_test.py
