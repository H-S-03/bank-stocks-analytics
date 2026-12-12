# Banking Stocks Reliability in Trading Application of Analytics

Financial Analytics group project (SBM-NMIMS), Group 3. Daily-price analysis of six Indian banks
(Bank of Maharashtra, South Indian Bank, Punjab & Sind Bank, Federal Bank, IDBI Bank, AU Small Finance Bank)
from January 2021 to December 2026.

## What the app shows
| Page | Content | Computed |
|---|---|---|
| Overview | Coverage, data source, assumptions | - |
| As-Is market view | Return, volatility, Sharpe, drawdown, skew/kurtosis, correlation (LN and Average methods) | live |
| Portfolio optimisation | Equal weight, minimum variance, maximum Sharpe, efficient frontier, VaR/CVaR, weight cap, out-of-sample check | live |
| Economic events | Portfolio return around COVID wave 2, Russia-Ukraine, RBI hikes, Adani-Hindenburg, SVB, election 2024, repo cut, tariffs (editable table) | live |
| Lag model | Distributed lag (short-run vs long-run) and Koyck lambda / mean lag | from notebook output |
| Algo trading | MA crossover, RSI, MACD, MA+RSI, MA+Volume vs buy & hold; strategy chosen on train data, judged on test data | live |
| Scorecard | Rank-based bank scorecard with adjustable weights | from notebook output |
| Fundamentals & ML | Annual ROA/ROE/NIM/GNPA, 0/1 outcome, Logistic / Tree / Forest results | from notebook output |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Push this folder to a public GitHub repository (keep `app.py` and `data/` at the top level).
2. Go to share.streamlit.io, sign in with GitHub, choose **New app**.
3. Pick the repository, branch `main`, main file `app.py`, then **Deploy**.

## Data
`data/prices_daily.csv` and `data/volume_daily.csv`: NSE daily close and volume (TejHQ / NSE bhavcopy), 1 Jan 2021 to 10 Dec 2026.
Federal Bank (2015) and AU Small Finance Bank (1:1 bonus, 9 Jun 2022) are adjusted for corporate actions.
Other CSVs are exports from the Colab notebooks (`Group3_PartA`, `Group3_PartB`).

## Assumptions
Risk-free rate 6.5%, transaction cost 0.10% per position change, long-only, next-day execution, 252 trading days.
Past performance does not guarantee future results; this is a classroom project, not investment advice.
