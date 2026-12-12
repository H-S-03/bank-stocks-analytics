"""
Banking Stocks Reliability in Trading Application of Analytics
Financial Analytics project - Group 3 (SBM-NMIMS)

Streamlit dashboard. Prices/volumes come from the NSE daily file (data/prices_daily.csv, data/volume_daily.csv).
As-Is, portfolio, events and algo-trading pages are computed LIVE from those prices.
Lag-model, scorecard and ML pages show the results exported from the Colab notebooks.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

st.set_page_config(page_title="Bank Stocks Analytics", page_icon="📈", layout="wide")



def apply_style():
    """Soft gradient background, card-style metrics and a maroon accent. Adapts to the viewer's light/dark theme."""
    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = False
    bg = ("linear-gradient(135deg, #0f172a 0%, #1e293b 100%)" if dark
          else "linear-gradient(135deg, #fff5f5 0%, #f4f7fb 45%, #e6edf7 100%)")
    card = "rgba(255,255,255,0.06)" if dark else "rgba(255,255,255,0.80)"
    st.markdown(
        f"""<style>
        .stApp {{ background: {bg}; }}
        [data-testid="stMetric"] {{ background: {card}; padding: 12px 16px; border-radius: 12px;
                                   box-shadow: 0 1px 4px rgba(0,0,0,.10); }}
        h1 {{ border-bottom: 3px solid #b71c1c; padding-bottom: .35rem; }}
        </style>""",
        unsafe_allow_html=True,
    )


apply_style()

DATA = Path(__file__).parent / "data"
TD = 252  # trading days per year


# ----------------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------------
@st.cache_data
def load_prices(full):
    """full=False: project period (Jan 2021 onward). full=True: all history where every bank has a price."""
    if not full:
        return pd.read_csv(DATA / "prices_daily.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA / "prices_full.csv", index_col=0, parse_dates=True)
    return d.ffill(limit=3).dropna(how="any")


@st.cache_data
def load_volume(full):
    if not full:
        return pd.read_csv(DATA / "volume_daily.csv", index_col=0, parse_dates=True)
    d = pd.read_csv(DATA / "volume_full.csv", index_col=0, parse_dates=True)
    return d.reindex(load_prices(True).index).ffill(limit=3)


@st.cache_data
def load_csv(name, **kw):
    return pd.read_csv(DATA / name, **kw)


# College logo: put a file named logo.png (or logo.jpg) next to app.py in the repository. Skipped if absent.
for _n in ("logo.png", "logo.jpg", "logo.jpeg", "logo.webp"):
    if (Path(__file__).parent / _n).exists():
        st.sidebar.image(str(Path(__file__).parent / _n), width=190)
        break
st.sidebar.title("📈 Bank Stocks Analytics")
HIST = st.sidebar.radio("Price history", ["Project period (Jan 2021 onward)", "Full history (Jul 2017 onward)"],
                        help="The assignment uses Jan 2021 onward. Full history starts when AU Small Finance Bank was listed "
                             "and adds the 2018 IL&FS crisis and the 2020 COVID crash.")
FULL = HIST.startswith("Full")
px_all = load_prices(FULL)
vol_all = load_volume(FULL)
BANKS = list(px_all.columns)

# ----------------------------------------------------------------------------------------------
# Helper functions (same logic as the Colab notebook)
# ----------------------------------------------------------------------------------------------
def load_dlm():
    """Lag-model results for the selected price history. Returns (dlm, koyck, lag_table, matches_selected_period)."""
    tag = "full" if FULL else "project"
    if (DATA / f"dlm_results_{tag}.csv").exists():
        dlm = load_csv(f"dlm_results_{tag}.csv", index_col=0)
        kk = load_csv(f"koyck_results_{tag}.csv", index_col=0)
        lags = load_csv(f"dlm_lags_{tag}.csv") if (DATA / f"dlm_lags_{tag}.csv").exists() else None
        return dlm, kk, lags, True
    if (DATA / "dlm_results_project.csv").exists():      # fall back to the Jan 2021 results
        dlm = load_csv("dlm_results_project.csv", index_col=0)
        kk = load_csv("koyck_results_project.csv", index_col=0)
        lags = load_csv("dlm_lags_project.csv") if (DATA / "dlm_lags_project.csv").exists() else None
    else:
        dlm, kk, lags = load_csv("dlm_results.csv", index_col=0), load_csv("koyck_results.csv", index_col=0), None
    return dlm, kk, lags, not FULL


def returns(prices, method):
    """LN = ln(Pt/Pt-1); Avg = simple return Pt/Pt-1 - 1."""
    return np.log(prices / prices.shift(1)).dropna() if method == "LN" else prices.pct_change().dropna()


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def port_stats(w, mu, cov, rf):
    r = float(w @ mu)
    v = float(np.sqrt(w @ cov @ w))
    return r, v, (r - rf) / v


def optimise(mu, cov, rf, cap):
    n = len(mu)
    w0 = np.repeat(1 / n, n)
    bnds = [(0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    minvar = minimize(lambda w: w @ cov @ w, w0, bounds=bnds, constraints=cons, method="SLSQP").x
    maxsh = minimize(lambda w: -port_stats(w, mu, cov, rf)[2], w0, bounds=bnds, constraints=cons, method="SLSQP").x
    front = []
    for t in np.linspace(mu.min(), mu.max(), 30):
        c2 = cons + [{"type": "eq", "fun": lambda w, t=t: w @ mu - t}]
        res = minimize(lambda w: w @ cov @ w, w0, bounds=bnds, constraints=c2, method="SLSQP")
        if res.success:
            front.append((np.sqrt(res.x @ cov @ res.x), t))
    return w0, np.clip(minvar, 0, 1), np.clip(maxsh, 0, 1), np.array(front)


def var_cvar(w, daily, level=0.05):
    p = daily.values @ w
    q = np.quantile(p, level)
    return -q, -p[p <= q].mean()


def rsi(s, n=14):
    d = s.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False).mean()
    rd = dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / rd)


def macd(s, f=12, sl=26, sg=9):
    line = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return line, line.ewm(span=sg, adjust=False).mean()


def rsi_position(r, lo=30, hi=70):
    pos, state = np.zeros(len(r)), 0
    for i, v in enumerate(r.values):
        if not np.isnan(v):
            if state == 0 and v < lo:
                state = 1
            elif state == 1 and v > hi:
                state = 0
        pos[i] = state
    return pd.Series(pos, index=r.index)


def signals(p, v, short_ma, long_ma):
    """Long-only positions (1 = invested, 0 = cash) for each strategy."""
    sma_s, sma_l = p.rolling(short_ma).mean(), p.rolling(long_ma).mean()
    r = rsi(p)
    line, sig = macd(p)
    trend = (sma_s > sma_l).astype(float).where(sma_l.notna(), 0.0)
    vol_up = (v.rolling(5).mean() > v.rolling(20).mean()).astype(float)  # rising participation
    return {
        "MA crossover": trend,
        "RSI (30/70)": rsi_position(r),
        "MACD": (line > sig).astype(float),
        "MA + RSI": (trend.astype(bool) & (r < 70)).astype(float),
        "MA + Volume": (trend.astype(bool) & vol_up.astype(bool)).astype(float),
        "Buy & hold": pd.Series(1.0, index=p.index),
    }


def perf(r, rf):
    r = r.dropna()
    if len(r) < 30:
        return dict(CAGR=np.nan, Vol=np.nan, Sharpe=np.nan, MaxDD=np.nan)
    cagr = (1 + r).prod() ** (TD / len(r)) - 1
    vol = r.std() * np.sqrt(TD)
    return dict(CAGR=cagr, Vol=vol, Sharpe=(cagr - rf) / vol if vol > 0 else np.nan, MaxDD=max_drawdown(r))


def trade_stats(pos, net):
    on = pos == 1
    if on.sum() == 0:
        return 0, np.nan
    run = (pos.diff().fillna(pos.iloc[0]) != 0).cumsum()
    tr = net[on].groupby(run[on]).apply(lambda x: (1 + x).prod() - 1)
    return len(tr), float((tr > 0).mean())


@st.cache_data
def backtest(short_ma, long_ma, cost, train_end, rf, full):
    """Back-test every strategy on every bank. Next-day execution, cost on each position change."""
    r_all = px_all.pct_change().dropna()
    rows, curves = [], {}
    for b in BANKS:
        sig = signals(px_all[b], vol_all[b], short_ma, long_ma)
        r = r_all[b]
        for name, pos in sig.items():
            pos_s = pos.shift(1).reindex(r.index).fillna(0)
            c = COST_ZERO if name == "Buy & hold" else cost * pos_s.diff().abs().fillna(pos_s.abs())
            net = pos_s * r - c
            curves[(b, name)] = net
            for per, mask in [("Train", net.index <= train_end), ("Test", net.index > train_end)]:
                m = perf(net[mask], rf)
                n_tr, win = trade_stats(pos_s[mask], net[mask])
                rows.append({"Bank": b, "Strategy": name, "Period": per, **m, "Trades": n_tr, "Win rate": win})
    return pd.DataFrame(rows), pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in curves.items()})


COST_ZERO = 0.0

# ----------------------------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------------------------
page = st.sidebar.radio(
    "Page",
    ["Overview", "Bank view (pick a bank)", "As-Is market view", "Portfolio optimisation", "Economic events",
     "Lag model (short vs long run)", "Algo trading", "Scorecard & recommendation", "Fundamentals & ML", "Portfolio analytics (10 stocks)"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Financial Analytics | SBM-NMIMS | Group 3")
st.sidebar.markdown("**Group members**  \nHarshita Jain  \nHimesh Singhi  \nPreyansh Parashar")

# These three pages show notebook results, so the price-history toggle does not change them.
_NOTE = {
    "Fundamentals & ML": "This page uses annual (financial-year) bank data, which does not depend on the daily price history. "
                         "The price-history toggle does not change it.",
    "Portfolio analytics (10 stocks)": "This page uses its own monthly price data (Aug 2021 to Jul 2026) for 10 large-cap stocks. "
                                       "The price-history toggle does not change it.",
}
if FULL and page in _NOTE:
    st.info(_NOTE[page])


# ==============================================================================================
# 1. Overview
# ==============================================================================================
if page == "Overview":
    st.title("Banking stocks reliability in trading application of analytics")
    st.write("Daily-price analysis of six Indian banks, from January 2021 to date: as-is market view, portfolio "
             "optimisation, economic-event impact, distributed lag model, algorithmic trading and a final scorecard.")
    c = st.columns(4)
    c[0].metric("Banks", len(BANKS))
    c[1].metric("Trading days", f"{len(px_all):,}")
    c[2].metric("From", str(px_all.index[0].date()))
    c[3].metric("To", str(px_all.index[-1].date()))
    st.subheader("Banks covered")
    st.write(", ".join(BANKS))
    st.subheader("Data and adjustments")
    st.markdown(
        "- **Source:** NSE daily close and volume file (TejHQ / NSE bhavcopy). Cross-check against Bloomberg `PX_LAST` where available.\n"
        "- **Corporate actions:** Federal Bank (price halved 8 Jul 2015) and AU Small Finance Bank (1:1 bonus, 9 Jun 2022) are "
        "adjusted so that returns are not distorted. AU volume before the bonus is doubled for the same reason.\n"
        "- **Return methods:** LN return = ln(Pt/Pt-1); Average (simple) return = Pt/Pt-1 - 1. Annual figures = mean x 252, "
        "volatility = std x sqrt(252).\n"
        "- **Assumptions:** risk-free rate 6.5% (changeable in the sidebar of each page), 0.10% transaction cost per position "
        "change, long-only portfolios and strategies."
    )
    st.subheader("Rebased prices (start = 100)")
    st.plotly_chart(px.line(px_all / px_all.iloc[0] * 100).update_layout(yaxis_title="Index", legend_title=""),
                    width="stretch")

elif page == "Bank view (pick a bank)":
    st.title("Bank view: pick a bank, see all its numbers")
    bank = st.selectbox("Choose a bank", BANKS)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    p_b = px_all[bank]
    r_b = p_b.pct_change().dropna()
    c = st.columns(5)
    c[0].metric("Last close", f"{p_b.iloc[-1]:,.2f}")
    c[1].metric("Annual return", f"{r_b.mean() * TD:.1%}")
    c[2].metric("Annual volatility", f"{r_b.std() * np.sqrt(TD):.1%}")
    c[3].metric("Sharpe ratio", f"{(r_b.mean() * TD - rf) / (r_b.std() * np.sqrt(TD)):.2f}")
    c[4].metric("Max drawdown", f"{max_drawdown(r_b):.1%}")
    st.caption(f"Price history in use: {p_b.index[0].date()} to {p_b.index[-1].date()} (change it with the sidebar toggle).")
    t1, t2, t3, t4, t5 = st.tabs(["Price and risk", "Lag model", "Algo trading", "Portfolio weight", "Fundamentals and rank"])

    with t1:
        ma = st.slider("Moving average (days)", 5, 200, 50, key="bv_ma")
        fig = go.Figure()
        fig.add_scatter(x=p_b.index, y=p_b, name="Close")
        fig.add_scatter(x=p_b.index, y=p_b.rolling(ma).mean(), name=f"MA{ma}")
        fig.update_layout(title=f"{bank}: price")
        st.plotly_chart(fig, width="stretch")
        dd = (1 + r_b).cumprod() / (1 + r_b).cumprod().cummax() - 1
        st.plotly_chart(px.area(dd, title=f"{bank}: drawdown from previous peak").update_layout(showlegend=False, yaxis_tickformat=".0%",
                                                                                              yaxis_title="", xaxis_title=""), width="stretch")
        cr = px_all.pct_change().dropna().corr()[bank].drop(bank).sort_values(ascending=False)
        st.markdown("**Correlation of daily returns with the other banks**")
        st.dataframe(cr.to_frame("Correlation").style.format("{:.2f}"), width="stretch")

    with t2:
        dlm, kk, lags, exact = load_dlm()
        if not exact:
            st.warning("Lag-model results for the full history have not been added yet, so these are the Jan 2021 onward results.")
        d = dlm.loc[bank]
        rows = []
        for v in ["NiftyBank", "USDINR", "Crude", "IndiaVIX"]:
            jc = [x for x in dlm.columns if x.startswith(f"{v} lags") and x.endswith("joint p")]
            kv = kk[(kk["Bank"] == bank) & (kk["Variable"] == v)]
            rows.append({"Variable": v, "Short-run effect": d[f"{v} short-run"], "Long-run effect": d[f"{v} long-run"],
                         "Long-run p-value": d[f"{v} LR p"],
                         "Significant (5%)": "Yes" if d[f"{v} LR p"] < 0.05 else "No",
                         "Lags 1+ joint p": d[jc[0]] if jc else np.nan,
                         "Koyck lambda": kv["lambda"].iloc[0] if len(kv) else np.nan,
                         "Mean lag (days)": kv["Mean lag (days)"].iloc[0] if len(kv) else np.nan})
        st.dataframe(pd.DataFrame(rows).set_index("Variable").style.format(
            {"Short-run effect": "{:.3f}", "Long-run effect": "{:.3f}", "Long-run p-value": "{:.4f}", "Lags 1+ joint p": "{:.4f}",
             "Koyck lambda": "{:.3f}", "Mean lag (days)": "{:.2f}"}, na_rep="-"), width="stretch")
        st.caption(f"Best lag by BIC: {int(d['Best lag (BIC)'])}" +
                   (f", by AIC: {int(d['Best lag (AIC)'])}" if "Best lag (AIC)" in dlm.columns else "") +
                   f". Adjusted R-squared: {d['Adj R2']:.3f}. A dash means the value does not exist (for example no mean lag when lambda is not between 0 and 1).")
        if lags is not None:
            lv = st.selectbox("Show lag-by-lag effect of", ["USDINR", "Crude", "IndiaVIX"], key="bv_lagvar")
            ls = lags[(lags["Bank"] == bank) & (lags["Variable"] == lv)]
            st.plotly_chart(px.bar(ls, x="Lag", y="Coef", title=f"{bank}: effect of {lv} by lag (days)",
                                   color=np.where(ls["p-value"] < 0.05, "Significant (5%)", "Not significant"),
                                   color_discrete_map={"Significant (5%)": "#b71c1c", "Not significant": "#9aa5b1"}).update_layout(legend_title=""),
                            width="stretch")

    with t3:
        res_b, _ = backtest(10, 26, 0.001, "2023-12-29", rf, FULL)
        tr_b = res_b[(res_b.Bank == bank) & (res_b.Period == "Train") & (res_b.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        te_b = res_b[(res_b.Bank == bank) & (res_b.Period == "Test")].set_index("Strategy")
        pick_b = tr_b.iloc[0]["Strategy"]
        st.markdown(f"**Best strategy on train data (to Dec 2023): {pick_b}.** Test Sharpe {te_b.loc[pick_b, 'Sharpe']:.2f} "
                    f"versus buy & hold {te_b.loc['Buy & hold', 'Sharpe']:.2f}.")
        st.dataframe(te_b[["CAGR", "Vol", "Sharpe", "MaxDD", "Trades", "Win rate"]].style.format(
            {"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}", "Trades": "{:.0f}", "Win rate": "{:.0%}"}), width="stretch")
        st.caption("Live back-test, test period only (MA 10/26, 0.1% cost). Open the Algo trading page to change the parameters.")
        if (DATA / "algo_backtest_results.csv").exists():
            ab = load_csv("algo_backtest_results.csv", index_col=0)
            ab = ab[(ab.Bank == bank) & (ab.Period == "Out-of-sample")].drop(columns=["Bank", "Period"]).set_index("Strategy")
            st.markdown("**Colab notebook back-test (out-of-sample)**")
            st.dataframe(ab.style.format({"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}", "Trades": "{:.0f}", "Win rate": "{:.0%}"}),
                         width="stretch")

    with t4:
        r_all_b = px_all.pct_change().dropna()
        ew_b, mv_b, ms_b, _ = optimise(r_all_b.mean().values * TD, r_all_b.cov().values * TD, rf, 1.0)
        i = BANKS.index(bank)
        a, b2, c2 = st.columns(3)
        a.metric("Equal-weight portfolio", f"{ew_b[i]:.1%}")
        b2.metric("Min-variance portfolio", f"{mv_b[i]:.1%}")
        c2.metric("Max-Sharpe portfolio", f"{ms_b[i]:.1%}")
        wb = pd.DataFrame({"Min variance": mv_b, "Max Sharpe": ms_b}, index=BANKS)
        st.plotly_chart(px.bar(wb, barmode="group", title="Weights of all six banks (selected bank highlighted in the table below)")
                        .update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title=""), width="stretch")
        st.dataframe(wb.loc[[bank]].style.format("{:.1%}"), width="stretch")
        st.caption("Long-only, no weight cap, average returns, whole selected price history. A weight of 0% means the optimiser leaves the bank out.")

    with t5:
        ann_b = load_csv("bank_annual_with_outcomes.csv")
        ab_ = ann_b[ann_b.Bank == bank]
        metric_b = st.selectbox("Metric over the years", ["Comp_Z", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "Cost-to-Income", "P/B"], key="bv_metric")
        peer = ann_b.groupby("FY_End")[metric_b].mean().rename("Average of all banks")
        figf = go.Figure()
        figf.add_scatter(x=ab_["FY_End"], y=ab_[metric_b], name=bank, mode="lines+markers")
        figf.add_scatter(x=peer.index, y=peer, name="Average of all banks", mode="lines", line=dict(dash="dash"))
        figf.update_layout(title=f"{bank}: {metric_b}")
        st.plotly_chart(figf, width="stretch")
        last = ab_.iloc[-1]
        st.markdown(f"**Latest year ({last['Fiscal Year']})**")
        st.dataframe(last[["Total Assets", "Net Profit", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "P/B", "Comp_Z", "Target"]]
                     .astype(float).round(3).to_frame("Value"), width="stretch")
        nbsc_b = load_csv("scorecard.csv", index_col=0).sort_values("Overall rank score (lower = better)")
        rank_b = list(nbsc_b.index).index(bank) + 1
        st.markdown(f"**Notebook scorecard rank: {rank_b} of {len(nbsc_b)}** (score {nbsc_b.loc[bank, 'Overall rank score (lower = better)']:.2f}). "
                    "Open the Scorecard page for the live version with adjustable weights.")

# ==============================================================================================
# 2. As-Is
# ==============================================================================================
elif page == "As-Is market view":
    st.title("As-Is market view")
    method = st.sidebar.radio("Return method", ["LN", "Avg"], horizontal=True)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    start, end = st.sidebar.select_slider("Period", options=list(px_all.index.date),
                                          value=(px_all.index[0].date(), px_all.index[-1].date()))
    p = px_all.loc[str(start):str(end)]
    r_ln, r_sm = returns(p, "LN"), returns(p, "Avg")
    r = r_ln if method == "LN" else r_sm
    rows = []
    for b in BANKS:
        rows.append({
            "Bank": b,
            f"Ann return ({method})": r[b].mean() * TD,
            f"Ann vol ({method})": r[b].std() * np.sqrt(TD),
            "CAGR (price)": (p[b].iloc[-1] / p[b].iloc[0]) ** (TD / len(r_sm)) - 1,
            "Sharpe": (r_sm[b].mean() * TD - rf) / (r_sm[b].std() * np.sqrt(TD)),
            "Max drawdown": max_drawdown(r_sm[b]),
            "Skew": r_sm[b].skew(),
            "Excess kurtosis": r_sm[b].kurt(),
        })
    tbl = pd.DataFrame(rows).set_index("Bank")
    pct = [c for c in tbl.columns if c not in ("Sharpe", "Skew", "Excess kurtosis")]
    st.dataframe(tbl.style.format("{:.2%}", subset=pct).format("{:.2f}", subset=["Sharpe", "Skew", "Excess kurtosis"]),
                 width="stretch")
    st.caption("LN and Average returns differ because ln(1+r) < r; the gap grows with volatility. "
               "Excess kurtosis well above 0 means fat tails (large moves are more common than a normal curve suggests).")
    a, b_ = st.columns(2)
    sel = a.multiselect("Banks to plot", BANKS, default=BANKS)
    a.plotly_chart(px.line(p[sel] / p[sel].iloc[0] * 100, title="Price rebased to 100").update_layout(legend_title=""),
                   width="stretch")
    eq = (1 + r_sm[sel]).cumprod()
    b_.plotly_chart(px.line(eq / eq.cummax() - 1, title="Drawdown").update_layout(legend_title="", yaxis_tickformat=".0%"),
                    width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.imshow(r_ln.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=0, zmax=1,
                              title="Correlation of daily LN returns"), width="stretch")
    roll = r_sm[sel].rolling(60).std() * np.sqrt(TD)
    c2.plotly_chart(px.line(roll, title="Rolling 60-day annualised volatility").update_layout(legend_title="", yaxis_tickformat=".0%"),
                    width="stretch")

# ==============================================================================================
# 3. Portfolio
# ==============================================================================================
elif page == "Portfolio optimisation":
    st.title("Portfolio optimisation (long-only)")
    method = st.sidebar.radio("Return method", ["LN", "Avg"], horizontal=True)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    cap = st.sidebar.slider("Maximum weight per bank", 0.20, 1.00, 1.00, 0.05,
                            help="1.00 = no cap. A cap such as 0.40 forces diversification.")
    sel = st.sidebar.multiselect("Banks in portfolio", BANKS, default=BANKS)
    if len(sel) < 2:
        st.warning("Select at least two banks.")
        st.stop()
    cap = max(cap, 1 / len(sel))
    daily = returns(px_all[sel], method)
    mu, cov = daily.mean().values * TD, daily.cov().values * TD
    ew, mv, ms, front = optimise(mu, cov, rf, cap)
    ports = {"Equal weight": ew, "Min variance": mv, "Max Sharpe": ms}
    rows = []
    for k, w in ports.items():
        r_, v_, s_ = port_stats(w, mu, cov, rf)
        var, cvar = var_cvar(w, daily)
        rows.append({"Portfolio": k, "Return": r_, "Volatility": v_, "Sharpe": s_, "VaR 95% (1d)": var, "CVaR 95% (1d)": cvar})
    ptab = pd.DataFrame(rows).set_index("Portfolio")
    st.dataframe(ptab.style.format("{:.2%}", subset=["Return", "Volatility", "VaR 95% (1d)", "CVaR 95% (1d)"]).format("{:.2f}", subset=["Sharpe"]),
                 width="stretch")
    c1, c2 = st.columns([3, 2])
    rng = np.random.default_rng(123)
    rnd = rng.dirichlet(np.ones(len(sel)), 4000)
    rnd = rnd[(rnd <= cap + 1e-9).all(axis=1)]
    rs = np.array([port_stats(w, mu, cov, rf) for w in rnd]) if len(rnd) else np.empty((0, 3))
    fig = go.Figure()
    if len(rs):
        fig.add_trace(go.Scatter(x=rs[:, 1], y=rs[:, 0], mode="markers", name="Random portfolios",
                                 marker=dict(size=4, color=rs[:, 2], colorscale="Viridis", showscale=True,
                                             colorbar=dict(title="Sharpe")), opacity=0.6))
    if len(front):
        fig.add_trace(go.Scatter(x=front[:, 0], y=front[:, 1], mode="lines", name="Efficient frontier", line=dict(color="red", width=3)))
    for k, sym in [("Equal weight", "square"), ("Min variance", "diamond"), ("Max Sharpe", "star")]:
        r_, v_, _ = port_stats(ports[k], mu, cov, rf)
        fig.add_trace(go.Scatter(x=[v_], y=[r_], mode="markers", name=k, marker=dict(size=15, symbol=sym, line=dict(color="black", width=1))))
    fig.update_layout(title=f"Risk vs return ({method} method)", xaxis_title="Annual volatility", yaxis_title="Annual return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    c1.plotly_chart(fig, width="stretch")
    wdf = pd.DataFrame(ports, index=sel)
    c2.plotly_chart(px.bar(wdf, barmode="group", title="Portfolio weights").update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title=""),
                    width="stretch")
    st.dataframe(wdf.style.format("{:.1%}"), width="stretch")
    own = pd.Series(np.sqrt(np.diag(cov)), index=sel)
    st.caption(f"Diversification: individual bank volatilities range {own.min():.1%} to {own.max():.1%}; the minimum-variance "
               f"portfolio has {ptab.loc['Min variance', 'Volatility']:.1%}.")

    if (DATA / "portfolio_stats_LN.csv").exists():
        with st.expander("Colab notebook results (daily data, Jan 2021 onward): LN vs average returns"):
            st.caption("These are the numbers saved by the Part B notebook (risk-free rate 6.5%, no weight cap). "
                       "They match this page when 'Project period', no cap and the same method are selected.")
            for m_, nm_ in [("LN", "Log (LN) returns"), ("Avg", "Average (simple) returns")]:
                if (DATA / f"portfolio_stats_{m_}.csv").exists():
                    st.markdown(f"**{nm_}**")
                    a_, b_ = st.columns([3, 2])
                    ps_ = load_csv(f"portfolio_stats_{m_}.csv", index_col=0)
                    a_.dataframe(ps_.style.format("{:.2%}", subset=[c for c in ps_.columns if c != "Sharpe"]).format("{:.2f}", subset=["Sharpe"]),
                                 width="stretch")
                    ws_ = load_csv(f"portfolio_weights_{m_}.csv", index_col=0)
                    b_.dataframe(ws_.style.format("{:.1%}"), width="stretch")
            st.caption("Average returns give a higher Sharpe than LN returns because arithmetic means of volatile stocks are larger than "
                       "log means (volatility drag). Federal Bank gets the largest max-Sharpe weight under both methods.")

    st.subheader("Out-of-sample check: do optimised weights hold up?")
    st.caption("Weights are estimated on the data up to the split date and then judged on the data after it. "
               "A big gap between in-sample and out-of-sample Sharpe means the optimiser over-fitted history.")
    split = st.select_slider("Split date", options=list(daily.index.date[60:-60]),
                             value=pd.Timestamp("2023-12-29").date() if pd.Timestamp("2023-12-29") in daily.index else daily.index.date[len(daily) // 2])
    tr, te = daily.loc[:str(split)], daily.loc[str(split):].iloc[1:]
    mu_t, cov_t = tr.mean().values * TD, tr.cov().values * TD
    w_e, w_m, w_s, _ = optimise(mu_t, cov_t, rf, cap)
    rows = []
    for k, w in {"Equal weight": w_e, "Min variance": w_m, "Max Sharpe": w_s}.items():
        ins = port_stats(w, mu_t, cov_t, rf)
        mu_o, cov_o = te.mean().values * TD, te.cov().values * TD
        oos = port_stats(w, mu_o, cov_o, rf)
        rows.append({"Portfolio": k, "In-sample Sharpe": ins[2], "Out-of-sample return": oos[0],
                     "Out-of-sample vol": oos[1], "Out-of-sample Sharpe": oos[2]})
    st.dataframe(pd.DataFrame(rows).set_index("Portfolio").style.format("{:.2%}", subset=["Out-of-sample return", "Out-of-sample vol"])
                 .format("{:.2f}", subset=["In-sample Sharpe", "Out-of-sample Sharpe"]), width="stretch")

# ==============================================================================================
# 4. Events
# ==============================================================================================
elif page == "Economic events":
    st.title("Impact of economic events on the bank portfolio")
    st.caption("Equal-weight portfolio of the selected banks, daily rebalanced. Day 0 = first trading day on or after the event date. "
               "The event table is editable - add or correct events and dates (verify them against a news source before presenting). "
               "Events before 2021 appear only when 'Full history' is selected in the sidebar.")
    default = pd.DataFrame({
        "Event": ["IL&FS default shock", "Yes Bank moratorium", "COVID crash (lockdown)", "COVID second wave peak", "Russia invades Ukraine", "RBI surprise repo hike", "Adani-Hindenburg report",
                  "SVB collapse", "India general election result", "RBI first repo cut of cycle", "US reciprocal tariffs announced"],
        "Date": pd.to_datetime(["2018-09-21", "2020-03-06", "2020-03-23", "2021-04-12", "2022-02-24", "2022-05-04", "2023-01-24", "2023-03-10", "2024-06-04", "2025-02-07", "2025-04-02"]),
    })
    ev = st.data_editor(default, num_rows="dynamic", width="stretch",
                        column_config={"Date": st.column_config.DateColumn("Date")})
    sel = st.sidebar.multiselect("Banks in portfolio", BANKS, default=BANKS)
    port = px_all[sel].pct_change().dropna().mean(axis=1)
    sd = port.std()
    rows, paths = [], {}
    for _, e in ev.dropna().iterrows():
        d = pd.Timestamp(e["Date"])
        pos = port.index.searchsorted(d)
        if pos < 10 or pos + 20 >= len(port):
            continue
        d0 = port.iloc[pos]
        rows.append({"Event": e["Event"], "Day 0 date": port.index[pos].date(), "Day 0 return": d0, "Day 0 z-score": d0 / sd,
                     "Pre (-5 to -1)": (1 + port.iloc[pos - 5:pos]).prod() - 1,
                     "Post (0 to +5)": (1 + port.iloc[pos:pos + 6]).prod() - 1,
                     "Post (0 to +20)": (1 + port.iloc[pos:pos + 21]).prod() - 1})
        paths[e["Event"]] = (1 + port.iloc[pos - 10:pos + 21]).cumprod().values / (1 + port.iloc[pos - 10:pos]).prod() - 1
    if not rows:
        st.info("No events with enough data around them.")
        st.stop()
    et = pd.DataFrame(rows).set_index("Event")
    st.dataframe(et.style.format("{:.2%}", subset=["Day 0 return", "Pre (-5 to -1)", "Post (0 to +5)", "Post (0 to +20)"])
                 .format("{:.1f}", subset=["Day 0 z-score"]), width="stretch")
    st.caption("z-score = day-0 return divided by the portfolio's normal daily standard deviation. Beyond +/-2 is an unusual day.")
    st.plotly_chart(px.bar(et["Day 0 return"], title="Day-0 portfolio return by event").update_layout(yaxis_tickformat=".1%", showlegend=False),
                    width="stretch")
    chosen = st.selectbox("Event path", list(paths))
    xs = list(range(-10, 21))
    st.plotly_chart(px.line(x=xs, y=paths[chosen], title=f"{chosen}: cumulative return from day -10 (0 = event day)",
                            labels={"x": "Trading days from event", "y": "Cumulative return"}).add_vline(x=0, line_dash="dash")
                    .update_layout(yaxis_tickformat=".1%"), width="stretch")

# ==============================================================================================
# 5. Lag model
# ==============================================================================================
elif page == "Lag model (short vs long run)":
    st.title("Distributed lag model: short-run and long-run dependence")
    dlm, kk, lags, exact = load_dlm()
    new_model = "Horizon (lags)" in dlm.columns
    if not exact:
        st.warning("Lag-model results for the full history have not been added yet, so this page shows the **Jan 2021 onward** results.")
    if new_model:
        h = int(dlm["Horizon (lags)"].iloc[0])
        st.markdown(
            f"Daily bank return regressed on **lags 0 to {h}** of USD/INR, crude oil and India VIX (all LN changes), with the same-day Nifty Bank "
            f"return as a market control. Newey-West standard errors. **Short-run effect** = lag-0 coefficient; **long-run effect** = sum of lags 0 to {h}. "
            f"A joint test checks whether lags 1 to {h} matter at all. The Koyck model gives lambda and the mean lag.")
    else:
        st.markdown(
            "Daily bank return regressed on lags of Nifty Bank, USD/INR, crude and India VIX (all LN changes). "
            "Lag length chosen by BIC, Newey-West standard errors. **Short-run effect** = lag-0 coefficient; "
            "**long-run effect** = sum of all lag coefficients. The Koyck model gives lambda and the mean lag.")
    st.caption(f"Estimation period: {'Jul 2017 onward' if FULL and exact else 'Jan 2021 onward'}.")
    var = st.selectbox("Variable", ["NiftyBank", "USDINR", "Crude", "IndiaVIX"])
    banks_sel = st.multiselect("Banks to show", list(dlm.index), default=list(dlm.index)) or list(dlm.index)
    dlm_v = dlm.loc[banks_sel]
    sr, lr, pv = f"{var} short-run", f"{var} long-run", f"{var} LR p"
    jp = [c for c in dlm.columns if c.startswith(f"{var} lags") and c.endswith("joint p")]
    base_cols = [c for c in ["Best lag (BIC)", "Best lag (AIC)", "Adj R2"] if c in dlm.columns]
    show = dlm_v[base_cols + [sr, lr, pv] + jp].copy()
    show["Long-run significant (5%)"] = np.where(show[pv] < 0.05, "Yes", "No")
    if jp:
        show["Lagged effects (1+) significant"] = np.where(show[jp[0]] < 0.05, "Yes", "No")
    fmt = {"Adj R2": "{:.3f}", sr: "{:.3f}", lr: "{:.3f}", pv: "{:.4f}", **{c: "{:.4f}" for c in jp}}
    st.dataframe(show.style.format(fmt), width="stretch")
    fig = go.Figure()
    fig.add_bar(x=dlm_v.index, y=dlm_v[sr], name="Short-run")
    fig.add_bar(x=dlm_v.index, y=dlm_v[lr], name="Long-run")
    fig.update_layout(barmode="group", title=f"Sensitivity of each bank to {var}", yaxis_title="Coefficient")
    st.plotly_chart(fig, width="stretch")
    if lags is not None and var != "NiftyBank":
        bank_sel = st.selectbox("Bank for lag structure", banks_sel)
        ls = lags[(lags["Bank"] == bank_sel) & (lags["Variable"] == var)]
        fig2 = px.bar(ls, x="Lag", y="Coef", title=f"{bank_sel}: effect of {var} by lag (days)",
                      color=np.where(ls["p-value"] < 0.05, "Significant (5%)", "Not significant"),
                      color_discrete_map={"Significant (5%)": "#b71c1c", "Not significant": "#9aa5b1"})
        fig2.update_layout(legend_title="")
        st.plotly_chart(fig2, width="stretch")
    if new_model:
        with st.expander("Key findings (auto-written from the results for this period)", expanded=True):
            n, h = len(dlm), int(dlm["Horizon (lags)"].iloc[0])
            nb = dlm["NiftyBank long-run"]
            pts = [f"**Market control:** Nifty Bank dominates. Long-run beta runs from {nb.min():.2f} ({nb.idxmin()}) to {nb.max():.2f} "
                   f"({nb.idxmax()}), significant for {int((dlm['NiftyBank LR p'] < 0.05).sum())} of {n} banks."]
            pts.append(f"**Lag length:** BIC picks lag 0 for {int((dlm['Best lag (BIC)'] == 0).sum())} of {n} banks; "
                       f"AIC picks a lag above 0 for {int((dlm['Best lag (AIC)'] > 0).sum())}. Once the same-day index move is controlled, "
                       "little extra lagged information is needed.")
            joint_hits = []
            for v_, nm_ in [("USDINR", "USD/INR"), ("Crude", "Crude"), ("IndiaVIX", "India VIX")]:
                sig = dlm.index[dlm[f"{v_} LR p"] < 0.05]
                if len(sig):
                    txt = ", ".join(f"{b} ({'+' if dlm.loc[b, f'{v_} long-run'] > 0 else '-'})" for b in sig)
                    pts.append(f"**{nm_}:** significant long-run effect for {txt}.")
                else:
                    pts.append(f"**{nm_}:** no bank shows a significant long-run effect.")
                jc = f"{v_} lags 1-{h} joint p"
                if jc in dlm.columns:
                    joint_hits += [f"{b} / {nm_} (p={dlm.loc[b, jc]:.3f})" for b in dlm.index[dlm[jc] < 0.05]]
            pairs = n * 3
            pts.append(f"**Do lags 1-{h} matter?** {len(joint_hits)} of {pairs} bank-variable pairs pass the joint test at 5%"
                       f"{': ' + '; '.join(joint_hits) if joint_hits else ''}. About {pairs * 0.05:.1f} would pass by chance alone, "
                       "so the evidence for delayed effects is weak.")
            kn = kk[kk["Variable"] == "NiftyBank"].set_index("Bank")
            pos = kn[(kn["lambda"] > 0) & (kn["lambda"] < 1)]
            pts.append(f"**Koyck:** lambda is between 0 and 1 for {len(pos)} of {n} banks"
                       f"{' (mean lag ' + ', '.join(f'{b}: {m:.2f} d' for b, m in pos['Mean lag (days)'].items()) + ')' if len(pos) else ''}; "
                       "for the rest it is zero or negative, so there is no meaningful carry-over.")
            pts.append("**Reading:** news in USD/INR, crude and volatility is priced into these bank stocks the same day. "
                       "Short-run and long-run effects are therefore close, which is consistent with efficient daily pricing.")
            for t_ in pts:
                st.markdown("- " + t_)
    st.subheader(f"Koyck model ({var})")
    k = kk[(kk["Variable"] == var) & (kk["Bank"].isin(banks_sel))].set_index("Bank").drop(columns="Variable")
    st.dataframe(k.style.format("{:.3f}"), width="stretch")
    st.caption("Lambda is the weight on yesterday's return. A mean lag exists only when 0 < lambda < 1; "
               "a lambda near zero (or negative) means the effect is felt on the same day. "
               "A beta above 1 on Nifty Bank would mean the bank amplifies index moves.")
    pcols = [c for c in dlm.columns if c.endswith("LR p")]
    st.subheader("Significance of long-run effects (p-values)")
    st.dataframe(dlm_v[pcols].style.format("{:.4f}").map(lambda v: "background-color: #c8e6c9" if v < 0.05 else ""), width="stretch")

# ==============================================================================================
# 6. Algo trading
# ==============================================================================================
elif page == "Algo trading":
    st.title("Algorithmic trading back-test")
    st.markdown(
        "Long-only, one position per bank, cash earns 0. Signals are applied the **next day** (no look-ahead) and each position change "
        "costs the transaction cost. **Strategies:** MA crossover, RSI(14) 30/70, MACD(12,26,9), MA + RSI, MA + Volume "
        "(trend up and 5-day average volume above 20-day average). **Buy & hold** is the benchmark."
    )
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    cost = st.sidebar.number_input("Transaction cost per trade", 0.0, 0.01, 0.001, 0.0005, format="%.4f")
    short_ma = st.sidebar.slider("Short MA", 5, 30, 10)
    long_ma = st.sidebar.slider("Long MA", 15, 100, 26)
    train_end = st.sidebar.select_slider("Train / test split", options=list(px_all.index.date[250:-120]), value=pd.Timestamp("2023-12-29").date())
    res, net = backtest(short_ma, long_ma, cost, str(train_end), rf, FULL)
    net.index = pd.to_datetime(net.index)

    st.subheader("Step 1 - choose the strategy on TRAIN data only, then judge it on TEST data")
    rows = []
    for b in BANKS:
        tr = res[(res.Bank == b) & (res.Period == "Train") & (res.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        pick = tr.iloc[0]["Strategy"]
        te = res[(res.Bank == b) & (res.Period == "Test")].set_index("Strategy")
        rows.append({"Bank": b, "Best on train": pick, "Train Sharpe": tr.iloc[0]["Sharpe"],
                     "Test Sharpe (strategy)": te.loc[pick, "Sharpe"], "Test Sharpe (buy & hold)": te.loc["Buy & hold", "Sharpe"],
                     "Test CAGR (strategy)": te.loc[pick, "CAGR"], "Test CAGR (buy & hold)": te.loc["Buy & hold", "CAGR"],
                     "Test trades": te.loc[pick, "Trades"],
                     "Beats buy & hold?": "Yes" if te.loc[pick, "Sharpe"] > te.loc["Buy & hold", "Sharpe"] else "No"})
    sel_tbl = pd.DataFrame(rows).set_index("Bank")
    st.dataframe(sel_tbl.style.format({"Train Sharpe": "{:.2f}", "Test Sharpe (strategy)": "{:.2f}", "Test Sharpe (buy & hold)": "{:.2f}",
                                       "Test CAGR (strategy)": "{:.1%}", "Test CAGR (buy & hold)": "{:.1%}", "Test trades": "{:.0f}"}),
                 width="stretch")
    st.caption("A strategy that wins only in the training years is over-fitted. Few test trades is weak evidence either way.")

    st.subheader("Step 2 - one bank in detail")
    bank = st.selectbox("Bank", BANKS)
    detail = res[res.Bank == bank].pivot(index="Strategy", columns="Period", values=["Sharpe", "CAGR", "MaxDD", "Trades", "Win rate"])
    detail.columns = [f"{b} {a}" for a, b in detail.columns]
    cols = ["Train Sharpe", "Test Sharpe", "Test CAGR", "Test MaxDD", "Test Trades", "Test Win rate"]
    st.dataframe(detail[cols].style.format({"Train Sharpe": "{:.2f}", "Test Sharpe": "{:.2f}", "Test CAGR": "{:.1%}", "Test MaxDD": "{:.1%}",
                                            "Test Trades": "{:.0f}", "Test Win rate": "{:.0%}"}), width="stretch")
    strategies = [s for s in detail.index]
    pick = st.multiselect("Strategies to plot", strategies, default=[sel_tbl.loc[bank, "Best on train"], "Buy & hold"])
    test_net = net.loc[net.index > pd.Timestamp(train_end)]
    curves = pd.DataFrame({s: (1 + test_net[f"{bank}|{s}"]).cumprod() for s in pick})
    st.plotly_chart(px.line(curves, title=f"{bank}: test-period equity curves (start = 1)").update_layout(legend_title=""), width="stretch")
    p, v = px_all[bank], vol_all[bank]
    sma_s, sma_l = p.rolling(short_ma).mean(), p.rolling(long_ma).mean()
    fig = go.Figure()
    fig.add_scatter(x=p.index, y=p, name="Close")
    fig.add_scatter(x=sma_s.index, y=sma_s, name=f"MA{short_ma}")
    fig.add_scatter(x=sma_l.index, y=sma_l, name=f"MA{long_ma}")
    fig.add_vline(x=pd.Timestamp(train_end), line_dash="dash", annotation_text="train | test")
    fig.update_layout(title=f"{bank}: price and moving averages")
    st.plotly_chart(fig, width="stretch")
    if (DATA / "algo_backtest_results.csv").exists():
        with st.expander("Colab notebook back-test (the numbers saved by the Part B notebook)"):
            ab = load_csv("algo_backtest_results.csv", index_col=0)
            per = st.radio("Period", ["Out-of-sample", "Full"], horizontal=True, key="nb_period")
            piv = ab[ab.Period == per].pivot(index="Bank", columns="Strategy", values="Sharpe")
            piv = piv[[c for c in ["MA crossover", "RSI", "MACD", "MA + RSI", "Buy & hold"] if c in piv.columns]]
            st.markdown(f"**Sharpe ratio, {per.lower()} period**")
            st.dataframe(piv.style.format("{:.2f}").highlight_max(axis=1, color="#c8e6c9"), width="stretch")
            long_ = piv.reset_index().melt(id_vars="Bank", var_name="Strategy", value_name="Sharpe")
            st.plotly_chart(px.bar(long_, x="Bank", y="Sharpe", color="Strategy", barmode="group",
                                   title=f"Notebook back-test: Sharpe by strategy ({per.lower()})").update_layout(legend_title=""),
                            width="stretch")
            rule = piv.drop(columns="Buy & hold")
            beat = pd.DataFrame({"Best rule": rule.idxmax(axis=1), "Rule Sharpe": rule.max(axis=1),
                                 "Buy & hold Sharpe": piv["Buy & hold"]})
            beat["Beats buy & hold?"] = np.where(beat["Rule Sharpe"] > beat["Buy & hold Sharpe"], "Yes", "No")
            st.dataframe(beat.style.format({"Rule Sharpe": "{:.2f}", "Buy & hold Sharpe": "{:.2f}"}), width="stretch")
            st.caption(f"Here the best rule is picked by looking at the {per.lower()} results themselves, which flatters the rules. "
                       "The live table above picks on train data only. Both agree that buy & hold wins for most banks.")
            st.dataframe(ab[ab.Period == per].drop(columns="Period").set_index(["Bank", "Strategy"])
                         .style.format({"CAGR": "{:.1%}", "Vol": "{:.1%}", "Sharpe": "{:.2f}", "Max DD": "{:.1%}",
                                        "Trades": "{:.0f}", "Win rate": "{:.0%}"}), width="stretch")
    st.caption("Limits: long-only, fixed parameters, no slippage or market-impact model, one market regime. "
               "Try setting the transaction cost to 0 in the sidebar to see how much costs matter.")

# ==============================================================================================
# 7. Scorecard
# ==============================================================================================
elif page == "Scorecard & recommendation":
    st.title("Scorecard: which bank to recommend?")
    sc = load_csv("scorecard.csv", index_col=0).copy()   # Nifty Bank beta and fundamentals come from the notebooks (fixed)
    rf = st.sidebar.number_input("Risk-free rate", 0.0, 0.15, 0.065, 0.005, format="%.3f")
    # Price-based criteria are recomputed live for the price history selected in the sidebar
    r_sm = px_all.pct_change().dropna()
    live = pd.DataFrame(index=BANKS)
    live["Sharpe (buy&hold)"] = [(r_sm[b].mean() * TD - rf) / (r_sm[b].std() * np.sqrt(TD)) for b in BANKS]
    live["Max drawdown"] = [max_drawdown(r_sm[b]) for b in BANKS]
    bt, _ = backtest(10, 26, 0.001, "2023-12-29", rf, FULL)
    oos = []
    for b in BANKS:   # strategy is picked on TRAIN data (up to 2023), its TEST Sharpe is used
        tr = bt[(bt.Bank == b) & (bt.Period == "Train") & (bt.Strategy != "Buy & hold")].sort_values("Sharpe", ascending=False)
        te = bt[(bt.Bank == b) & (bt.Period == "Test")].set_index("Strategy")
        oos.append(te.loc[tr.iloc[0]["Strategy"], "Sharpe"])
    live["Best-strategy OOS Sharpe"] = oos
    live["Max-Sharpe weight"] = optimise(r_sm.mean().values * TD, r_sm.cov().values * TD, rf, 1.0)[2]
    for c in live.columns:
        sc[c] = live[c]
    dlm_s, _, _, beta_exact = load_dlm()
    if beta_exact and "NiftyBank long-run" in dlm_s.columns:
        sc["Nifty Bank beta (long-run)"] = dlm_s["NiftyBank long-run"]
    beta_txt = ("Nifty Bank beta comes from the lag model for this period" if beta_exact
                else "Nifty Bank beta is the fixed Jan 2021 onward lag-model result")
    st.info(f"Price history in use: **{px_all.index[0].date()} to {px_all.index[-1].date()}**. Sharpe, max drawdown, strategy out-of-sample Sharpe "
            f"(strategy chosen on data up to 2023, judged after) and max-Sharpe weight are recomputed for this period. {beta_txt}; "
            "fundamentals are annual notebook results.")
    crit = [c for c in sc.columns if not c.startswith("Overall")]
    lower_better = ["Nifty Bank beta (long-run)"]
    st.caption("Each criterion is ranked 1 (best) to 6 and the ranks are averaged using the weights below. Set a weight to 0 to drop a "
               "criterion. 'Max-Sharpe weight' is derived from the same Sharpe ratios, so it double-counts risk-adjusted return.")
    wts = {}
    cols = st.columns(len(crit))
    for c, col in zip(crit, cols):
        wts[c] = col.number_input(c, 0.0, 5.0, 1.0, 0.5, key=c)
    if sum(wts.values()) == 0:
        st.warning("Give at least one criterion a weight above 0.")
        st.stop()
    ranks = pd.DataFrame({c: sc[c].rank(ascending=(c in lower_better)) for c in crit})
    score = sum(ranks[c] * w for c, w in wts.items()) / sum(wts.values())
    out = sc[crit].copy()
    out["Overall rank score (lower = better)"] = score
    out = out.sort_values("Overall rank score (lower = better)")
    st.dataframe(out.style.format("{:.3f}").highlight_min(subset=["Overall rank score (lower = better)"], color="#c8e6c9"),
                 width="stretch")
    st.success(f"Top of this scorecard: **{out.index[0]}** (score {out.iloc[0, -1]:.2f}); runner-up: {out.index[1]} ({out.iloc[1, -1]:.2f}).")
    st.plotly_chart(px.bar(out["Overall rank score (lower = better)"], title="Overall rank score (lower = better)").update_layout(showlegend=False),
                    width="stretch")
    with st.expander("Notebook scorecard (Colab) for comparison"):
        nbsc = load_csv("scorecard.csv", index_col=0).sort_values("Overall rank score (lower = better)")
        st.dataframe(nbsc.style.format("{:.3f}"), width="stretch")
        st.caption("The notebook picks each bank's best strategy by its test-period Sharpe and includes the circular 'Max-Sharpe weight' criterion, "
                   "so it is slightly flattering to the rules. The scorecard above fixes both, which is why Federal Bank's lead is a little larger there.")
    st.caption("Treat a gap of less than about 0.3 between banks as a near tie and check how the order changes when you change the weights.")

# ==============================================================================================
# 8. Fundamentals & ML
# ==============================================================================================
elif page == "Fundamentals & ML":
    st.title("Fundamentals and machine-learning outcome model")
    ann = load_csv("bank_annual_with_outcomes.csv")
    ml = load_csv("ml_results_ln_vs_avg.csv")
    tab1, tab2 = st.tabs(["Annual fundamentals", "ML: LN vs Average method"])
    with tab1:
        metric = st.selectbox("Metric", ["Comp_Z", "ROA", "ROE", "NIM", "GNPA", "NNPA", "CRAR", "Cost-to-Income", "P/B"])
        st.plotly_chart(px.line(ann, x="FY_End", y=metric, color="Bank", markers=True, title=f"{metric} by bank and year"),
                        width="stretch")
        hm = ann.pivot(index="Bank", columns="Fiscal Year", values="Target")
        st.plotly_chart(px.imshow(hm, text_auto=".0f", color_continuous_scale="RdYlGn", zmin=0, zmax=1,
                                  title="Outcome flag: 1 = above average, 0 = below").update_coloraxes(showscale=False), width="stretch")
        latest = ann[ann["Fiscal Year"] == ann["Fiscal Year"].max()].set_index("Bank")
        st.subheader(f"Latest year ({ann['Fiscal Year'].max()})")
        st.dataframe(latest[["Total Assets", "Net Profit", "ROA", "ROE", "NIM", "GNPA", "CRAR", "P/B", "Comp_Z", "Target"]].round(3),
                     width="stretch")
    with tab2:
        tgt = st.radio("Target", sorted(ml["Target"].unique()), horizontal=True)
        m = ml[ml["Target"] == tgt]
        st.dataframe(m.set_index(["Method", "Model"]).style.format("{:.3f}", subset=["CV Accuracy", "CV AUC", "Unseen-bank Accuracy", "Baseline"]),
                     width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.bar(m, x="Model", y="CV AUC", color="Method", barmode="group", title="Cross-validated AUC").update_yaxes(range=[0, 1]),
                       width="stretch")
        b.plotly_chart(px.bar(m, x="Model", y="Unseen-bank Accuracy", color="Method", barmode="group", title="Accuracy on a bank the model never saw")
                       .add_hline(y=float(m["Baseline"].iloc[0]), line_dash="dash").update_yaxes(range=[0, 1]), width="stretch")
        st.caption("Dashed line = accuracy from always guessing the majority class. LN and Average methods give almost the same results, "
                   "so the choice of return method does not change the conclusion.")

# ==============================================================================================
# 9. Portfolio analytics: 10 large-cap stocks (monthly data) - Himesh's portfolio analysis
# ==============================================================================================
elif page == "Portfolio analytics (10 stocks)":
    st.title("Portfolio analytics: 10 large-cap stocks")
    st.caption("Monthly closing prices, Aug 2021 to Jul 2026 (59 monthly returns). Simple monthly returns; annual return = monthly mean x 12, "
               "annual SD = monthly SD x sqrt(12). Risk-free rate is set in the sidebar. Risk, return and optimisation tabs are computed live "
               "from the prices (same method as the Colab notebook); the model and strategy tabs show results from the Excel workbook.")
    rf_a = st.sidebar.number_input("Risk-free rate (annual)", 0.0, 0.15, 0.058, 0.002, format="%.3f")
    rf_m = rf_a / 12
    IA = "iapm/"
    pm = load_csv(IA + "prices_monthly.csv", index_col=0, parse_dates=True)
    R = pm.pct_change().dropna()
    STK = list(R.columns)
    mu_m, cov_m = R.mean().values, R.cov().values
    t1, t2, t3, t4, t5 = st.tabs(["Risk & return", "Optimisation", "CAPM & factor models", "Strategies & rebalancing", "Report & code"])

    with t1:
        summ = pd.DataFrame({"Monthly mean": R.mean(), "Monthly SD": R.std(), "Annual return": R.mean() * 12,
                             "Annual SD": R.std() * np.sqrt(12)})
        summ["Sharpe (annual)"] = (summ["Annual return"] - rf_a) / summ["Annual SD"]
        st.subheader("Individual stocks")
        st.dataframe(summ.style.format("{:.4f}", subset=["Monthly mean", "Monthly SD"]).format("{:.2%}", subset=["Annual return", "Annual SD"])
                     .format("{:.2f}", subset=["Sharpe (annual)"]), width="stretch")
        best, worst = summ["Sharpe (annual)"].idxmax(), summ["Sharpe (annual)"].idxmin()
        st.caption(f"{int((summ['Annual return'] > 0).sum())} of {len(STK)} stocks have a positive annual return. Best risk-adjusted: "
                   f"**{best}** (Sharpe {summ.loc[best, 'Sharpe (annual)']:.2f}); weakest: **{worst}** ({summ.loc[worst, 'Sharpe (annual)']:.2f}).")
        a, b = st.columns(2)
        cum = (1 + R).cumprod() - 1
        a.plotly_chart(px.line(cum, title="Cumulative returns").update_layout(legend_title="", yaxis_tickformat=".0%"), width="stretch")
        wi = (1 + R).cumprod()
        dd = wi / wi.cummax() - 1
        b.plotly_chart(px.line(dd, title="Drawdown").update_layout(legend_title="", yaxis_tickformat=".0%"), width="stretch")
        st.subheader("Downside risk (95%, monthly)")
        alpha = 0.05
        down = pd.DataFrame(index=STK)
        down["Semi-deviation"] = R[R < 0].std()
        down["Historical VaR 95%"] = R.quantile(alpha)
        down["CVaR 95%"] = [R[c][R[c] <= R[c].quantile(alpha)].mean() for c in STK]
        down["Max drawdown"] = dd.min()
        st.dataframe(down.style.format("{:.2%}"), width="stretch")
        st.caption("CVaR is always worse than VaR; a big gap between them signals fat-tailed, crash-prone behaviour.")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.imshow(R.corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation of monthly returns"),
                        width="stretch")
        c2.plotly_chart(px.box(R.melt(var_name="Stock", value_name="Monthly return"), x="Stock", y="Monthly return", title="Return distribution")
                        .update_layout(yaxis_tickformat=".0%"), width="stretch")
        corr = R.corr().where(np.triu(np.ones((len(STK), len(STK)), dtype=bool), 1))
        pairs = corr.stack()
        st.caption(f"Average pairwise correlation {pairs.mean():.2f}. Most correlated pair: {pairs.idxmax()[0]} & {pairs.idxmax()[1]} ({pairs.max():.2f}); "
                   f"least correlated: {pairs.idxmin()[0]} & {pairs.idxmin()[1]} ({pairs.min():.2f}).")
        dist = pd.DataFrame({"Mean": R.mean(), "SD": R.std(), "Variance": R.var(), "Skewness": R.skew(), "Excess kurtosis": R.kurt()})
        st.subheader("Distribution statistics (monthly)")
        st.dataframe(dist.style.format("{:.4f}"), width="stretch")

    with t2:
        n = len(STK)
        w0 = np.repeat(1 / n, n)
        bnds, cons = [(0, 1)] * n, [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        def _stats(w):
            r_, s_ = float(w @ mu_m), float(np.sqrt(w @ cov_m @ w))
            return r_, s_, (r_ - rf_m) / s_
        w_max = np.clip(minimize(lambda w: -_stats(w)[2], w0, bounds=bnds, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}).x, 0, 1)
        w_min = np.clip(minimize(lambda w: w @ cov_m @ w, w0, bounds=bnds, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500}).x, 0, 1)
        w_max, w_min = w_max / w_max.sum(), w_min / w_min.sum()
        # random long-only portfolios (seed 42, as in the notebook)
        rw = np.random.RandomState(42).random_sample((10000, n))      # same draws as np.random.seed(42) + np.random.random() in the notebook
        rw /= rw.sum(axis=1, keepdims=True)
        rr, rs = rw @ mu_m, np.sqrt(np.einsum("ij,jk,ik->i", rw, cov_m, rw))
        rsh = (rr - rf_m) / rs
        bi = int(np.argmax(rsh))
        # efficient frontier
        tmin = float(w_min @ mu_m)
        targets = np.linspace(tmin, mu_m.max(), 40)
        fr, fw = [], []
        for t in targets:
            c2 = cons + [{"type": "eq", "fun": lambda w, t=t: w @ mu_m - t}]
            res = minimize(lambda w: w @ cov_m @ w, w_min, bounds=bnds, constraints=c2, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
            if res.success:
                fr.append((np.sqrt(res.x @ cov_m @ res.x), t)); fw.append(np.clip(res.x, 0, 1))
        fr = np.array(fr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rs, y=rr, mode="markers", name="10,000 random portfolios", opacity=0.45,
                                 marker=dict(size=4, color=rsh, colorscale="Viridis", showscale=True, colorbar=dict(title="Sharpe"))))
        fig.add_trace(go.Scatter(x=fr[:, 0], y=fr[:, 1], mode="lines", name="Efficient frontier", line=dict(color="red", width=3)))
        fig.add_trace(go.Scatter(x=[rs[bi]], y=[rr[bi]], mode="markers", name="Best random", marker=dict(size=14, symbol="star", color="gold", line=dict(width=1, color="black"))))
        for nm, w, sym in [("Max Sharpe", w_max, "star"), ("Min variance", w_min, "diamond")]:
            r_, s_, _ = _stats(w)
            fig.add_trace(go.Scatter(x=[s_], y=[r_], mode="markers", name=nm, marker=dict(size=15, symbol=sym, line=dict(width=1, color="black"))))
        fig.add_trace(go.Scatter(x=R.std(), y=R.mean(), mode="markers+text", text=STK, textposition="top center", name="Single stocks", marker=dict(size=7, color="grey")))
        fig.update_layout(title="Risk vs return (monthly)", xaxis_title="Monthly SD", yaxis_title="Monthly return", xaxis_tickformat=".1%", yaxis_tickformat=".1%", height=560,
                          legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Best random portfolio reaches a monthly Sharpe of {rsh[bi]:.3f}; the exact optimiser reaches {_stats(w_max)[2]:.3f}. "
                   "Random search shows the opportunity set; the exact optimiser gives the true efficient portfolios.")
        opt = pd.DataFrame({"Max Sharpe": w_max, "Min variance": w_min}, index=STK)
        ost = pd.DataFrame({nm: {"Annual return": _stats(w)[0] * 12, "Annual SD": _stats(w)[1] * np.sqrt(12),
                                 "Sharpe (annual)": (_stats(w)[0] * 12 - rf_a) / (_stats(w)[1] * np.sqrt(12))} for nm, w in [("Max Sharpe", w_max), ("Min variance", w_min)]}).T
        a, b = st.columns(2)
        a.plotly_chart(px.bar(opt, barmode="group", title="Optimal portfolio weights").update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title=""), width="stretch")
        b.subheader("Statistics (annualised)")
        b.dataframe(ost.style.format("{:.2%}", subset=["Annual return", "Annual SD"]).format("{:.2f}", subset=["Sharpe (annual)"]), width="stretch")
        b.dataframe(opt.style.format("{:.1%}"), width="stretch")
        top = opt["Max Sharpe"].sort_values(ascending=False)
        st.caption("Max Sharpe concentrates in " + ", ".join(f"{k} ({v:.1%})" for k, v in top[top > 0.01].items()) +
                   "; stocks with about 0 weight add little return per unit of risk. Min variance spreads across low-volatility, low-correlation stocks.")
        fwdf = pd.DataFrame(np.array(fw), columns=STK, index=np.round(fr[:, 0] * 100, 2))
        fwdf.index.name = "Monthly risk (%)"
        st.plotly_chart(px.area(fwdf, title="Efficient frontier: weight transition (low risk to high return)").update_layout(legend_title="", yaxis_tickformat=".0%"), width="stretch")

    with t3:
        st.caption("Results from the Excel workbook (CAPM, Fama-French 3-factor and 5-factor regressions on monthly excess returns).")
        capm = load_csv(IA + "capm.csv")
        st.subheader("CAPM")
        st.dataframe(capm.set_index("Stock").style.format({c: "{:.3f}" for c in ["Beta"]}).format("{:.2%}", subset=["Actual return", "Risk-free", "Market return", "CAPM expected return", "Excess return", "Alpha"]), width="stretch")
        st.plotly_chart(px.bar(capm, x="Stock", y="Alpha", color="Verdict", title="CAPM alpha (annual): positive = underpriced",
                               color_discrete_map={"Underpriced": "#2e7d32", "Overpriced": "#b71c1c"}).update_layout(yaxis_tickformat=".0%"), width="stretch")
        a, b = st.columns(2)
        a.subheader("Fama-French 3-factor")
        a.dataframe(load_csv(IA + "ff3.csv").set_index("Stock").style.format("{:.3f}", subset=["RF", "Mkt-Rf beta", "SMB beta", "HML beta"])
                    .format("{:.2%}", subset=["Annual expected return", "Actual return", "Alpha"]).format("{:.4f}", subset=["Monthly expected"]), width="stretch")
        b.subheader("Fama-French 5-factor")
        b.dataframe(load_csv(IA + "ff5.csv").set_index("Stock").drop(columns=["Error"]).style.format("{:.3f}", subset=["Intercept", "Mkt-Rf beta", "SMB beta", "HML beta", "RMW beta", "CMA beta"])
                    .format("{:.2%}", subset=["Annual expected return", "Actual return", "Alpha"]).format("{:.4f}", subset=["Monthly expected"]), width="stretch")
        emh = load_csv(IA + "s3_emh.csv")
        st.plotly_chart(px.bar(emh.melt(id_vars="Stock", value_vars=["CAPM alpha", "FF3 alpha", "FF5 alpha"], var_name="Model", value_name="Alpha"),
                               x="Stock", y="Alpha", color="Model", barmode="group", title="Annual alpha by model").update_layout(yaxis_tickformat=".0%"), width="stretch")
        st.subheader("Efficient-market check (|alpha| above 5% = anomaly)")
        st.dataframe(emh.set_index("Stock").style.format("{:.2%}", subset=["CAPM alpha", "FF3 alpha", "FF5 alpha", "Avg |alpha|"]), width="stretch")

    with t4:
        st.caption("Results from the Excel workbook: model-based keep/drop decision, rebalanced portfolios and strategy screens.")
        reb = load_csv(IA + "rebalance_decision.csv").set_index("Stock")
        st.subheader("Rebalancing decision")
        st.dataframe(reb.style.format("{:.2%}", subset=[c for c in reb.columns if c not in ("Undervalued votes", "Overvalued votes", "Decision")])
                     .map(lambda v: "background-color: #c8e6c9" if v == "Keep" else ("background-color: #ffcdd2" if v == "Drop" else "")), width="stretch")
        rp = load_csv(IA + "rebalance_portfolios.csv").set_index("Portfolio")
        st.dataframe(rp.style.format({"Return": "{:.2%}", "Rf": "{:.2%}", "SD": "{:.2%}", "Sharpe": "{:.2f}"}), width="stretch")
        st.subheader("Strategy screens")
        pa = load_csv(IA + "s3_passive_active.csv").set_index("Strategy")
        st.dataframe(pa.style.format({"Return": "{:.2%}", "Risk (SD)": "{:.2%}", "Sharpe": "{:.2f}"}), width="stretch")
        sty, fac = load_csv(IA + "s3_style.csv"), load_csv(IA + "s3_factor.csv")
        lv, mo, esg = load_csv(IA + "s3_lowvol.csv"), load_csv(IA + "s3_momentum.csv"), load_csv(IA + "s3_esg.csv")
        s_tabs = st.tabs(["Value / growth", "Factor", "Low volatility", "Momentum", "ESG", "Composite"])
        with s_tabs[0]:
            st.dataframe(sty.set_index("Stock").style.format({"HML beta (FF5)": "{:.3f}", "Actual return": "{:.2%}"}), width="stretch")
        with s_tabs[1]:
            st.dataframe(fac.set_index("Stock").style.format("{:.3f}", subset=["Size beta (SMB)", "Value beta (HML)", "Quality beta (RMW)", "Composite factor score"]), width="stretch")
        with s_tabs[2]:
            st.dataframe(lv.set_index("Stock").style.format({"Annual SD": "{:.2%}", "Annual return": "{:.2%}"}), width="stretch")
            sm_ = load_csv(IA + "s3_summary.csv").set_index("Item")
            st.caption("Low-vol group average return: " + str(sm_.loc["Avg. Return — Low-Vol group", "Value"])[:6] + "; high-vol group: " + str(sm_.loc["Avg. Return — High-Vol group", "Value"])[:7])
        with s_tabs[3]:
            st.dataframe(mo.set_index("Stock").style.format({"Trailing 6M return": "{:.2%}"}), width="stretch")
        with s_tabs[4]:
            st.dataframe(esg.set_index("Stock"), width="stretch")
            st.caption("ESG scores are an assumption made in the workbook, not data from a rating agency.")
        with s_tabs[5]:
            comp = load_csv(IA + "s3_composite.csv").set_index("Stock")
            st.dataframe(comp.style.format("{:.3f}", subset=["Factor score", "Low-vol score", "Momentum score", "Composite score"]).format("{:.1%}", subset=["Strategy weight"]), width="stretch")
            st.plotly_chart(px.bar(comp["Strategy weight"], title="Strategy-aligned portfolio weights").update_layout(yaxis_tickformat=".0%", showlegend=False), width="stretch")
            cmp_ = load_csv(IA + "s3_compare.csv").set_index("Metric")
            st.dataframe(cmp_.style.format("{:.3f}"), width="stretch")

    with t5:
        st.subheader("Report and code")
        st.write("The Word report has every chart with its interpretation (sections 1 to 15). The notebook is in the `notebooks` folder of the repository.")
        _doc = DATA / "iapm" / "Himesh_FA_Portfolio_Analysis.docx"
        if _doc.exists():
            st.download_button("Download the Word report", _doc.read_bytes(), file_name="Himesh_FA_Portfolio_Analysis.docx",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        st.download_button("Download monthly prices (CSV)", pm.to_csv().encode(), file_name="prices_monthly.csv", mime="text/csv")
        st.markdown("**Method:** simple monthly returns; historical mean and covariance; long-only, fully-invested portfolios; "
                    "max-Sharpe and minimum-variance solved with a constrained optimiser; 10,000 random portfolios (seed 42) for the opportunity set.")
