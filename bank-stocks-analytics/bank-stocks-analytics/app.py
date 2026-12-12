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
    ["Overview", "As-Is market view", "Portfolio optimisation", "Economic events",
     "Lag model (short vs long run)", "Algo trading", "Scorecard & recommendation", "Fundamentals & ML"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Financial Analytics | SBM-NMIMS | Group 3")
st.sidebar.markdown("**Group members**  \nHarshita Jain  \nHimesh Singhi  \nPreyansh Parashar")

# These three pages show notebook results, so the price-history toggle does not change them.
_NOTE = {
    "Fundamentals & ML": "This page uses annual (financial-year) bank data, which does not depend on the daily price history. "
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
    sr, lr, pv = f"{var} short-run", f"{var} long-run", f"{var} LR p"
    jp = [c for c in dlm.columns if c.startswith(f"{var} lags") and c.endswith("joint p")]
    base_cols = [c for c in ["Best lag (BIC)", "Best lag (AIC)", "Adj R2"] if c in dlm.columns]
    show = dlm[base_cols + [sr, lr, pv] + jp].copy()
    show["Long-run significant (5%)"] = np.where(show[pv] < 0.05, "Yes", "No")
    if jp:
        show["Lagged effects (1+) significant"] = np.where(show[jp[0]] < 0.05, "Yes", "No")
    fmt = {"Adj R2": "{:.3f}", sr: "{:.3f}", lr: "{:.3f}", pv: "{:.4f}", **{c: "{:.4f}" for c in jp}}
    st.dataframe(show.style.format(fmt), width="stretch")
    fig = go.Figure()
    fig.add_bar(x=dlm.index, y=dlm[sr], name="Short-run")
    fig.add_bar(x=dlm.index, y=dlm[lr], name="Long-run")
    fig.update_layout(barmode="group", title=f"Sensitivity of each bank to {var}", yaxis_title="Coefficient")
    st.plotly_chart(fig, width="stretch")
    if lags is not None and var != "NiftyBank":
        bank_sel = st.selectbox("Bank for lag structure", list(dlm.index))
        ls = lags[(lags["Bank"] == bank_sel) & (lags["Variable"] == var)]
        fig2 = px.bar(ls, x="Lag", y="Coef", title=f"{bank_sel}: effect of {var} by lag (days)",
                      color=np.where(ls["p-value"] < 0.05, "Significant (5%)", "Not significant"),
                      color_discrete_map={"Significant (5%)": "#b71c1c", "Not significant": "#9aa5b1"})
        fig2.update_layout(legend_title="")
        st.plotly_chart(fig2, width="stretch")
    st.subheader(f"Koyck model ({var})")
    k = kk[kk["Variable"] == var].set_index("Bank").drop(columns="Variable")
    st.dataframe(k.style.format("{:.3f}"), width="stretch")
    st.caption("Lambda is the weight on yesterday's return. A mean lag exists only when 0 < lambda < 1; "
               "a lambda near zero (or negative) means the effect is felt on the same day. "
               "A beta above 1 on Nifty Bank would mean the bank amplifies index moves.")
    pcols = [c for c in dlm.columns if c.endswith("LR p")]
    st.subheader("Significance of long-run effects (p-values)")
    st.dataframe(dlm[pcols].style.format("{:.4f}").map(lambda v: "background-color: #c8e6c9" if v < 0.05 else ""), width="stretch")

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
