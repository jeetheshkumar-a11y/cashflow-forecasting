"""Cash-flow forecast demo.

    streamlit run app/streamlit_app.py

Pick a simulated freelancer or upload your own bank statement (CSV with
``date,amount`` -- positive = money in, negative = money out).  The app
forecasts income, expenses and net cash flow for the next 30 days (each with
its own uncertainty range), draws the balance with conformal bands, raises
financial alerts, and stress-tests the month with what-if scenarios:
"What's the chance I run short this month -- and what if things go wrong?"

Needs the trained models in artifacts/ (created by scripts/run_experiment.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from cashflow.alerts import generate_alerts
from cashflow.forecast_api import SCENARIOS, available_models, forecast, stress_test
from cashflow.irregularity import income_profile
from cashflow.simulate import SimConfig, simulate, transactions_to_daily

st.set_page_config(page_title="Freelancer cash-flow forecast", layout="wide")
st.title("Freelancer cash-flow forecast & risk check (next 30 days)")
st.caption("LSTM, GRU and N-BEATS vs XGBoost, ARIMA, ETS and simple baselines, with conformal "
           "uncertainty, cash-shortage risk and alerts. Amounts are in ₹.")

models = available_models()
if not models:
    st.error("No trained models found in artifacts/. Run `python scripts/run_experiment.py --quick` first.")
    st.stop()


@st.cache_data
def demo_users(n=40):
    df, tx = simulate(SimConfig(n_users=n, seed=2024), return_transactions=True)
    return df, tx


def inr(x):
    return f"-₹{abs(x):,.0f}" if x < 0 else f"₹{x:,.0f}"


def inr_k(x, _=None):
    d = 1 if 0 < abs(x) < 10000 else 0   # ₹0.5k rather than a second "₹0k"
    return f"-₹{abs(x)/1000:,.{d}f}k" if x < 0 else f"₹{x/1000:,.{d}f}k"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Simulated freelancer", "Upload my statement (CSV)"])
    model = st.selectbox("Model", models, index=0)
    level = st.select_slider("Interval level", options=[0.5, 0.8, 0.9], value=0.8)

if source == "Simulated freelancer":
    df, _ = demo_users()
    personas = sorted(df.persona.unique())
    with st.sidebar:
        persona = st.selectbox("Persona", personas, index=personas.index("project") if "project" in personas else 0)
        ids = sorted(df.loc[df.persona == persona, "user_id"].unique())
        uid = st.selectbox("User", ids)
        g = df[df.user_id == uid].reset_index(drop=True)
        cut = st.slider("Forecast as of day", 120, len(g) - 30, len(g) - 30,
                        help="Move back in time to compare the forecast with what really happened.")
    hist, actual = g.iloc[:cut], g.iloc[cut:cut + 30]
else:
    with st.sidebar:
        f = st.file_uploader("CSV with columns date, amount", type="csv")
        b0 = st.number_input("Balance before the first transaction", value=0.0, step=1000.0)
        st.download_button("Download a sample statement", (ROOT / "data" / "sample_statement.csv").read_bytes()
                           if (ROOT / "data" / "sample_statement.csv").exists() else b"date,amount\n",
                           file_name="sample_statement.csv")
    if f is None:
        st.info("Upload a CSV (at least ~4 months of transactions) or switch to a simulated freelancer.")
        st.stop()
    tx = pd.read_csv(f)
    tx.columns = [c.strip().lower() for c in tx.columns]
    if not {"date", "amount"} <= set(tx.columns):
        st.error("The CSV needs columns `date` and `amount`.")
        st.stop()
    hist, actual = transactions_to_daily(tx, start_balance=b0), None

try:
    res = forecast(hist, model=model, levels=(level, 0.5))
except ValueError as e:
    st.error(str(e))
    st.stop()

# ------------------------------------------------------------------ headline
lo, hi = res["net_interval"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Expected income (30d)", inr(res["income"].sum()))
c2.metric("Expected expenses (30d)", inr(res["expense"].sum()))
c3.metric("Net cash flow (30d)", inr(res["net_total"]), help=f"{int(level*100)}% interval: {inr(lo)} to {inr(hi)}")
c4.metric("Chance balance goes below ₹0", f"{100 * res['p_short']:.0f}%")

tab_risk, tab_flows, tab_stress, tab_models = st.tabs(
    ["Risk & alerts", "Income · Expenses · Net", "What-if stress test", "Compare models"])

# ------------------------------------------------------------------ risk & alerts
with tab_risk:
    alerts = generate_alerts(res, hist)
    if not alerts:
        st.success("No alerts: the next 30 days look covered.")
    for a in alerts:
        box = {"critical": st.error, "warning": st.warning, "info": st.info}[a["level"]]
        box(f"**{a['title']}**  \n{a['message']}")

    fig, ax = plt.subplots(figsize=(11, 4.2))
    h = hist.tail(120)
    ax.plot(h["date"], h["balance"], color="#333", lw=1.4, label="balance (history)")
    a_out, a_in = round(1 - level, 3), 0.5
    for a, alpha_fill in ((a_out, 0.18), (a_in, 0.35)):
        b_lo, b_hi = res["bands"][a]
        ax.fill_between(res["dates"], b_lo, b_hi, color="#2a6fdb", alpha=alpha_fill, lw=0,
                        label=f"{int(round((1 - a) * 100))}% band")
    ax.plot(res["dates"], res["balance_point"], color="#2a6fdb", lw=2, label=f"forecast ({model})")
    if actual is not None and len(actual) == 30:
        ax.plot(actual["date"], actual["balance"], color="#d9480f", lw=1.6, ls="--", label="what really happened")
    ax.axhline(0, color="#c92a2a", lw=1, alpha=0.7)
    ax.yaxis.set_major_formatter(inr_k)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, ncols=3)
    ax.set_title("Account balance: last 120 days and next 30 days")
    st.pyplot(fig)
    st.caption(f"Lowest balance expected in the next 30 days: {inr(res['min_balance'])} "
               f"(80% range {inr(res['min_balance_q'][0])} to {inr(res['min_balance_q'][2])}). "
               "Bands come from split conformal prediction, scaled by this person's own volatility.")

# ------------------------------------------------------------------ income / expenses / net separately
with tab_flows:
    def total_line(label, value, interval, real=None):
        txt = f"**{label}: {inr(value)}**  \n{int(level*100)}% range: {inr(interval[0])} to {inr(interval[1])}"
        if real is not None:
            inside = interval[0] <= real <= interval[1]
            txt += f"  \nWhat really happened: {inr(real)} ({'inside' if inside else 'outside'} the range)"
        st.markdown(txt)

    has_actual = actual is not None and len(actual) == 30
    k1, k2, k3 = st.columns(3)
    with k1:
        total_line("Income", res["income"].sum(), res["income_interval"],
                   float(actual.income.sum()) if has_actual else None)
    with k2:
        total_line("Expenses", res["expense"].sum(), res["expense_interval"],
                   float(actual.expense.sum()) if has_actual else None)
    with k3:
        total_line("Net cash flow", res["net_total"], res["net_interval"],
                   float((actual.income - actual.expense).sum()) if has_actual else None)

    fig2, (ax_i, ax_e) = plt.subplots(1, 2, figsize=(11, 3))
    ax_i.bar(res["dates"], res["income"], color="#2b8a3e")
    ax_i.set_title("Expected daily income")
    ax_e.bar(res["dates"], res["expense"], color="#c92a2a")
    ax_e.set_title("Expected daily expenses")
    for a_ in (ax_i, ax_e):
        a_.tick_params(axis="x", rotation=45, labelsize=7)
        a_.yaxis.set_major_formatter(inr_k)
        a_.grid(alpha=0.25)
    fig2.tight_layout()
    st.pyplot(fig2)

    prof = income_profile(hist["income"].to_numpy(), len(hist), 180)
    st.markdown("**This person's income pattern (last 180 days)**")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Pattern", prof["pattern"], help="Syntetos-Boylan class: how often and how evenly income arrives")
    p2.metric("Days between payments (avg)", f"{prof['adi']:.1f}")
    p3.metric("Days since last payment", f"{prof['days_since_income']:.0f}")
    p4.metric("Month-to-month income swing", f"{prof['income_cv_month']:.0%}",
              help="Coefficient of variation of 30-day income totals")
    st.caption("Daily freelance income is lumpy; the model predicts the *expected* amount per day, so single "
               "days look smoother than reality. The 30-day totals and their ranges are what matter.")

# ------------------------------------------------------------------ what-if
with tab_stress:
    st.markdown("How would the month look if something goes wrong? Each scenario changes the "
                "forecast flows; the uncertainty is kept from the base forecast.")
    stt = stress_test(res, model)
    st.dataframe(stt.style.format({"income": inr, "expense": inr, "net": inr,
                                   "lowest balance": inr, "P(short)": "{:.0%}"}),
                 hide_index=True, use_container_width=True)
    fig3, ax3 = plt.subplots(figsize=(9, 3.2))
    ax3.barh(stt.scenario[::-1], stt["P(short)"][::-1], color=["#9a9893"] * (len(stt) - 1) + ["#2a6fdb"])
    ax3.set_xlim(0, 1)
    ax3.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax3.set_title("Chance the balance goes below ₹0 under each scenario")
    ax3.grid(alpha=0.25, axis="x")
    st.pyplot(fig3)

# ------------------------------------------------------------------ compare models
with tab_models:
    if st.button("Run every model on this person"):
        rows = []
        for m in models:
            r = forecast(hist, model=m, levels=(level, 0.5))
            row = {"model": m, "income 30d": r["income"].sum(), "expense 30d": r["expense"].sum(),
                   "net 30d": r["net_total"], "net low": r["net_interval"][0],
                   "net high": r["net_interval"][1], "P(short)": r["p_short"]}
            if has_actual:
                row["actual net 30d"] = float((actual.income - actual.expense).sum())
            rows.append(row)
        t = pd.DataFrame(rows)
        fmt = {c: inr for c in t.columns if c not in ("model", "P(short)")}
        fmt["P(short)"] = "{:.0%}"
        st.dataframe(t.style.format(fmt), hide_index=True, use_container_width=True)
    else:
        st.caption("Runs all available models (ARIMA and ETS are refitted live, so this takes a few seconds).")
