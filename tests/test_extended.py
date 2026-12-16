"""Tests for the extensions: ARIMA, XGBoost, irregular income, per-target
analysis, alerts and what-if scenarios."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cashflow import analysis  # noqa: E402
from cashflow.alerts import evaluate_alerts, generate_alerts, shortfall_day  # noqa: E402
from cashflow.features import Series  # noqa: E402
from cashflow.forecast_api import apply_scenario  # noqa: E402
from cashflow.irregularity import classify, drought_events, income_profile, window_profiles  # noqa: E402
from cashflow.models.baselines import ARIMAModel, SeasonalNaive  # noqa: E402
from cashflow.models.xgb import FEATURE_NAMES, XGBForecaster, tabular_features  # noqa: E402
from cashflow.pipeline import Split  # noqa: E402
from cashflow.simulate import SimConfig, simulate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    S = Series.from_frame(simulate(SimConfig(n_users=8, n_days=1095, seed=3)))
    sp = Split(cal=(730, 900, 30), test=(930, None, 30), val=(640, 700, 30), train_step=15)
    return S, {k: sp.windows(S, k) for k in ("train", "val", "cal", "test")}


# ---------------------------------------------------------------- irregular income
def test_classification_quadrants():
    assert classify(1.0, 0.1) == "smooth"
    assert classify(1.0, 0.9) == "erratic"
    assert classify(5.0, 0.1) == "intermittent"
    assert classify(5.0, 0.9) == "lumpy"


def test_income_profile_uses_history_only():
    inc = np.zeros(200)
    inc[[10, 40, 70]] = 1000.0
    inc[150] = 99999.0  # after the origin: must be ignored
    p = income_profile(inc, t=100, lookback=100)
    assert p["adi"] == 30.0
    assert p["cv2"] == 0.0
    assert p["days_since_income"] == 29.0
    assert p["pattern"] == "intermittent"


def test_window_profiles_and_droughts(data):
    S, W = data
    prof = window_profiles(W["test"], S)
    assert len(prof) == len(W["test"])
    assert set(prof.volatility_group) <= {"steady", "variable", "highly volatile"}
    d = drought_events(W["test"], S)
    assert d.dtype == bool and len(d) == len(W["test"])


# ---------------------------------------------------------------- models
def test_xgboost_shapes_and_nonnegative(data):
    S, W = data
    X = tabular_features(W["test"], S)
    assert X.shape == (len(W["test"]), len(FEATURE_NAMES))
    m = XGBForecaster(n_estimators=30).fit(W["train"], S, W["val"])
    pi, pe = m.predict(W["test"], S)
    assert pi.shape == W["test"].y_inc.shape and (pi >= 0).all() and (pe >= 0).all()
    tot = m.predict_totals(W["test"], S)
    # the daily path must add up to the predicted 30-day totals
    np.testing.assert_allclose(pi.sum(1), tot["income"], rtol=1e-4, atol=1e-3)
    assert set(m.feature_importance()) == {"income", "expense", "net"}


def test_arima_forecasts(data):
    S, W = data
    sub = W["test"].subset(np.arange(len(W["test"])) < 3)
    pi, pe = ARIMAModel(n_jobs=1).predict(sub, S)
    assert pi.shape == (3, 30) and np.isfinite(pi).all() and (pi >= 0).all() and (pe >= 0).all()


# ---------------------------------------------------------------- per-target analysis
def test_target_table_and_intervals(data):
    S, W = data
    P = {"Seasonal avg (last 3 months)": SeasonalNaive(3).predict(W["test"], S)}
    Pc = {"Seasonal avg (last 3 months)": SeasonalNaive(3).predict(W["cal"], S)}
    tt = analysis.target_table(P, W["test"], "Seasonal avg (last 3 months)")
    assert set(tt.target) == {"income", "expense", "net"}
    assert np.allclose(tt["skill vs Seasonal avg (last 3 months)"], 0.0)
    ti = analysis.target_intervals(Pc, W["cal"], P, W["test"], 0.1)
    assert ti.coverage.between(0, 1).all() and (ti["mean width"] > 0).all()


# ---------------------------------------------------------------- alerts
def _fake_result(b0=5000.0, income=0.0, expense=1000.0, p_short=0.7):
    dates = pd.date_range("2025-01-01", periods=30)
    inc, exp = np.full(30, income), np.full(30, expense)
    exp[0] = 15000.0
    path = b0 + np.cumsum(inc - exp)
    return {"dates": dates, "income": inc, "expense": exp, "net_total": float((inc - exp).sum()),
            "net_interval": (-50000.0, -1000.0), "level": 0.8, "income_interval": (0.0, 100.0),
            "balance_point": path, "b0": b0, "p_short": p_short, "min_balance": float(path.min())}


def test_generate_alerts_flags_a_bad_month():
    hist = pd.DataFrame({"date": pd.date_range("2024-06-01", periods=200), "income": 0.0,
                         "expense": 500.0, "balance": 5000.0})
    hist.loc[[0, 30, 60], "income"] = 20000.0
    codes = {a["code"]: a["level"] for a in generate_alerts(_fake_result(), hist)}
    assert codes["SHORTFALL"] == "critical"
    assert codes["DEFICIT"] == "critical"
    assert "LOW_RUNWAY" in codes and "INCOME_DROUGHT" in codes and "BIG_BILL" in codes


def test_no_alerts_for_a_comfortable_month():
    hist = pd.DataFrame({"date": pd.date_range("2024-06-01", periods=200), "income": 3000.0,
                         "expense": 1000.0, "balance": 500000.0})
    res = _fake_result(b0=500000.0, income=3000.0, expense=1000.0, p_short=0.0)
    res["expense"] = np.full(30, 1000.0)
    res["net_interval"] = (10000.0, 90000.0)
    res["net_total"] = 60000.0
    res["income_interval"] = (60000.0, 120000.0)
    assert generate_alerts(res, hist) == []


def test_alert_evaluation_excludes_overdrawn_starts(data):
    S, W = data
    Wt = W["test"]
    day = shortfall_day(Wt)
    assert ((day >= 0) & (day <= 30)).all()
    perfect = (day > 0).astype(float)
    al = evaluate_alerts({"oracle": perfect}, Wt, S)
    row = al[(al.model == "oracle") & al.threshold.str.startswith("critical")].iloc[0]
    if al.attrs["n_events"]:
        assert row.recall == 1.0 and row.precision == 1.0


# ---------------------------------------------------------------- scenarios
def test_scenarios_move_money_the_right_way():
    pi, pe = np.full(30, 100.0), np.full(30, 50.0)
    a, _ = apply_scenario(pi, pe, delay_income=10)
    assert a[:10].sum() == 0 and a.sum() == pytest.approx(2000.0)
    _, b = apply_scenario(pi, pe, shock_share=0.5, shock_day=5)
    assert b.sum() == pytest.approx(1500 * 1.5) and b[5] == pytest.approx(800.0)
    c, d = apply_scenario(pi, pe, income_mult=0.6, expense_mult=1.3)
    assert c.sum() == pytest.approx(1800.0) and d.sum() == pytest.approx(1950.0)


@pytest.mark.skipif(not (ROOT / "artifacts" / "calibration.npz").exists(), reason="run the experiment first")
def test_forecast_api_targets_and_stress_test():
    from cashflow.forecast_api import available_models, forecast, stress_test
    df = simulate(SimConfig(n_users=2, n_days=400, seed=5))
    hist = df[df.user_id == 0].reset_index(drop=True)
    model = "Seasonal avg (last 3 months)" if "Seasonal avg (last 3 months)" in available_models() else available_models()[0]
    res = forecast(hist, model=model)
    lo, hi = res["income_interval"]
    assert lo <= res["income"].sum() <= hi
    st = stress_test(res, model)
    assert len(st) == 6 and st["P(short)"].between(0, 1).all()
    base = st.iloc[0]["P(short)"]
    assert (st.iloc[1:]["P(short)"] >= base - 1e-9).all()  # every scenario is a bad surprise
