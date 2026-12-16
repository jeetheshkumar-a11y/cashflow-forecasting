"""One-call forecasting for a single person -- used by the demo app.

    from cashflow.forecast_api import forecast, stress_test
    res = forecast(daily_df, model="GRU")
    res["p_short"], res["net_interval"], res["income_interval"], ...
    stress_test(res, model="GRU")      # what-if scenarios -> P(short) under each
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import ShortfallRisk, balance_fan, min_balance_path, split_conformal
from .features import Series, make_windows

ART = Path(__file__).resolve().parents[2] / "artifacts"
L, H = 90, 30
DEMO_MODELS = ("GRU", "N-BEATS", "LSTM", "XGBoost", "ARIMA", "Seasonal avg (last 3 months)", "ETS")
_KIND = {"GRU": "gru", "N-BEATS": "nbeats", "LSTM": "lstm"}


@lru_cache(maxsize=None)
def _calibration():
    z = np.load(ART / "calibration.npz")
    out = {}
    for k in z.files:
        model, field = k.split("|")
        out.setdefault(model, {})[field] = z[k]
    return out


@lru_cache(maxsize=None)
def _model(name):
    from .models.baselines import ARIMAModel, ETS, SeasonalNaive
    from .models.deep import KerasForecaster
    if name in _KIND:
        return KerasForecaster.load(ART / f"{_KIND[name]}.keras", kind=_KIND[name])
    if name == "XGBoost":
        import joblib
        return joblib.load(ART / "xgboost.joblib")
    if name == "ETS":
        return ETS(n_jobs=1)
    if name == "ARIMA":
        return ARIMAModel(n_jobs=1)
    return SeasonalNaive(3)


def _model_file_ok(m):
    if m in _KIND:
        return (ART / f"{_KIND[m]}.keras").exists()
    if m == "XGBoost":
        return (ART / "xgboost.joblib").exists()
    return True


def available_models():
    cal = _calibration() if (ART / "calibration.npz").exists() else {}
    return [m for m in DEMO_MODELS if m in cal and _model_file_ok(m)]


@lru_cache(maxsize=None)
def _risk(model):
    c = _calibration()[model]
    return ShortfallRisk().fit(min_balance_path(c["cal_b0"], c["cal_true_net"]),
                               min_balance_path(c["cal_b0"], c["cal_pred_net"]), c["cal_sigma"])


def _target_interval(c, target, pred_total, sigma, alpha):
    """Normalized split-conformal interval for one 30-day total (income or expense)."""
    if f"cal_true_{target}" not in c:
        return (np.nan, np.nan)
    lo, hi, _ = split_conformal(c[f"cal_true_{target}"], c[f"cal_pred_{target}"], np.array([pred_total]),
                                alpha, c[f"cal_sigma_{target}"], np.array([sigma]))
    return (max(float(lo[0]), 0.0), float(hi[0]))


def forecast(daily: pd.DataFrame, model: str = "GRU", levels=(0.8, 0.5)):
    """``daily`` needs columns date, income, expense, balance (one person,
    at least 90 days).  Forecasts the 30 days after the last date."""
    daily = daily.sort_values("date").reset_index(drop=True)
    if len(daily) < L + 1:
        raise ValueError(f"need at least {L + 1} days of history, got {len(daily)}")
    # pad H future days with zeros so the window builder can be reused
    fut_dates = pd.date_range(daily["date"].iloc[-1] + pd.Timedelta(days=1), periods=H, freq="D")
    pad = pd.DataFrame({"date": fut_dates, "income": 0.0, "expense": 0.0,
                        "balance": daily["balance"].iloc[-1]})
    full = pd.concat([daily[["date", "income", "expense", "balance"]], pad], ignore_index=True)
    full["user_id"] = 0
    S = Series.from_frame(full)
    t = len(daily)
    W = make_windows(S, {0: [t]}, L, H)
    pi, pe = _model(model).predict(W, S)
    pi, pe = np.clip(pi[0], 0, None), np.clip(pe[0], 0, None)

    c = _calibration()[model]
    alphas = tuple(round(1 - lv, 3) for lv in levels)
    point, bands = balance_fan(W.b0[0], pi - pe, c["cal_true_net"], c["cal_pred_net"], c["cal_sigma"],
                               W.sigma[0], alphas=alphas)
    lo, hi, _ = split_conformal(c["cal_true_net"].sum(1), c["cal_pred_net"].sum(1),
                                np.array([(pi - pe).sum()]), alphas[0], c["cal_sigma"], W.sigma[:1])
    risk = _risk(model)
    m_pred = min_balance_path(W.b0, (pi - pe)[None])
    p_short = float(risk.predict_proba(m_pred, W.sigma)[0])
    return {
        "model": model, "dates": fut_dates, "income": pi, "expense": pe, "net_total": float((pi - pe).sum()),
        "net_interval": (float(lo[0]), float(hi[0])), "level": levels[0],
        "income_interval": _target_interval(c, "inc", pi.sum(), W.sigma_inc[0], alphas[0]),
        "expense_interval": _target_interval(c, "exp", pe.sum(), W.sigma_exp[0], alphas[0]),
        "balance_point": point, "bands": bands, "b0": float(W.b0[0]), "sigma": float(W.sigma[0]),
        "p_short": p_short, "min_balance": float(m_pred[0]),
        "min_balance_q": risk.quantiles(m_pred, W.sigma, (0.1, 0.5, 0.9))[0],
    }


# ---------------------------------------------------------------- what-if scenarios
SCENARIOS = {
    "Client pays 15 days late": dict(delay_income=15),
    "Biggest client lost (40% less income)": dict(income_mult=0.6),
    "Medical emergency (half a month's spending)": dict(shock_share=0.5, shock_day=5),
    "Festival / wedding season (30% more spending)": dict(expense_mult=1.3),
    "Bad month: late payment + emergency": dict(delay_income=15, shock_share=0.5, shock_day=5),
}


def apply_scenario(pi, pe, delay_income=0, income_mult=1.0, expense_mult=1.0, shock_share=0.0, shock_day=0):
    """Return modified daily income / expense forecasts for a what-if scenario."""
    pi, pe = np.asarray(pi, float) * income_mult, np.asarray(pe, float) * expense_mult
    if delay_income:
        pi = np.r_[np.zeros(delay_income), pi[:-delay_income]]  # money pushed past the horizon is lost
    if shock_share:
        pe = pe.copy()
        pe[shock_day] += shock_share * pe.sum()
    return pi, pe


def stress_test(res: dict, model: str = "GRU", scenarios: dict | None = None) -> pd.DataFrame:
    """Shortfall probability and lowest balance under each what-if scenario.
    The same conformal error distribution as the base forecast is used, so the
    scenario changes only the expected flows, not the uncertainty."""
    risk = _risk(model)
    rows = [{"scenario": "Base forecast", "income": res["income"].sum(), "expense": res["expense"].sum(),
             "net": res["net_total"], "lowest balance": res["min_balance"], "P(short)": res["p_short"]}]
    for name, kw in (scenarios or SCENARIOS).items():
        pi, pe = apply_scenario(res["income"], res["expense"], **kw)
        m = min_balance_path(np.array([res["b0"]]), (pi - pe)[None])
        rows.append({"scenario": name, "income": pi.sum(), "expense": pe.sum(), "net": (pi - pe).sum(),
                     "lowest balance": float(m[0]),
                     "P(short)": float(risk.predict_proba(m, np.array([res["sigma"]]))[0])})
    return pd.DataFrame(rows)
