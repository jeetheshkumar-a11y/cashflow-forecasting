"""XGBoost forecaster -- the strongest classical machine-learning baseline.

One *global* gradient-boosted tree model learns across all users (like the
deep models) from hand-made summary features of the last 90-180 days:

    * income / expense sums over the last 7, 14, 30, 60, 90 days
    * share of days with money in / out, largest single payment, volatility
    * irregular-income features: days since the last payment, longest gap,
      ADI and CV^2 (Syntetos-Boylan), month-to-month income volatility,
      concentration in the biggest payment
    * the same calendar period one, two and three months ago (bills repeat)
    * current balance relative to spending ("cushion")
    * calendar of the forecast start (day of month, month of year)

Everything is divided by the window's own scale (average daily flow), so one
model serves people who earn 20k and 2 lakh a month.

Targets.  Separate regressors forecast the 30-day *income* total and the
30-day *expense* total (L1 loss, because the project scores MAE).  A third
regressor forecasts the 30-day *net* cash flow directly, so the project can
answer: is it better to forecast net directly, or as income minus expenses?

Daily path.  Trees predict totals, but the balance path (and so the shortfall
risk) needs to know *when* money moves.  The total is spread over the 30
days using the person's own 3-month calendar profile (when rent, EMIs and
card bills usually hit); with no profile it is spread evenly.
"""
from __future__ import annotations

import numpy as np

from ..features import Series, Windows
from ..irregularity import income_profile
from .baselines import Model, SeasonalNaive

FEATURE_NAMES = (
    [f"inc_sum_{w}" for w in (7, 14, 30, 60, 90)] + [f"exp_sum_{w}" for w in (7, 14, 30, 60, 90)]
    + ["inc_active", "exp_active", "inc_max", "exp_max", "inc_std", "exp_std"]
    + ["days_since_income", "longest_gap", "adi", "cv2", "income_cv_month", "top_payment_share"]
    + [f"inc_lag_m{m}" for m in (1, 2, 3)] + [f"exp_lag_m{m}" for m in (1, 2, 3)]
    + ["cushion", "dom_sin", "dom_cos", "moy_sin", "moy_cos", "log_scale"]
)


def tabular_features(W: Windows, S: Series) -> np.ndarray:
    H = W.y_inc.shape[1]
    rows = []
    for n, (u, t) in enumerate(zip(W.user, W.origin)):
        inc, exp, s = S.inc[u], S.exp[u], W.scale[n]
        pi, pe = inc[t - 90:t] / s, exp[t - 90:t] / s
        f = [pi[-w:].sum() for w in (7, 14, 30, 60, 90)] + [pe[-w:].sum() for w in (7, 14, 30, 60, 90)]
        f += [(pi > 0).mean(), (pe > 0).mean(), pi.max(), pe.max(), pi.std(), pe.std()]
        p = income_profile(inc, t, 180)
        f += [p["days_since_income"], p["longest_gap"], p["adi"], p["cv2"], p["income_cv_month"],
              p["top_payment_share"]]
        # same calendar window 1, 2, 3 months back (via ~30-day steps, history only)
        for m in (1, 2, 3):
            a = max(0, t - 30 * m)
            f.append(inc[a:min(a + H, t)].sum() / s)
        for m in (1, 2, 3):
            a = max(0, t - 30 * m)
            f.append(exp[a:min(a + H, t)].sum() / s)
        d = S.dates[u][t]
        f += [np.tanh(W.b0[n] / (s * H)),
              np.sin(2 * np.pi * (d.day - 1) / d.days_in_month), np.cos(2 * np.pi * (d.day - 1) / d.days_in_month),
              np.sin(2 * np.pi * (d.month - 1) / 12), np.cos(2 * np.pi * (d.month - 1) / 12),
              np.log(s)]
        rows.append(f)
    return np.asarray(rows, dtype="float32")


def _spread(total, profile):
    """Spread 30-day totals over days following a calendar profile."""
    H = profile.shape[1]
    sums = profile.sum(1, keepdims=True)
    shape = np.where(sums > 0, profile / np.where(sums > 0, sums, 1.0), 1.0 / H)
    return total[:, None] * shape


class XGBForecaster(Model):
    name = "XGBoost"
    global_model = True
    uses_validation = True

    def __init__(self, n_estimators=1500, learning_rate=0.03, max_depth=5, seed=0, n_jobs=-1,
                 objective="reg:absoluteerror"):
        # L1 objective + MAE early stopping on the validation period: chosen on the
        # validation set only (squared and pseudo-Huber losses stopped after a few
        # trees on these heavy-tailed targets)
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                           subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                           objective=objective, eval_metric="mae", random_state=seed,
                           n_jobs=n_jobs, early_stopping_rounds=80, tree_method="hist")
        self.models = {}
        self.profile = SeasonalNaive(3)
        if objective != "reg:absoluteerror":
            self.name = "XGBoost (squared loss)"

    def _targets(self, W):
        return {"income": W.y_inc.sum(1) / W.scale, "expense": W.y_exp.sum(1) / W.scale,
                "net": (W.y_inc - W.y_exp).sum(1) / W.scale}

    def fit(self, W: Windows, S: Series, W_val: Windows | None = None):
        from xgboost import XGBRegressor
        X, Xv = tabular_features(W, S), tabular_features(W_val, S)
        y, yv = self._targets(W), self._targets(W_val)
        self.models = {}
        for k in ("income", "expense", "net"):
            m = XGBRegressor(**self.params)
            m.fit(X, y[k], eval_set=[(Xv, yv[k])], verbose=False)
            self.models[k] = m
        return self

    def predict_totals(self, W: Windows, S: Series) -> dict:
        X = tabular_features(W, S)
        out = {k: m.predict(X) * W.scale for k, m in self.models.items()}
        out["income"] = np.clip(out["income"], 0, None)
        out["expense"] = np.clip(out["expense"], 0, None)
        return out

    def predict(self, W: Windows, S: Series):
        tot = self.predict_totals(W, S)
        pi_prof, pe_prof = self.profile.predict(W, S)
        return _spread(tot["income"], pi_prof), _spread(tot["expense"], pe_prof)

    def feature_importance(self) -> dict:
        return {k: dict(zip(FEATURE_NAMES, m.feature_importances_.round(4).tolist()))
                for k, m in self.models.items()}
