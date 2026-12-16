"""Irregular-income analysis.

Freelance income is not a smooth series: money arrives on a few days, in very
different amounts, with long dry spells in between.  This module measures
*how* irregular a person's income is, using only the history before a
forecast origin, so models can be compared per type of income pattern.

Classification follows Syntetos & Boylan (2005), the standard scheme for
intermittent series, applied to daily income:

    ADI  = average number of days between two income payments
    CV^2 = squared coefficient of variation of the payment sizes

                     CV^2 < 0.49        CV^2 >= 0.49
    ADI <  1.32      smooth             erratic
    ADI >= 1.32      intermittent       lumpy

Freelancers are almost never "smooth" (that would be income nearly every day
of similar size).  "Intermittent" = rare but similar payments (retainers),
"lumpy" = rare *and* very different payments (projects) -- the hardest case.

Further features used by the XGBoost model and the alert engine:
    days_since_income, longest_gap, income_cv_month (volatility of monthly
    income), share_income_days, top_payment_share (concentration).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADI_CUT, CV2_CUT = 1.32, 0.49
CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def income_profile(inc: np.ndarray, t: int, lookback: int = 180) -> dict:
    """Irregularity statistics of ``inc[t-lookback:t]`` (history only)."""
    x = np.asarray(inc[max(0, t - lookback):t], float)
    n = len(x)
    pay_days = np.flatnonzero(x > 0)
    k = len(pay_days)
    if k >= 2:
        adi = float(np.diff(pay_days).mean())
    elif k == 1:
        adi = float(n)
    else:
        adi = float(n + 1)
    sizes = x[pay_days]
    cv2 = float((sizes.std() / sizes.mean()) ** 2) if k >= 2 and sizes.mean() > 0 else 0.0
    gaps = np.diff(np.r_[-1, pay_days, n]) - 1 if n else np.array([0])
    months = [x[i:i + 30].sum() for i in range(0, n - 29, 30)] or [x.sum()]
    mean_m = float(np.mean(months))
    return {
        "adi": adi,
        "cv2": cv2,
        "days_since_income": float(n - 1 - pay_days[-1]) if k else float(n),
        "longest_gap": float(gaps.max()) if len(gaps) else float(n),
        "share_income_days": k / max(n, 1),
        "income_cv_month": float(np.std(months) / mean_m) if mean_m > 0 else 0.0,
        "top_payment_share": float(sizes.max() / sizes.sum()) if k else 0.0,
        "pattern": classify(adi, cv2),
    }


def classify(adi: float, cv2: float) -> str:
    if adi < ADI_CUT:
        return "smooth" if cv2 < CV2_CUT else "erratic"
    return "intermittent" if cv2 < CV2_CUT else "lumpy"


def window_profiles(W, S, lookback: int = 180) -> pd.DataFrame:
    """One row of irregularity statistics per forecast window."""
    rows = [income_profile(S.inc[u], t, lookback) for u, t in zip(W.user, W.origin)]
    df = pd.DataFrame(rows)
    df["user"] = W.user
    df["persona"] = W.persona
    # volatility tertile: a simple, data-driven split that always has 3 groups
    df["volatility_group"] = pd.qcut(df["income_cv_month"].rank(method="first"), 3,
                                     labels=["steady", "variable", "highly volatile"]).astype(str)
    return df


def drought_events(W, S, frac: float = 0.25, lookback: int = 90) -> np.ndarray:
    """True where the next H days bring less than ``frac`` of the person's usual
    H-day income (an "income drought" -- the scenario freelancers fear most)."""
    H = W.y_inc.shape[1]
    usual = np.array([S.inc[u][max(0, t - lookback):t].mean() * H for u, t in zip(W.user, W.origin)])
    return W.y_inc.sum(1) < frac * np.maximum(usual, 1.0)
