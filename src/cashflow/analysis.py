"""Extended analysis: income / expense / net separately, irregular income,
uncertainty per target, and risk alerts.  Called by scripts/run_experiment.py.

All functions take one prediction per model ``P[name] = (pred_income[N,H], pred_expense[N,H])``
on the same windows, and return tidy DataFrames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conformal import split_conformal
from .irregularity import drought_events, window_profiles
from .metrics import paired_bootstrap

TARGETS = ("income", "expense", "net")


def _totals(W, p=None):
    if p is None:
        return {"income": W.y_inc.sum(1), "expense": W.y_exp.sum(1), "net": (W.y_inc - W.y_exp).sum(1)}
    return {"income": p[0].sum(1), "expense": p[1].sum(1), "net": (p[0] - p[1]).sum(1)}


def target_table(P: dict, W, ref: str, extra_net: dict | None = None) -> pd.DataFrame:
    """Accuracy of the 30-day total, for income, expenses and net separately.

    MAE      average absolute error (currency)
    bias     average (forecast - actual); negative = forecasts too low
    WAPE     sum |error| / sum |actual|   (percent error that is safe with zero months)
    skill    1 - MAE / MAE of the reference model
    rank     1 = best model for that target
    ``extra_net``: models that forecast net directly (name -> net totals)."""
    truth = _totals(W)
    rows = []
    for name, p in P.items():
        tot = _totals(W, p)
        for k in TARGETS:
            e = tot[k] - truth[k]
            rows.append({"model": name, "target": k, "MAE": np.abs(e).mean(), "bias": e.mean(),
                         "WAPE": np.abs(e).sum() / np.abs(truth[k]).sum()})
    for name, net in (extra_net or {}).items():
        e = net - truth["net"]
        rows.append({"model": name, "target": "net", "MAE": np.abs(e).mean(), "bias": e.mean(),
                     "WAPE": np.abs(e).sum() / np.abs(truth["net"]).sum()})
    df = pd.DataFrame(rows)
    refs = df[df.model == ref].set_index("target").MAE
    df["skill vs " + ref] = 1 - df.MAE / df.target.map(refs)
    df["rank"] = df.groupby("target").MAE.rank(method="min").astype(int)
    return df.sort_values(["target", "MAE"]).reset_index(drop=True)


def target_significance(P: dict, W, best: dict, ref: str) -> pd.DataFrame:
    """For each target: best model vs the reference and vs the runner-up
    (paired bootstrap over users, 95% CI)."""
    truth = _totals(W)
    rows = []
    for k in TARGETS:
        err = {n: np.abs(_totals(W, p)[k] - truth[k]) for n, p in P.items()}
        order = sorted(err, key=lambda n: err[n].mean())
        winner = order[0]
        for other in dict.fromkeys([ref, order[1]]):
            if other == winner:
                continue
            d, lo, hi = paired_bootstrap(err[winner], err[other], W.user)
            rows.append({"target": k, "best model": winner, "compared with": other, "MAE difference": d,
                         "95% lower": lo, "95% upper": hi, "significant": hi < 0})
    return pd.DataFrame(rows)


def target_intervals(P_cal: dict, Wc, P_test: dict, Wt, alpha=0.1) -> pd.DataFrame:
    """Normalized split-conformal (1-alpha) intervals for each target separately."""
    tc, tt = _totals(Wc), _totals(Wt)
    sig_c = {"income": Wc.sigma_inc, "expense": Wc.sigma_exp, "net": Wc.sigma}
    sig_t = {"income": Wt.sigma_inc, "expense": Wt.sigma_exp, "net": Wt.sigma}
    rows = []
    for name in P_test:
        pc, pt = _totals(Wc, P_cal[name]), _totals(Wt, P_test[name])
        for k in TARGETS:
            lo, hi, _ = split_conformal(tc[k], pc[k], pt[k], alpha, sig_c[k], sig_t[k])
            if k != "net":
                lo = np.maximum(lo, 0)
            inside = (tt[k] >= lo) & (tt[k] <= hi)
            rows.append({"model": name, "target": k, "nominal": 1 - alpha, "coverage": inside.mean(),
                         "mean width": (hi - lo).mean(),
                         "width / mean actual": (hi - lo).mean() / np.abs(tt[k]).mean()})
    return pd.DataFrame(rows)


def irregular_income_report(P: dict, P_cal: dict, Wc, Wt, S) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Model accuracy and interval coverage per income pattern.

    Returns (by_group, drought, profiles).  Errors are normalized by the
    group's mean actual 30-day income, so groups with different income levels
    are comparable ("income error as % of typical income")."""
    prof = window_profiles(Wt, S)
    truth = _totals(Wt)
    tc = _totals(Wc)
    rows = []
    for name, p in P.items():
        tot = _totals(Wt, p)
        lo, hi, _ = split_conformal(tc["income"], _totals(Wc, P_cal[name])["income"], tot["income"], 0.1,
                                    Wc.sigma_inc, Wt.sigma_inc)
        for col in ("volatility_group", "pattern", "persona"):
            for g, idx in prof.groupby(col).groups.items():
                i = np.asarray(idx)
                mean_inc = truth["income"][i].mean()
                rows.append({"model": name, "grouping": col, "group": g, "windows": len(i),
                             "income MAE": np.abs(tot["income"][i] - truth["income"][i]).mean(),
                             "income error % of typical income": np.abs(tot["income"][i] - truth["income"][i]).mean() / mean_inc,
                             "income bias % of typical income": (tot["income"][i] - truth["income"][i]).mean() / mean_inc,
                             "net MAE": np.abs(tot["net"][i] - truth["net"][i]).mean(),
                             "90% income interval coverage": ((truth["income"][i] >= np.maximum(lo[i], 0)) &
                                                             (truth["income"][i] <= hi[i])).mean()})
    by_group = pd.DataFrame(rows)

    # income droughts: next month brings < 25% of usual income
    event = drought_events(Wt, S)
    usual = np.array([S.inc[u][max(0, t - 90):t].mean() * Wt.y_inc.shape[1] for u, t in zip(Wt.user, Wt.origin)])
    drows = []
    for name, p in P.items():
        tot = _totals(Wt, p)
        lo, _, _ = split_conformal(tc["income"], _totals(Wc, P_cal[name])["income"], tot["income"], 0.2,
                                   Wc.sigma_inc, Wt.sigma_inc)
        for rule, flag in (("point forecast < 25% of usual", tot["income"] < 0.25 * usual),
                           ("pessimistic bound (P10) < 25% of usual", lo < 0.25 * usual)):
            tp = (flag & event).sum()
            drows.append({"model": name, "rule": rule, "droughts": int(event.sum()), "flagged": int(flag.sum()),
                          "recall": tp / max(event.sum(), 1), "precision": tp / flag.sum() if flag.sum() else np.nan})
    return by_group, pd.DataFrame(drows), prof
