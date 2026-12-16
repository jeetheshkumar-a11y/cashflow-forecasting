"""Financial alerts: turn forecasts into plain-language warnings.

Each alert has a level (critical / warning / info), a short title, a message
and the numbers behind it.  All thresholds are module constants so they can
be tuned and are documented in one place.

Alert rules (``generate_alerts``):

    SHORTFALL      P(balance drops below 0 in the next 30 days)  >= 50% critical, >= 20% warning
    LOW_RUNWAY     current balance covers fewer than 30 days of forecast spending
    DEFICIT        forecast net cash flow for the month is negative
                   (critical when even the optimistic end of the interval is negative)
    INCOME_DROUGHT no income for longer than this person's usual longest gap, or the
                   income forecast's lower bound is below 25% of normal income
    BIG_BILL       a single day is expected to take more than 20% of the month's spending
    SPENDING_UP    last 30 days' spending is 30%+ above the previous 90-day average

``evaluate_alerts`` scores the SHORTFALL rule on held-out test windows
(precision, recall, false alarms, warning time) against a simple rule of
thumb that needs no model: "alert when the balance is below one month of
average past spending".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHORTFALL_CRITICAL = 0.5
SHORTFALL_WARNING = 0.2
RUNWAY_DAYS = 30
DROUGHT_FRACTION = 0.25
BIG_BILL_SHARE = 0.20
SPENDING_UP_RATIO = 1.3
LEVEL_ORDER = {"critical": 0, "warning": 1, "info": 2}


def _alert(level, code, title, message, **values):
    return {"level": level, "code": code, "title": title, "message": message, **values}


def _money(x, currency="₹"):
    return f"-{currency}{abs(x):,.0f}" if x < 0 else f"{currency}{x:,.0f}"


def generate_alerts(res: dict, hist: pd.DataFrame, currency: str = "₹") -> list[dict]:
    """Alerts for one person.  ``res`` is the output of ``forecast_api.forecast``,
    ``hist`` the daily history (date, income, expense, balance)."""
    out = []
    H = len(res["income"])
    p = res["p_short"]
    if p >= SHORTFALL_WARNING:
        day = res["dates"][int(np.argmin(res["balance_point"]))]
        level = "critical" if p >= SHORTFALL_CRITICAL else "warning"
        out.append(_alert(level, "SHORTFALL", f"{p:.0%} chance your balance goes below zero",
                          f"The lowest point is expected around {day:%d %b}, at about "
                          f"{_money(res['min_balance'], currency)}. Delay optional spending or chase unpaid invoices now.",
                          probability=p, day=str(day.date())))

    daily_spend = res["expense"].sum() / H
    if daily_spend > 0:
        runway = res["b0"] / daily_spend
        if runway < RUNWAY_DAYS:
            out.append(_alert("warning" if runway > 0 else "critical", "LOW_RUNWAY",
                              f"Your balance covers about {max(runway, 0):.0f} days of spending",
                              f"Forecast spending is about {_money(daily_spend * 30, currency)} a month. "
                              "A buffer of at least one month is a common minimum for irregular earners.",
                              runway_days=float(runway)))

    lo, hi = res["net_interval"]
    if res["net_total"] < 0:
        level = "critical" if hi < 0 else "warning"
        out.append(_alert(level, "DEFICIT", "You are likely to spend more than you earn this month",
                          f"Expected net cash flow {_money(res['net_total'], currency)} "
                          f"({res['level']:.0%} range {_money(lo, currency)} to {_money(hi, currency)}).",
                          net=res["net_total"]))

    inc = hist["income"].to_numpy()
    pay_days = np.flatnonzero(inc > 0)
    if len(pay_days):
        since = len(inc) - 1 - pay_days[-1]
        gaps = np.diff(pay_days) - 1
        usual_max = float(np.percentile(gaps, 90)) if len(gaps) >= 3 else 30.0
        normal = inc[-180:].mean() * H   # usual 30-day income over the last ~6 months
        inc_lo = res.get("income_interval", (np.nan, np.nan))[0]
        if since > max(usual_max, 7):
            out.append(_alert("warning", "INCOME_DROUGHT", f"No income for {since} days",
                              f"That is longer than 9 in 10 of your usual gaps between payments "
                              f"({usual_max:.0f} days). Follow up on pending invoices.", days=int(since)))
        elif np.isfinite(inc_lo) and normal > 0 and inc_lo < DROUGHT_FRACTION * normal:
            out.append(_alert("info", "INCOME_DROUGHT", "A low-income month is possible",
                              f"The pessimistic income forecast ({_money(inc_lo, currency)}) is below a quarter "
                              f"of your usual {_money(normal, currency)}.", income_low=float(inc_lo)))

    total_exp = res["expense"].sum()
    if total_exp > 0:
        k = int(np.argmax(res["expense"]))
        share = res["expense"][k] / total_exp
        if share > BIG_BILL_SHARE:
            out.append(_alert("info", "BIG_BILL", f"Large payment expected around {res['dates'][k]:%d %b}",
                              f"About {_money(res['expense'][k], currency)} ({share:.0%} of the month's spending) "
                              "usually goes out around this date (rent, EMI or card bill).",
                              day=str(res["dates"][k].date()), amount=float(res["expense"][k])))

    exp = hist["expense"].to_numpy()
    if len(exp) >= 120:
        recent, before = exp[-30:].sum(), exp[-120:-30].sum() / 3
        if before > 0 and recent > SPENDING_UP_RATIO * before:
            out.append(_alert("info", "SPENDING_UP", f"Spending is up {recent / before - 1:.0%}",
                              f"Last 30 days: {_money(recent, currency)} vs a usual {_money(before, currency)} a month.",
                              ratio=float(recent / before)))
    return sorted(out, key=lambda a: LEVEL_ORDER[a["level"]])


# ---------------------------------------------------------------- evaluation
def _scores(alert, event):
    alert, event = np.asarray(alert, bool), np.asarray(event, bool)
    tp, fp = int((alert & event).sum()), int((alert & ~event).sum())
    fn, tn = int((~alert & event).sum()), int((~alert & ~event).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec + rec) else np.nan
    return {"alerts raised": int(alert.sum()), "precision": prec, "recall": rec, "F1": f1,
            "false alarm rate": fp / (fp + tn) if fp + tn else np.nan}


def shortfall_day(W) -> np.ndarray:
    """Day (1..H) of the first negative balance in each window; 0 = never."""
    path = W.b0[:, None] + np.cumsum(W.y_inc - W.y_exp, 1)
    neg = path < 0
    return np.where(neg.any(1), neg.argmax(1) + 1, 0)


def evaluate_alerts(model_probs: dict, W, S) -> pd.DataFrame:
    """Score SHORTFALL alerts of each model at both thresholds on windows ``W``.

    Only windows that *start* with a non-negative balance count: an account that
    is already overdrawn needs no forecast to raise an alarm."""
    day = shortfall_day(W)
    ok = W.b0 >= 0
    event = day > 0
    rows = []
    # rule of thumb without a model: balance below one month of past spending
    past_spend = np.array([S.exp[u][t - 90:t].mean() * 30 for u, t in zip(W.user, W.origin)])
    rule = W.b0 < past_spend
    rows.append({"model": "Rule of thumb (balance < 1 month of past spending)", "threshold": "-",
                 **_scores(rule[ok], event[ok]),
                 "median warning days": float(np.median(day[ok & rule & event])) if (ok & rule & event).any() else np.nan})
    for name, p in model_probs.items():
        for thr, label in ((SHORTFALL_WARNING, "warning (P >= 20%)"), (SHORTFALL_CRITICAL, "critical (P >= 50%)")):
            a = p >= thr
            hit = ok & a & event
            rows.append({"model": name, "threshold": label, **_scores(a[ok], event[ok]),
                         "median warning days": float(np.median(day[hit])) if hit.any() else np.nan})
    df = pd.DataFrame(rows)
    df.attrs["n_windows"] = int(ok.sum())
    df.attrs["n_events"] = int((ok & event).sum())
    return df


def evaluate_deficit_alerts(model_net: dict, W) -> pd.DataFrame:
    """DEFICIT rule (forecast net < 0) vs the actual sign of next month's net flow."""
    actual = (W.y_inc - W.y_exp).sum(1) < 0
    return pd.DataFrame([{"model": n, **_scores(np.asarray(v) < 0, actual)} for n, v in model_net.items()])
