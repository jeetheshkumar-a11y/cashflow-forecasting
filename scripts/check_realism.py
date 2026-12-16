"""Is the synthetic data realistic?  Compare the simulator with real bank accounts.

    python scripts/check_realism.py                 # simulator only
    python scripts/check_realism.py --berka         # + real Berka accounts (data/berka/trans.asc)

Only *unit-free* statistics are compared (shares, ratios, coefficients of
variation), so rupees vs Czech koruna and different income levels do not
matter.  Berka customers are ordinary 1990s bank customers, not freelancers,
so the simulator is EXPECTED to be more irregular on the income side; the
point is that both live in the same realistic range (e.g. income arriving on
a few days a month, rent-like spikes early in the month, some months in
deficit), not that they are identical.

Writes results/realism_report.csv, results/realism_by_persona.csv and
results/figures/realism.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cashflow.irregularity import income_profile
from cashflow.simulate import SimConfig, simulate

STATS = {
    "income_days_per_month": "Days per month with any income",
    "expense_days_per_month": "Days per month with any spending",
    "income_cv_month": "Month-to-month income swing (CV)",
    "deficit_month_share": "Share of months spending more than earning",
    "top_income_day_share": "Biggest income day, share of that month's income",
    "early_month_expense_share": "Share of spending in days 1-7 of the month",
    "longest_income_gap_days": "Longest gap without income (days, last 180)",
}


def account_stats(g: pd.DataFrame) -> dict:
    g = g.sort_values("date")
    m = g.assign(month=g.date.dt.to_period("M"))
    months = m.groupby("month").agg(inc=("income", "sum"), exp=("expense", "sum"),
                                    inc_days=("income", lambda x: (x > 0).sum()),
                                    exp_days=("expense", lambda x: (x > 0).sum()),
                                    top_inc=("income", "max"))
    months = months.iloc[1:-1]  # drop partial first / last month
    if len(months) < 6 or months.inc.mean() <= 0:
        return {}
    early = m[m.date.dt.day <= 7].groupby("month").expense.sum().reindex(months.index, fill_value=0)
    inc = g.income.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        top_share = (months.top_inc / months.inc).replace([np.inf], np.nan)
        early_share = (early / months.exp).replace([np.inf], np.nan)
    return {
        "income_days_per_month": months.inc_days.mean(),
        "expense_days_per_month": months.exp_days.mean(),
        "income_cv_month": months.inc.std() / months.inc.mean(),
        "deficit_month_share": (months.exp > months.inc).mean(),
        "top_income_day_share": top_share.median(),
        "early_month_expense_share": early_share.median(),
        "longest_income_gap_days": income_profile(inc, len(inc), 180)["longest_gap"],
    }


def table(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = [account_stats(g) | {"user_id": u} for u, g in df.groupby("user_id")]
    out = pd.DataFrame([r for r in rows if len(r) > 1])
    out["source"] = label
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--berka", action="store_true", help="also load real accounts from data/berka/trans.asc")
    ap.add_argument("--berka-accounts", type=int, default=500)
    args = ap.parse_args()
    out, figs = ROOT / "results", ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    sim = simulate(SimConfig(n_users=200))
    t_sim = table(sim, "Simulator (200 freelancers)")
    t_sim = t_sim.merge(sim.groupby("user_id").persona.first().reset_index(), on="user_id")
    frames = [t_sim]
    if args.berka:
        from cashflow.berka import DEFAULT_PATH, load_berka
        daily, _ = load_berka(DEFAULT_PATH)
        ids = np.random.default_rng(0).choice(daily.user_id.unique(), args.berka_accounts, replace=False)
        frames.append(table(daily[daily.user_id.isin(ids)], f"Berka real accounts ({args.berka_accounts})"))
    allt = pd.concat(frames, ignore_index=True)

    summ = allt.groupby("source")[list(STATS)].median().T
    summ.index = [STATS[k] for k in summ.index]
    q = allt.groupby("source")[list(STATS)].quantile([0.1, 0.9]).unstack()
    summ.to_csv(out / "realism_report.csv")
    t_sim.groupby("persona")[list(STATS)].median().rename(columns=STATS).T.to_csv(out / "realism_by_persona.csv")
    print("Median per account (10th-90th percentile in realism figure):\n")
    print(summ.round(2).to_string())

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, k in zip(axes.flat, STATS):
        for i, (src, g) in enumerate(allt.groupby("source")):
            v = g[k].dropna()
            ax.hist(v, bins=30, alpha=0.55, density=True, color=["#2a78d6", "#eb6834"][i], label=src)
        ax.set_title(STATS[k], fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Synthetic vs real accounts: distribution of each statistic across accounts",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figs / "realism.png", dpi=150)
    print(f"\nwrote {out / 'realism_report.csv'} and {figs / 'realism.png'}")


if __name__ == "__main__":
    main()
