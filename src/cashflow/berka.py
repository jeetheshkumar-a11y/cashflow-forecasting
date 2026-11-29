"""Load original PKDD'99 transactions in Czech koruna (CZK)."""
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "berka" / "trans.asc"
DIRECTIONS = {"PRIJEM": 1, "VYDAJ": -1, "VYBER": -1}


def load_berka(path=DEFAULT_PATH, balance_tolerance=1.0):
    """Return daily account histories and an account-level reconciliation audit.

    Daily closing balances are selected from recorded balances by agreement with
    the previous close plus that day's net transactions. File order and transaction
    IDs do not establish intraday order. Accounts with an ambiguous opening day
    or daily discrepancy above the tolerance are excluded in full. Differences
    within tolerance are retained and reported, without adjusting transactions.
    Histories stop at each account's last observed transaction date.
    """
    if not np.isfinite(balance_tolerance) or balance_tolerance < 0:
        raise ValueError("balance_tolerance must be finite and nonnegative")
    tx = pd.read_csv(path, sep=";", usecols=["trans_id", "account_id", "date", "type", "amount", "balance"],
                     dtype={"date": str, "type": str})
    if tx.empty or tx.isna().any().any():
        raise ValueError("Transactions must contain complete required fields")
    if tx.trans_id.duplicated().any():
        raise ValueError("Duplicate transaction IDs")
    unknown = set(tx.type) - DIRECTIONS.keys()
    if unknown:
        raise ValueError(f"Unknown transaction directions: {sorted(unknown)}")
    tx["date"] = pd.to_datetime(tx.date, format="%y%m%d", errors="raise")
    for column in ("amount", "balance"):
        tx[column] = pd.to_numeric(tx[column], errors="raise")
        if not np.isfinite(tx[column]).all():
            raise ValueError(f"Nonfinite {column}")
    if (tx.amount < 0).any():
        raise ValueError("Original amounts must be nonnegative")
    tx["signed"] = tx.amount * tx.type.map(DIRECTIONS)
    tx["income"] = tx.signed.clip(lower=0)
    tx["expense"] = -tx.signed.clip(upper=0)
    histories, audits = [], []
    for account, group in tx.groupby("account_id", sort=True):
        days = group.groupby("date", sort=True)
        first = days.get_group(group.date.min())
        audit = {"user_id": int(account), "transactions": len(group),
                 "start": str(group.date.min().date()), "end": str(group.date.max().date())}
        if len(first) != 1:
            audits.append(audit | {"included": False, "reason": "ambiguous opening day",
                                   "max_balance_error_czk": None, "failed_days": None})
            continue
        opening = float(first.balance.iloc[0] - first.signed.iloc[0])
        previous = opening
        records, errors = [], []
        totals = days.agg(income=("income", "sum"), expense=("expense", "sum"),
                          balances=("balance", list))
        for date, income, expense, balances in totals.itertuples():
            expected = previous + income - expense
            candidates = np.asarray(balances, dtype=float)
            closing = float(candidates[np.argmin(np.abs(candidates - expected))])
            errors.append(abs(closing - expected))
            records.append((date, income, expense, closing))
            previous = closing
        failed = int(np.count_nonzero(np.array(errors) > balance_tolerance + 1e-6))
        audits.append(audit | {"included": failed == 0, "reason": "ok" if failed == 0 else "balance mismatch",
                               "max_balance_error_czk": max(errors), "failed_days": failed})
        if failed:
            continue
        daily = pd.DataFrame(records, columns=["date", "income", "expense", "balance"]).set_index("date")
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
        daily[["income", "expense"]] = daily[["income", "expense"]].fillna(0.0)
        daily["balance"] = daily.balance.ffill()
        daily["balance_start"] = daily.balance.shift(1, fill_value=opening)
        daily["user_id"] = int(account)
        daily["persona"] = "bank account"
        histories.append(daily.rename_axis("date").reset_index())
    columns = ["date", "income", "expense", "balance", "balance_start", "user_id", "persona"]
    daily = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame(columns=columns)
    return daily, pd.DataFrame(audits)


def calendar_origins(series, boundaries, lookback=90, horizon=30, train_step=3, eval_step=30):
    """Origins with every target entirely inside its calendar partition.

    Earlier observed history can be used as input in later partitions.
    Default evaluation targets do not overlap within an account.
    """
    edges = pd.DatetimeIndex(pd.to_datetime(boundaries))
    if len(edges) != 5 or not edges.is_monotonic_increasing or edges.has_duplicates:
        raise ValueError("Supply five strictly increasing date boundaries")
    if min(lookback, horizon, train_step, eval_step) < 1:
        raise ValueError("Window lengths and steps must be positive")
    result = {}
    for index, name in enumerate(("train", "val", "cal", "test")):
        origins = {}
        for user in series.users:
            dates = series.dates[user]
            start = max(lookback, int(dates.searchsorted(edges[index])))
            stop = min(len(dates), int(dates.searchsorted(edges[index + 1]))) - horizon
            step = train_step if name == "train" else eval_step
            origins[user] = list(range(start, stop + 1, step))
        result[name] = origins
    return result
