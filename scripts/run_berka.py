"""Train and evaluate on Berka bank accounts, amounts in CZK.

    python scripts/run_berka.py --quick
    python scripts/run_berka.py --users 200 --seeds 3 --epochs 25

    python scripts/run_berka.py --models seasonal ridge --users 20
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd

from cashflow.berka import DEFAULT_PATH, calendar_origins, load_berka
from cashflow.features import Series, make_windows
from cashflow.metrics import paired_bootstrap, per_window_errors
from cashflow.models.baselines import ARIMAModel, ETS, HistoricMean, RidgeDirect, SeasonalNaive
from cashflow.models.xgb import XGBForecaster
from cashflow.models.deep import KerasForecaster
from cashflow.pipeline import fit_predict, point_table, uncertainty_report


def write_json(path, value):
    # Replace the manifest atomically so interrupted runs retain readable metadata.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def dataset_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args, out, artifacts, manifest):
    print("Loading and reconciling Berka transactions...", flush=True)
    daily, audit = load_berka(args.csv, args.balance_tolerance)
    audit.to_csv(out / "reconciliation.csv", index=False)
    if daily.empty:
        raise ValueError("No accounts passed balance reconciliation; inspect reconciliation.csv")
    series = Series.from_frame(daily)
    boundaries = [daily.date.min().strftime("%Y-%m-%d"), args.train_until,
                  args.val_until, args.cal_until, (daily.date.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    origins = calendar_origins(series, boundaries, train_step=args.train_step, eval_step=args.eval_step)
    eligible = [user for user in series.users if all(origins[split][user] for split in origins)]
    if not eligible:
        raise ValueError("No accounts have windows in all four partitions; check split dates")
    rng = np.random.default_rng(args.selection_seed)
    selected = sorted(int(user) for user in rng.choice(eligible, min(args.users, len(eligible)), replace=False))
    series = Series.from_frame(daily[daily.user_id.isin(selected)])
    windows = {split: make_windows(series, origin, 90, 30) for split, origin in origins.items()}
    manifest.update(account_ids=selected, eligible_accounts=len(eligible),
                    reconciled_accounts=int(audit.included.sum()), excluded_accounts=int((~audit.included).sum()),
                    boundaries_exclusive_end=boundaries,
                    windows={split: len(window) for split, window in windows.items()},
                    window_dates={split: {"first_origin": str(pd.Timestamp(window.origin_date.min()).date()),
                                          "last_target": str((pd.Timestamp(window.origin_date.max()) + pd.Timedelta(days=29)).date())}
                                  for split, window in windows.items()})
    if len(windows["cal"]) < 10:
        raise ValueError("Need at least ten calibration windows for finite 90% conformal intervals")
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest["windows"]), flush=True)
    baseline_factories = {"mean": HistoricMean, "seasonal": lambda: SeasonalNaive(3),
                          "ridge": RidgeDirect, "ets": lambda: ETS(n_jobs=1),
                          "arima": ARIMAModel, "xgboost": XGBForecaster}
    metrics, intervals, risks, bootstrap, calibrations = [], [], [], [], {}
    reference = SeasonalNaive(3).predict(windows["test"], series)
    reference_error = per_window_errors(windows["test"], *reference)
    total_fits = sum(args.seeds if kind in ("lstm", "gru", "nbeats") else 1 for kind in args.models)
    completed = 0
    print(f"Starting {total_fits} model fits; deep models allow up to {args.epochs} epochs each.", flush=True)
    for kind in args.models:
        seeds = range(args.seeds) if kind in ("lstm", "gru", "nbeats") else [0]
        for seed in seeds:
            print(f"Fit {completed + 1}/{total_fits}: {kind}, seed {seed} (CZK)", flush=True)
            model = (KerasForecaster(kind, epochs=args.epochs, seed=seed, verbose=args.verbose)
                     if kind in ("lstm", "gru", "nbeats") else baseline_factories[kind]())
            predictions = fit_predict(model, windows["train"], windows["val"], series,
                                      {split: (windows[split], series) for split in ("cal", "test")})
            row = point_table({model.name: predictions}, windows["test"]).iloc[0].to_dict()
            row.update(seed=seed, currency="CZK", fit_seconds=predictions["fit_seconds"])
            metrics.append(row)
            unc, _, risk, _, _ = uncertainty_report(model.name, windows["cal"], predictions["cal"],
                                                   windows["test"], predictions["test"])
            intervals.append(unc.assign(seed=seed, currency="CZK"))
            risks.append({"model": model.name, "seed": seed, **risk})
            error = per_window_errors(windows["test"], *predictions["test"])
            difference, lower, upper = paired_bootstrap(error, reference_error, windows["test"].user)
            bootstrap.append({"model": model.name, "seed": seed, "currency": "CZK",
                              "MAE difference vs seasonal": difference, "95% lower": lower, "95% upper": upper})
            key = f"{kind}_s{seed}"
            if isinstance(model, KerasForecaster):
                model.save(artifacts / f"{key}.keras")
                write_json(artifacts / f"{key}_history.json", {k: [float(x) for x in v] for k, v in model.history.history.items()})
            else:
                joblib.dump(model, artifacts / f"{key}.joblib")
            cal = windows["cal"]
            fields = {"cal_true_net": cal.y_inc - cal.y_exp,
                      "cal_pred_net": predictions["cal"][0] - predictions["cal"][1],
                      "cal_b0": cal.b0, "cal_sigma": cal.sigma}
            calibrations.update({f"{key}|{field}": value for field, value in fields.items()})
            pd.DataFrame(metrics).to_csv(out / "point_metrics_by_seed.csv", index=False)
            pd.concat(intervals, ignore_index=True).to_csv(out / "conformal_intervals.csv", index=False)
            pd.DataFrame(risks).to_csv(out / "shortfall_risk.csv", index=False)
            pd.DataFrame(bootstrap).to_csv(out / "bootstrap_vs_seasonal.csv", index=False)
            np.savez_compressed(artifacts / "calibration.npz", **calibrations)
            completed += 1
            print(f"Completed {completed}/{total_fits} fits; metrics and model saved.", flush=True)
            if isinstance(model, KerasForecaster):
                from keras import backend
                backend.clear_session()
    metrics = pd.DataFrame(metrics)
    summary = metrics.groupby("model", sort=False)["MAE 30d net"].agg(
        mean_mae="mean", seed_std=lambda values: values.std(ddof=0), seeds="count").reset_index()
    summary["currency"] = "CZK"
    summary.to_csv(out / "summary.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chart = summary.sort_values("mean_mae")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(chart.model, chart.mean_mae, xerr=chart.seed_std)
    ax.invert_yaxis()
    ax.set_xlabel("30-day net cash-flow MAE (CZK); error bars show seed standard deviation")
    ax.set_title("Berka bank accounts, held-out calendar period")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2,
                        help="Keras progress: 0 silent, 1 batch progress, 2 one line per epoch")
    parser.add_argument("--models", nargs="+",
                        choices=["mean", "seasonal", "ridge", "ets", "arima", "xgboost", "lstm", "gru", "nbeats"],
                        default=["mean", "seasonal", "ridge", "arima", "xgboost", "lstm", "gru", "nbeats"])
    parser.add_argument("--train-until", default="1997-01-01")
    parser.add_argument("--val-until", default="1997-07-01")
    parser.add_argument("--cal-until", default="1998-01-01")
    parser.add_argument("--train-step", type=int, default=3)
    parser.add_argument("--eval-step", type=int, default=30)
    parser.add_argument("--selection-seed", type=int, default=2024)
    parser.add_argument("--balance-tolerance", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "berka")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts" / "berka")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.users, args.seeds, args.epochs = min(args.users, 20), 1, 2
    if min(args.users, args.seeds, args.epochs, args.train_step, args.eval_step) < 1:
        parser.error("Users, seeds, epochs and steps must be positive")
    args.models = list(dict.fromkeys(args.models))
    args.csv = args.csv.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out, artifacts = args.out / stamp, args.artifacts / stamp
    out.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "started_utc": stamp, "dataset": "PKDD99 Berka transactions",
                "source": "https://relational.fel.cvut.cz/dataset/Financial", "currency": "CZK",
                "lookback": 90, "horizon": 30, "python": sys.version,
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "artifact_directory": str(artifacts.resolve()),
                "notes": ["Accounts are historical bank customers; freelancer status is unknown.",
                          "Income and expense mean account inflows and outflows, including transfers.",
                          "Account selection uses reconciliation and availability in all four periods.",
                          "Same accounts occur across time splits; this evaluates future periods for known accounts.",
                          "Shortfall calibration assumes approximately exchangeable errors."]}
    write_json(out / "manifest.json", manifest)
    try:
        manifest["dataset_sha256"] = dataset_hash(args.csv)
        import importlib.metadata
        manifest["packages"] = {package: importlib.metadata.version(package)
                                for package in ("numpy", "pandas", "scikit-learn", "matplotlib", "joblib")}
        if any(kind in args.models for kind in ("lstm", "gru", "nbeats")):
            manifest["packages"]["tensorflow"] = importlib.metadata.version("tensorflow")
            manifest["packages"]["keras"] = importlib.metadata.version("keras")
        run(args, out, artifacts, manifest)
        manifest["status"] = "complete"
    except KeyboardInterrupt:
        manifest.update(status="interrupted", error="Stopped by keyboard interrupt")
        print(f"Run interrupted. Completed outputs are in {out}", flush=True)
        raise
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "manifest.json", manifest)
    print(f"Results saved to {out}", flush=True)


if __name__ == "__main__":
    main()
