"""Regression checks for real transaction ingestion and calendar splits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cashflow.berka import calendar_origins, load_berka
from cashflow.features import Series, make_windows


def statement(tmp_path, rows):
    path = tmp_path / "trans.asc"
    pd.DataFrame(rows, columns=["trans_id", "account_id", "date", "type", "amount", "balance"]).to_csv(path, sep=";", index=False)
    return path


def test_daily_close_uses_reconciliation_and_fills_gaps(tmp_path):
    path = statement(tmp_path, [(1, 1, "930101", "PRIJEM", 100, 150),
                                (2, 1, "930103", "VYDAJ", 20, 160),
                                (3, 1, "930103", "PRIJEM", 30, 180),
                                (4, 1, "930104", "VYBER", 10, 150)])
    daily, audit = load_berka(path)
    np.testing.assert_allclose(daily.balance, [150, 150, 160, 150])
    np.testing.assert_allclose(daily.balance_start, [50, 150, 150, 160])
    assert daily.iloc[2].income == 30 and daily.iloc[2].expense == 20
    assert audit.included.all()


def test_mismatch_is_reported_and_account_excluded(tmp_path):
    path = statement(tmp_path, [(1, 1, "930101", "PRIJEM", 100, 100),
                                (2, 1, "930102", "VYDAJ", 10, 200)])
    daily, audit = load_berka(path)
    assert daily.empty
    assert audit.iloc[0].failed_days == 1
    assert audit.iloc[0].max_balance_error_czk == 110


def test_rounding_tolerance_preserves_recorded_balance(tmp_path):
    path = statement(tmp_path, [(1, 1, "930101", "PRIJEM", 100, 100),
                                (2, 1, "930102", "VYDAJ", 10, 89.9)])
    daily, audit = load_berka(path)
    assert daily.iloc[-1].balance == 89.9
    assert audit.iloc[0].max_balance_error_czk == pytest.approx(0.1)
    assert load_berka(path, balance_tolerance=0)[0].empty


def test_unknown_direction_and_duplicate_transactions_fail(tmp_path):
    row = (1, 1, "930101", "UNKNOWN", 100, 100)
    with pytest.raises(ValueError, match="directions"):
        load_berka(statement(tmp_path, [row]))
    row = (1, 1, "930101", "PRIJEM", 100, 100)
    with pytest.raises(ValueError, match="Duplicate"):
        load_berka(statement(tmp_path, [row, row]))


def test_calendar_targets_do_not_cross_partitions():
    dates = pd.date_range("1995-01-01", "1998-12-31")
    frame = pd.DataFrame({"date": dates, "income": 1.0, "expense": 0.5, "balance": 100.0})
    series = Series.from_frame(frame)
    edges = ["1995-01-01", "1997-01-01", "1997-07-01", "1998-01-01", "1999-01-01"]
    origins = calendar_origins(series, edges)
    for index, split in enumerate(("train", "val", "cal", "test")):
        window = make_windows(series, origins[split], 90, 30)
        assert len(window) > 0
        assert pd.Timestamp(window.origin_date.min()) >= pd.Timestamp(edges[index])
        assert pd.Timestamp(window.origin_date.max()) + pd.Timedelta(days=29) < pd.Timestamp(edges[index + 1])
    with pytest.raises(ValueError, match="increasing"):
        calendar_origins(series, edges[::-1])


def test_interrupted_run_manifest_is_marked(tmp_path, monkeypatch):
    import importlib.util
    import json

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_berka.py"
    spec = importlib.util.spec_from_file_location("run_berka", script)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    source = tmp_path / "trans.asc"
    source.write_text("test input", encoding="utf-8")
    results = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [str(script), "--csv", str(source), "--models", "ridge",
                                     "--out", str(results), "--artifacts", str(tmp_path / "artifacts")])

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.main()
    manifest = json.loads(next(results.glob("*/manifest.json")).read_text())
    assert manifest["status"] == "interrupted"
    assert "finished_utc" in manifest
    assert manifest["settings"]["verbose"] == 2
