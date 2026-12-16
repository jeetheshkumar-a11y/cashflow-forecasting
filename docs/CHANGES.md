# What changed in this version

Goal of this version: turn the project from an "LSTM vs GRU" comparison into a **complete
financial forecasting and risk-analysis system** for irregular earners, following four review
suggestions. Each suggestion, what was built, and where to find it:

## 1. Compare LSTM, GRU, ARIMA and XGBoost (not only deep learning)

| Added | Where |
|---|---|
| **ARIMA** — seasonal ARIMA(1,0,1)×(1,0,0)₇, refitted per person and forecast date on the last 180 days | `src/cashflow/models/baselines.py` (`ARIMAModel`) |
| **XGBoost** — one global gradient-boosted tree model on 37 features, separate income / expense / direct-net regressors | `src/cashflow/models/xgb.py` |
| Both in the main experiment, the real-data (Berka) experiment and the demo app | `scripts/run_experiment.py`, `scripts/run_berka.py`, `src/cashflow/forecast_api.py` |
| **Seed robustness**: every deep-model training run tested against the best non-deep model | `results/seed_robustness.csv` |
| **Loss ablation**: is XGBoost better because of trees or because of its training loss? (LSTM/GRU with daily MAE and with 30-day-total MAE, XGBoost with squared loss) | `results/loss_ablation.csv`, `--no-ablation` to skip |
| Optional `loss="total_mae"` for the deep models (absolute error of 30-day totals + daily MSE) | `src/cashflow/models/deep.py` |

**Finding:** XGBoost is the most accurate model on income, expenses and net, on simulated *and*
real bank data; LSTM/GRU are next and clearly beat ARIMA, ETS and naive baselines. About half of
XGBoost's lead comes from training on the right target (absolute error of 30-day totals); under a
matched loss it still wins. GRU/LSTM give the best cash-shortage probabilities.

## 2. Forecast income, expenses and net cash flow separately

| Added | Where |
|---|---|
| Accuracy per target: MAE, **bias** (over/under-forecast), WAPE, skill, rank | `src/cashflow/analysis.py`, `results/targets_accuracy.csv` |
| Best model per target vs reference and runner-up (bootstrap CIs) | `results/targets_significance.csv` |
| **Separate uncertainty intervals** for income, expenses and net (each scaled by its own volatility) | `src/cashflow/features.py` (`sigma_inc`, `sigma_exp`), `results/targets_intervals.csv` |
| Direct net forecast vs income − expenses (XGBoost) | `targets_accuracy.csv` row "XGBoost (direct net)" |
| App tab "Income · Expenses · Net" with three totals, three ranges and "what really happened" | `app/streamlit_app.py` |
| Chart | `results/figures/targets_comparison.png` |

**Finding:** deep models under-forecast spending by ~₹5,000 a month and are too optimistic about
net, so they miss most deficit months; forecasting net directly is not significantly better.

## 3. Focus on irregular income

| Added | Where |
|---|---|
| Income-pattern measures from history only: ADI, CV², Syntetos–Boylan class, days since last payment, longest gap, monthly volatility, payment concentration | `src/cashflow/irregularity.py` |
| These measures as XGBoost features (and their importance) | `src/cashflow/models/xgb.py`, `results/xgboost_feature_importance.json` |
| Accuracy and interval coverage per income pattern, volatility group and persona | `results/irregular_income_by_group.csv`, `results/income_patterns.csv` |
| **Income-drought detection** (month with < 25% of usual income) | `results/income_drought_detection.csv` |
| App: this person's income pattern panel | "Income · Expenses · Net" tab |
| Chart | `results/figures/irregular_income.png` |

## 4. Cash-shortage prediction, uncertainty analysis and financial alerts

| Added | Where |
|---|---|
| Six alert rules: SHORTFALL, LOW_RUNWAY, DEFICIT, INCOME_DROUGHT, BIG_BILL, SPENDING_UP | `src/cashflow/alerts.py` |
| **Alert evaluation**: precision, recall, false-alarm rate, warning days, vs a no-model rule of thumb | `results/alerts_shortfall.csv`, `results/alerts_deficit.csv`, `results/figures/alerts_shortfall.png` |
| **What-if stress tests** (late payment, lost client, emergency, festival season, combined) for one person and for the whole population | `src/cashflow/forecast_api.py` (`stress_test`), `results/stress_scenarios.csv` |
| App tabs "Risk & alerts" and "What-if stress test" | `app/streamlit_app.py` |

(The existing conformal intervals and shortfall probability were kept and now cover all new models.)

## Realistic synthetic data

| Added | Where |
|---|---|
| **Realism check**: 7 unit-free statistics, simulator vs 500 real Berka bank accounts | `scripts/check_realism.py`, `results/realism_report.csv`, `results/figures/realism.png` |
| Per-persona statistics of the simulator | `results/realism_by_persona.csv` |

The simulator itself was deliberately **not** changed, so earlier results stay comparable.

## Other changes

* `requirements.txt`: added `xgboost`.
* `src/cashflow/pipeline.py`: models that need the validation set for early stopping (XGBoost) get it.
* Tests: `tests/test_extended.py` (11 new tests); `tests/test_app.py` updated for the new tabs. 31 tests in total.
* Docs: `README.md` rewritten around the new results; `docs/METHODOLOGY.md` sections 5b–5e;
  `docs/FILES.md` lists every new file.
* Results regenerated with the full run (`results/`, `artifacts/`); new real-data run in
  `results/berka/20261209T082043028379Z/` (its trained models are not committed: 48 MB, regenerable).
