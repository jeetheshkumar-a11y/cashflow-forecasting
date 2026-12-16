# What each file contains

```
cashflow-forecasting/
├── README.md                     project overview, headline results, how to run
├── requirements.txt              Python packages (pip install -r requirements.txt)
├── LICENSE                       MIT licence
├── .gitignore                    keeps big/regenerable files (PaySim CSV, caches) out of git
│
├── src/cashflow/                 the Python package with all the logic
│   ├── simulate.py               realistic freelancer simulator + shifted world + CSV→daily converter
│   ├── features.py               turns daily series into 90-day-in / 30-day-out training windows
│   ├── pipeline.py               time-ordered train/val/calibration/test split, fit/predict loop,
│   │                             uncertainty report per model
│   ├── metrics.py                MAE metrics, user-level paired bootstrap, Brier, AUC, reliability
│   ├── conformal.py              split conformal intervals (standard + normalized), shortfall
│   │                             probability, balance fan bands, MAPIE cross-check
│   ├── forecast_api.py           one-call forecast for a single person (used by the demo):
│   │                             income / expense / net with separate intervals, what-if stress tests
│   ├── irregularity.py           NEW irregular-income measures: ADI, CV², Syntetos-Boylan pattern,
│   │                             income gaps, volatility groups, income-drought events
│   ├── analysis.py               NEW income vs expenses vs net accuracy, per-target intervals,
│   │                             accuracy per income pattern, drought detection
│   ├── alerts.py                 NEW financial alerts (shortfall, low runway, deficit, income drought,
│   │                             big bill, spending up) + evaluation of alert precision / recall
│   ├── paysim.py                 loads the Kaggle PaySim CSV into hourly inflow/outflow
│   ├── plots.py                  all figures in results/figures/
│   └── models/
│       ├── baselines.py          Mean, Seasonal naive, Seasonal average, ETS, ARIMA (NEW), Prophet, Ridge
│       ├── xgb.py                NEW XGBoost: global gradient-boosted trees on irregular-income features,
│       │                         separate income / expense / direct-net regressors
│       ├── deep.py               LSTM, GRU and N-BEATS in TensorFlow/Keras
│       └── chronos_model.py      optional zero-shot Chronos-Bolt foundation model
│
├── scripts/
│   ├── run_experiment.py         MAIN SCRIPT: simulate → train all models → backtest →
│   │                             conformal intervals → shortfall risk → shift test → figures
│   ├── check_realism.py          NEW is the synthetic data realistic? simulator vs real Berka accounts
│   ├── run_berka.py              same comparison on real Berka bank accounts (CZK)
│   ├── run_paysim.py             same comparison on the PaySim dataset (needs the Kaggle CSV)
│   └── make_sample_statement.py  writes data/sample_statement.csv for the demo
│
├── app/
│   └── streamlit_app.py          interactive demo: pick a simulated freelancer or upload a CSV
│                                 statement → tabs: Risk & alerts · Income/Expenses/Net ·
│                                 What-if stress test · Compare models
│
├── artifacts/                    trained models used by the demo
│   ├── lstm.keras, gru.keras, nbeats.keras   trained networks (seed 0)
│   ├── xgboost.joblib            NEW trained XGBoost model
│   └── calibration.npz           calibration-set errors needed for the conformal bands
│
├── data/
│   └── sample_statement.csv      example bank statement (date, amount, category) to try in the demo
│
├── results/                      everything the README reports (produced by run_experiment.py)
│   ├── point_metrics.csv         accuracy of every model (MAE of 30-day income/expense/net, …)
│   ├── point_metrics_prophet_subset.csv   all models vs Prophet on the same 50 users
│   ├── bootstrap_vs_reference.csv          95% CIs and significance vs the reference model
│   ├── conformal_intervals.csv   coverage and width of 80%/90% intervals (+ MAPIE check)
│   ├── conformal_by_persona.csv  the same, split by freelancer type
│   ├── shortfall_risk.csv        Brier score / AUC of P(balance < 0)
│   ├── reliability_table.csv     data behind the reliability diagram
│   ├── distribution_shift.csv    accuracy and coverage in the shifted world
│   ├── targets_accuracy.csv      NEW MAE / bias / WAPE for income, expenses and net separately
│   ├── targets_significance.csv  NEW best model per target vs reference and runner-up (bootstrap)
│   ├── targets_intervals.csv     NEW 80%/90% interval coverage for income, expenses and net
│   ├── seed_robustness.csv       NEW every deep-model training run vs the best non-deep model
│   ├── irregular_income_by_group.csv  NEW accuracy per income pattern / volatility group / persona
│   ├── income_patterns.csv       NEW how many forecast windows fall in each income pattern
│   ├── income_drought_detection.csv   NEW can models see a low-income month coming?
│   ├── alerts_shortfall.csv      NEW precision / recall / warning time of cash-shortage alerts
│   ├── alerts_deficit.csv        NEW "you will spend more than you earn" alert accuracy
│   ├── stress_scenarios.csv      NEW share of people at risk under each what-if scenario
│   ├── xgboost_feature_importance.json  NEW which inputs XGBoost relies on
│   ├── realism_report.csv        NEW simulator vs real bank accounts (check_realism.py)
│   ├── realism_by_persona.csv    NEW the same statistics per freelancer type
│   ├── summary.json              headline numbers
│   ├── training_log.txt          console log of the full training run (timings, raw tables)
│   ├── run_log.txt               console log of the final analysis pass that wrote these files
│   └── figures/                  PNG charts shown in the README
│
├── docs/
│   ├── METHODOLOGY.md            how and why: data, splits, models, metrics, conformal, limits
│   ├── FILES.md                  this file
│   └── GITHUB_SETUP.md           create account → repo → upload → add collaborator
│
└── tests/
    ├── test_core.py              unit tests: simulator, no-leakage windows, conformal coverage,
    │                             MAPIE equality, baselines, bootstrap, CSV conversion
    ├── test_berka.py             Berka loader and calendar split
    ├── test_extended.py          NEW ARIMA, XGBoost, irregular income, per-target analysis,
    │                             alerts, what-if scenarios
    └── test_app.py               smoke test that the Streamlit demo runs end to end
```
