# Cash-flow forecasting & risk analysis for freelancers

A freelancer's income arrives in irregular lumps while rent, EMIs and card bills arrive like
clockwork. This project is a **complete forecasting and risk-analysis system** for that situation.
From a person's past transactions it:

1. forecasts **income, expenses and net cash flow** for the next 30 days, each with its own
   calibrated uncertainty range;
2. measures **how irregular** the person's income is and how much that hurts each model;
3. estimates the **chance of a cash shortage** (balance below ₹0) and raises **financial alerts**;
4. **stress-tests** the month with what-if scenarios (late payment, lost client, emergency, festival season).

The core is an **honest comparison** of deep learning (**LSTM, GRU, N-BEATS** in TensorFlow/Keras)
against classical statistics (**ARIMA, ETS, Prophet**), machine learning (**XGBoost**, Ridge) and naive
baselines, with **3 training runs per deep model**, **user-level bootstrap confidence intervals**, a
**loss ablation**, a **realism check against real bank accounts**, and a **real-data experiment** (Berka).

![Balance forecast with conformal bands](results/figures/fan_XGBoost.png)

---

## What the system does

| Part | What was done |
|---|---|
| **Data** | Realistic freelancer simulator: 4 personas (retainer, gig, project, seasonal), busy/dry regimes, late or unpaid invoices, month-start rent, EMIs, card-bill lumps, quarterly advance tax, summer utility peaks, Diwali, shocks, spending that reacts to balance. A deliberately *shifted* world tests robustness. **Realism is checked against 500 real bank accounts** (`scripts/check_realism.py`). |
| **Models** | Naive (mean, seasonal naive, seasonal average) · statistical (**ARIMA**, ETS, Prophet) · machine learning (Ridge, **XGBoost**) · deep learning (**LSTM**, **GRU**, N-BEATS); optional Chronos-Bolt. |
| **Targets** | **Income, expenses and net cash flow are forecast and scored separately** (MAE, bias, WAPE, own intervals). XGBoost also forecasts net *directly* to test "direct vs income − expenses". |
| **Irregular income** | Every forecast window is classified by income pattern (Syntetos–Boylan: intermittent / lumpy) and by month-to-month volatility; accuracy, coverage and **income-drought detection** are reported per group. |
| **Risk** | Split conformal intervals (standard + volatility-normalized, checked against MAPIE); conformal distribution of the lowest balance → **P(balance < ₹0 in 30 days)**; **six financial alerts**, with the shortage alert evaluated for precision, recall and warning time; **what-if stress tests** for one person and for the whole population. |
| **Evaluation** | Time-ordered train / validation / calibration / test split; 200 users × 3 years; 4,000 test windows; 95% CIs from a **user-level paired bootstrap**; every deep-model training run checked separately (`seed_robustness.csv`). |
| **Demo** | Streamlit app with four tabs: **Risk & alerts · Income / Expenses / Net · What-if stress test · Compare models**. Works on simulated freelancers or **your own bank-statement CSV**. |

## Headline results (simulated data, 200 users, held-out last 5 months)

Average 30-day income ≈ ₹56k and spending ≈ ₹57k per person. Mean absolute error of the 30-day
totals; deep models are the mean of 3 training runs (± standard deviation of net).

| Model | Income | Expenses | **Net cash flow** | Net skill vs seasonal avg | Train+predict time |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **₹27,666** | **₹12,791** | **₹29,714** | **+18.2%** | 21 s |
| LSTM | ₹28,882 | ₹14,618 | ₹31,882 ± 92 | +12.3% | 458 s |
| N-BEATS | ₹29,733 | ₹15,043 | ₹31,940 ± 398 | +12.1% | 63 s |
| GRU | ₹28,976 | ₹14,592 | ₹31,966 ± 149 | +12.0% | 411 s |
| Ridge (linear) | ₹31,438 | ₹15,459 | ₹32,313 | +11.1% | 0.6 s |
| ETS | ₹30,077 | ₹15,662 | ₹34,358 | +5.4% | 724 s |
| **ARIMA** | ₹31,645 | ₹15,709 | ₹35,615 | +2.0% (not significant) | 1,307 s |
| Seasonal avg (last 3 months) *(reference)* | ₹31,704 | ₹15,888 | ₹36,334 | 0 | 7 s |
| Mean (90 days) | ₹31,636 | ₹16,062 | ₹36,452 | −0.3% | 0.1 s |
| Seasonal naive (last month) | ₹35,608 | ₹18,864 | ₹42,941 | −18.2% | 3 s |
| Prophet *(50-user subset)* | worse than ETS and the 90-day mean on the same users | | | | slow |

![Which model forecasts each target best](results/figures/targets_comparison.png)

**What this says, honestly:**

1. **XGBoost is the most accurate model for income, expenses *and* net** — significantly better than
   the best deep model on all three (paired bootstrap; net: −₹1,753 vs N-BEATS, 95% CI [−₹2,393, −₹1,127]).
   All **9 of 9** deep-model training runs are significantly worse than XGBoost on every target
   (`seed_robustness.csv`). Deep learning still clearly beats ARIMA, ETS and all naive baselines.
2. **Why? About half of it is the training loss** (loss ablation, `loss_ablation.csv`). XGBoost
   is trained on the absolute error of the 30-day *total*, which is what MAE scores; the deep models
   minimise squared error per day. Trained with squared error, XGBoost **ties** the LSTM on net.
   Training the LSTM on the absolute error of the totals instead improves it significantly
   (net ₹31,754 → ₹30,835), but XGBoost still wins under the matched loss (−₹1,122, CI [−₹1,715, −₹495]).
   Plain daily absolute error is a trap: the typical (median) freelancer day has no income, so the
   network learns to predict **₹0 every day**.
3. **The deep models are systematically optimistic.** LSTM and GRU under-forecast spending by about
   ₹5,000 a month and over-forecast net by ₹4,300–4,800. That matters for alerts: GRU's "you will
   spend more than you earn" alert catches only **19%** of real deficit months, XGBoost's **66%**.
4. **But for cash-shortage *risk*, GRU and LSTM are best** (Brier 0.045 vs 0.046 for XGBoost): the
   shortage probability depends on *when* money moves, and the deep models learn the daily timing.
5. **Forecasting net directly vs as income − expenses**: XGBoost's direct-net model is 0.8% better,
   **not significant** (CI [−₹516, +₹54]). Separate forecasts lose nothing and also tell the person
   *where* the money comes from and goes.
6. **ARIMA** is only 2% better than the seasonal average here (not significant) and the slowest
   model (one fit per person, date and series). On real bank data it does better (see below).

## Irregular income

Almost no freelancer has "smooth" income: 86% of forecast windows are **lumpy** (rare *and*
very different payments) and 14% **intermittent** (Syntetos–Boylan). Splitting people by how much
their monthly income swings:

| 30-day income error, % of typical income | Steady | Variable | Highly volatile |
|---|---:|---:|---:|
| **XGBoost** | **34.7%** | **46.7%** | **73.4%** |
| LSTM | 35.3% | 49.4% | 76.5% |
| GRU | 35.1% | 49.8% | 76.6% |
| ARIMA | 36.8% | 56.1% | 84.9% |
| Seasonal avg (reference) | 36.5% | 54.9% | 87.2% |

![Irregular income](results/figures/irregular_income.png)

* For **steady** earners every model is about equally good. The learned models earn their keep on
  **irregular** income: XGBoost beats the reference by 8 points for variable and 14 points for
  highly volatile earners (LSTM / GRU: 5 and 11 points).
* XGBoost's most important inputs are irregular-income features: last month's income, days since
  the last payment and the average gap between payments (`xgboost_feature_importance.json`).
* **Income droughts** (a month bringing < 25% of usual income: 13% of windows, 30% for project
  freelancers) are **never** predicted by a point forecast — every model regresses towards the
  average. The pessimistic end of the 80% income range catches **77–89%** of droughts (82% for
  XGBoost and GRU), at the price of many false alarms (precision 17–24%). That is why the app shows a drought *risk*, not a
  drought *forecast*.
* 90% income intervals hold for every group (0.86–0.93 coverage) because they are scaled by each
  person's own volatility.

## Cash-shortage risk and alerts

Alerts are scored on 2,919 test windows that start with a non-negative balance (369 real shortfalls).

| Alert | Precision | Recall | False-alarm rate | Median warning |
|---|---:|---:|---:|---:|
| Rule of thumb, no model (balance < 1 month of past spending) | 38% | 97% | 23% | 12 days |
| GRU, warning (P ≥ 20%) | 50% | 87% | 13% | 10 days |
| **GRU, critical (P ≥ 50%)** | **68%** | **63%** | **4%** | 8 days |
| XGBoost, critical (P ≥ 50%) | 68% | 59% | 4% | 8 days |
| Seasonal avg, critical (P ≥ 50%) | 67% | 61% | 4% | 8 days |

![Alerts](results/figures/alerts_shortfall.png)

* The rule of thumb catches almost everything but **cries wolf on 23% of safe months**. Model-based
  critical alerts cut false alarms to 4% while still catching ~60% of shortages about a week ahead.
  The two levels work together: *warning* for broad coverage, *critical* when it is serious.
* The conformal probability itself is well calibrated (Brier 0.045 vs 0.074 for the "forecast dips
  below 0 → yes" rule).

The app raises six alert types: **SHORTFALL**, **LOW_RUNWAY** (balance < 30 days of spending),
**DEFICIT**, **INCOME_DROUGHT**, **BIG_BILL** (one day > 20% of the month's spending) and
**SPENDING_UP** (last 30 days 30%+ above usual). Thresholds live in `src/cashflow/alerts.py`.

### What-if stress test (whole test population, GRU risk model)

| Scenario | Share of people at high risk (P(short) ≥ 50%) |
|---|---:|
| Base forecast | 11.7% |
| Festival / wedding season (30% more spending) | 17.7% |
| Biggest client lost (40% less income) | 19.6% |
| Client pays 15 days late | 26.3% |
| Medical emergency (half a month's spending) | 26.4% |
| **Bad month: late payment + emergency** | **41.3%** |

A **15-day payment delay hurts more than losing 40% of income**: for people living close to the
edge, *timing* is the risk. The same scenarios run for one person in the app's "What-if" tab.

## Uncertainty: intervals that actually hold

| | Standard conformal | Normalized conformal |
|---|---|---|
| Coverage of the 90% net interval (all models) | 0.91–0.93 (too wide) | **0.89–0.90** |
| 90% income / expense intervals (normalized) | | 0.89–0.91 / 0.86–0.89 |
| Project freelancers (N-BEATS) | 0.85 (too narrow) | 0.88 |
| Gig workers (N-BEATS) | 0.96 (too wide) | 0.93 |

XGBoost gives the **narrowest** intervals at the same coverage (net interval width 4.6× the mean
|net| vs 4.9–5.4× for the other learned and statistical models). Our implementation matches MAPIE's `SplitConformalRegressor` exactly.

![Coverage](results/figures/conformal_coverage.png)

### Did the models only learn the simulator?

* **Shifted world** (payment delays ×1.8, dry spells ×2, shocks ×2, triple unpaid invoices),
  no retraining: every model gets 25–35% worse. XGBoost degrades the most (+34%, vs +29–32% for the
  deep models and +27% for ETS) but still ranks first. 90% intervals drop to 0.88–0.89 coverage and
  recover to 0.89–0.91 after re-calibration on recent data.
* **Realism check vs 500 real Berka bank accounts** (unit-free statistics, medians per account):

| Statistic | Simulator | Real accounts |
|---|---:|---:|
| Days per month with any income | 3.6 | 2.1 |
| Longest gap without income (days, last 180) | 27 | 21 |
| Share of months spending more than earning | 53% | 41% |
| Month-to-month income swing (CV) | 0.65 | 0.18 |
| Days per month with any spending | 14.4 | 3.2 |

  Income timing and the frequency of deficit months are realistic. Income swings much more than for
  Berka's mostly salaried customers — that is the freelancer setting, by design. Spending is spread
  over many more days because 1990s customers spent through a few cash withdrawals, while today's
  card/UPI spending is daily. ![Realism](results/figures/realism.png)

## Real bank accounts (Berka, CZK)

50 accounts, held-out calendar period (1998), deep models 3 training runs each:

| Model | 30-day net MAE (CZK) | vs seasonal avg |
|---|---:|---|
| **XGBoost** | **6,599** | −25%, significant |
| GRU | 7,264 ± 44 | −18%, significant in 3/3 runs |
| LSTM | 7,800 ± 56 | −12%, significant in 3/3 runs |
| **ARIMA** | 8,204 | −7%, significant |
| Mean (90d) | 8,768 | tie |
| Seasonal avg (last 3 months) | 8,842 | reference |
| N-BEATS | 9,793 ± 424 | not better |
| Ridge (linear) | 10,803 | worse |

The **same ranking as on simulated data**: XGBoost first, then GRU / LSTM, all clearly ahead of
the classical models. On real data the 90% intervals cover 84–88% (slightly below target), so
re-calibration on recent data matters in practice. Results: `results/berka/20261209T082043028379Z/`.

## What was *not* run here (and how to run it)

* **PaySim**: download `PS_20174392719_1491204439457_log.csv` from
  [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) into `data/`, then run
  `python scripts/run_paysim.py` (platform-level 24-hour flows; see docs/METHODOLOGY.md).
* **Chronos-Bolt**: `pip install chronos-forecasting torch`, then
  `python scripts/run_experiment.py --with-chronos`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                                   # 31 tests
streamlit run app/streamlit_app.py          # demo (uses the trained models in artifacts/)

python scripts/run_experiment.py --quick    # ~5-10 min smoke run -> results_quick/
python scripts/run_experiment.py            # full run, ~2-2.5 h on a 2-core CPU -> results/
python scripts/run_experiment.py --no-arima --no-ablation   # full run without the two slowest parts
python scripts/check_realism.py --berka     # simulator vs real accounts (needs data/berka/trans.asc)
```

The full run caches every model's predictions in `results/cache/`, so re-running only redoes
what changed. To try the demo with your own data, export your bank statement as a CSV with columns
`date, amount` (positive = money in, negative = money out), at least ~4 months long.
`data/sample_statement.csv` shows the format.

## Repository layout

```
src/cashflow/        simulator, windows, models, irregular income, analysis, alerts,
                     conformal, metrics, plots, forecast API
src/cashflow/models  baselines (incl. ARIMA, ETS, Prophet), xgb.py (XGBoost), deep.py (LSTM/GRU/N-BEATS)
scripts/             run_experiment.py (main), run_berka.py, check_realism.py, run_paysim.py
app/                 streamlit_app.py (demo)
artifacts/           trained LSTM / GRU / N-BEATS / XGBoost + calibration data for the demo
results/             all tables (CSV) and figures behind this README
docs/                METHODOLOGY.md, FILES.md (every file explained), CHANGES.md, GITHUB_SETUP.md
tests/               unit tests + demo smoke test
```

A file-by-file description is in **[docs/FILES.md](docs/FILES.md)**, the full method in
**[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**, and what changed in this version in
**[docs/CHANGES.md](docs/CHANGES.md)**.

## Limitations

* Per-person results are on simulated data. The shifted world, the realism check and the Berka
  experiment reduce, but do not remove, the risk of only learning the simulator.
* Conformal guarantees assume exchangeable errors, which time series only approximately satisfy;
  coverage is therefore *measured* on later months, in a shifted world and on real accounts.
* Alert thresholds are sensible defaults, not tuned per person.
* The loss ablation used one training run per variant; the main deep models use 3.
* Prophet ran on 50 of 200 users (it is slow). Deep-model hyper-parameters were not tuned extensively.

## References

* Syntetos & Boylan, *The accuracy of intermittent demand estimates*, International Journal of Forecasting, 2005.
* Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016.
* Box, Jenkins, Reinsel & Ljung, *Time Series Analysis: Forecasting and Control*, 5th ed., 2015.
* Oreshkin et al., *N-BEATS: Neural basis expansion analysis for interpretable time series forecasting*, ICLR 2020.
* Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*, 2021.
* Lopez-Rojas et al., *PaySim: A financial mobile money simulator for fraud detection*, 2016.
* Ansari et al., *Chronos: Learning the Language of Time Series*, 2024.
* [MAPIE](https://github.com/scikit-learn-contrib/MAPIE), [Darts](https://unit8co.github.io/darts/), [Prophet](https://facebook.github.io/prophet/).


## Real bank-account experiment with Berka

Download `trans.asc` from the [PKDD99 file mirror](https://github.com/jlacko/berka-dataset)
into `data/berka/`. The [CTU repository](https://relational.fel.cvut.cz/dataset/Financial)
provides academic provenance. The optional `account.asc` file is unnecessary for this experiment.
Amounts are Czech koruna (CZK). These historical customers have unknown freelancer status.
The reused income and expense columns represent account credits and debits, including transfers.

```powershell
.\.venv\Scripts\python.exe scripts/run_berka.py --quick
.\.venv\Scripts\python.exe scripts/run_berka.py --users 200 --seeds 3 --epochs 25
```

For a fast baseline check, use `--models seasonal ridge --users 20`. Add `ets` to
`--models` to include the slower ETS baseline. Default models are mean, seasonal
average, Ridge, ARIMA, XGBoost, LSTM, GRU and N-BEATS. Quick mode uses at most 20 accounts, one seed
and two epochs, and retains the selected models.

The loader checks daily net transactions against candidate recorded closing balances,
independently of intraday row order. It preserves recorded balances, permits up to
1 CZK daily rounding discrepancy (`--balance-tolerance`), and excludes entire accounts
with larger discrepancies or an ambiguous opening day. Every account appears in
`reconciliation.csv`. Missing days inside observed histories have zero flows and the
previous balance. Histories end at each account's final observed transaction.

Calendar partitions end exclusively at 1997-01-01 (training), 1997-07-01 (validation),
1998-01-01 (calibration), and the day after the dataset's final date (test). Every
30-day target stays inside its partition. Inputs use the preceding 90 observed days.
Evaluation origins are 30 days apart. Only accounts with windows in all four
partitions are eligible, and account sampling is seeded. The same accounts occur
across partitions, so results measure forecasting later periods for known accounts.
Change dates with `--train-until`, `--val-until` and `--cal-until`.

Each execution creates a new UTC-stamped folder under `results/berka/` and a matching
folder under `artifacts/berka/`. Its manifest records settings, dataset SHA256,
package versions, account IDs, split dates, actual window ranges and completion
status. Failed runs retain an error and partial outputs. Models and calibration
are stored per seed, alongside per-seed metrics, uncertainty, shortfall risk,
user-level paired bootstrap comparisons and a CZK comparison figure. Summary
accuracy averages all seeds, with population seed standard deviation.

The Streamlit demo currently uses the original simulator models and INR labels.
Berka models and their CZK calibration are evaluated through this separate runner.
Raw Berka files are ignored by Git. Review generated results and model sizes before
staging files for a commit.


For a shorter Berka comparison on a CPU, use fewer accounts and seeds and sample
training origins weekly. This reduces training work and changes the experimental
settings, which the manifest records.

```powershell
.\.venv\Scripts\python.exe scripts/run_berka.py --users 50 --seeds 1 --epochs 10 --train-step 7
```

The runner prints preprocessing, model-fit and per-epoch progress by default.
Use `--verbose 1` for batch progress, or `--verbose 0` for silent epochs.
Ctrl+C marks the run as interrupted and retains completed model outputs.
A new invocation starts a fresh experiment.
