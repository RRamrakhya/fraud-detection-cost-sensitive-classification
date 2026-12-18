# Fraud Detection: Leak-Safe Features, Time-Based Evaluation, Cost-Based Thresholds

A compact machine-learning project that does the **production-critical parts** of a fraud model correctly: features that only use the past, a chronological train/validation/test split, honest metrics for a 1% problem, and an alert threshold chosen by **money**, not by 0.5.

[![CI](https://github.com/RRamrakhya/fraud-detection-cost-sensitive-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/RRamrakhya/fraud-detection-cost-sensitive-classification/actions/workflows/ci.yml)

**Author:** Kareena Ramrakhya · [github.com/RRamrakhya](https://github.com/RRamrakhya)

## The production problem

Fraud is rare (about 1% of transactions here), so most of the usual ML habits fail:

* **Accuracy is meaningless.** Always predicting "legitimate" scores 99%.
* **Random train/test splits leak the future.** Fraud comes in bursts on compromised cards; a random split puts part of a burst in training and part in test, and the model looks brilliant offline and disappoints in production.
* **Features computed over the whole dataset leak labels.** "This card's fraud rate" computed with later rows is a copy of the answer.
* **0.5 is not a business decision.** Missing a fraud costs its amount; flagging a transaction costs an analyst's time. The threshold should minimise total cost.

## What is in here

```
fraud/generate.py   synthetic transactions: legit behaviour + three fraud styles (card testing, cash-out, travel-like)
fraud/features.py   leak-safe features (only strictly earlier rows of the same card) + chronological split
fraud/modeling.py   models, PR-AUC, recall/precision at a review budget, cost function, cost-optimal threshold, calibration table
fraud/demo.py       the full experiment; writes reports/metrics.json and reports/figures/*.png
```

### Leak-safe features

Computed per card, using only transactions with a **strictly earlier timestamp**:
`txn_count_1h`, `txn_count_24h`, `amount_sum_24h`, `secs_since_prev`, `amount_vs_card_mean` (this amount relative to the card's own history), `new_category_for_card`, `distinct_countries_24h`, plus raw `amount`, `hour`, `is_online`, `country_mismatch`, `category`.

`tests/test_fraud.py` **proves** the leak-safety instead of asserting it: it rewrites every transaction after a cut-off date (amounts ×50, different country and category) and checks that every feature of every earlier transaction is unchanged. It also checks the features against hand-computed values, including the same-timestamp edge case.

### Evaluation design

* **Chronological split**: first 70% of time for training, next 15% for validation (threshold selection), last 15% for testing. The model is always tested on a period after everything it saw.
* **Four models**: logistic regression and gradient boosting, each with and without the velocity features, to show what each ingredient contributes.
* **Metrics**: PR-AUC (average precision), ROC-AUC, and **recall/precision at 1% of transactions flagged** (an analyst review budget).
* **Cost-based threshold**: cost = (amount of every missed fraud) + ($5 × every flagged transaction), minimised on the **validation** period and then applied **once** to the test period.

## Architecture

```mermaid
flowchart LR
  TX["Synthetic card transactions<br/>90 days, ~1% fraud"] --> FEAT["leak-safe features<br/>only past data per card"]
  FEAT --> SPLIT["time split<br/>70% train / 15% validation / 15% test"]
  SPLIT --> MODEL["Logistic regression and<br/>gradient boosting"]
  MODEL --> CAL["calibration check"]
  MODEL --> THR["choose threshold on validation<br/>minimise expected cost"]
  THR --> TEST["evaluate once on test<br/>recall at flag rate, PR-AUC, cost"]
  TEST --> REP["reports/metrics.json + figures"]
```

The diagram above is Mermaid, which GitHub renders directly. The same diagram is exported as an image at `docs/architecture.png` (source: `docs/architecture.mmd`).

![Architecture diagram](docs/architecture.png)

### How this maps to Azure, Snowflake, Databricks and SQL Server

| Step | Where it runs in an Azure / Databricks stack |
|---|---|
| Feature computation from transaction history | Databricks notebook over Delta tables (window functions per card); in production, a feature table refreshed by a Databricks Workflow |
| Training and tuning | Databricks with MLflow tracking, or Azure Machine Learning |
| Threshold chosen by cost | A config value stored with the registered model, reviewed with the business |
| Scoring | Batch scoring job writing a Delta table, or an online endpoint |
| Monitoring | See the sibling repo `model-drift-monitoring-psi` |
| Reporting | Flagged-transaction and precision/recall tiles in Power BI |

Reference mapping only; this repo trains scikit-learn models locally on synthetic data.

## Data

Fully **synthetic** (seeded generator): about 137,000 transactions on about 6,000 cards over 90 days with about 1% fraud. Fraud is injected as bursts on "compromised" cards in three styles, 35% of fraud transactions are disguised to look ordinary, and legitimate data deliberately contains night-time purchases, occasional large purchases and shopping sprees that *look* like bursts, so no single column gives the answer away. No real cardholder data is used.

Real-world datasets to try with the same pipeline (not redistributed here): the ULB credit-card fraud dataset (Kaggle, anonymised PCA features, only 2 days, so velocity features need a card id it does not have) and the IEEE-CIS fraud dataset. This repo uses a generator so that it is self-contained and the features can be card-level.

## Real output

Unedited output of `python -m fraud.demo` (also in `docs/demo_output.txt`; runtime is about 20 seconds):

```text
Transactions: 136,763 on 5,956 cards over 90 days; fraud rate 1.05% (1,440 fraud txns)
Chronological split  train 95,734 (0.98% fraud) | validation 20,514 (1.41%) | test 20,515 (1.03%)
Naive 'always legit' accuracy on test: 98.97%  <- why accuracy is useless here; we use PR-AUC and money

== 1. Model comparison on the TEST period (trained on the past only)
  model                               PR-AUC  ROC-AUC  recall@1%  precision@1%
  Logistic regression, raw columns     0.407    0.918      47.4%         48.8%
  Logistic regression + velocity feats   0.742    0.972      69.7%         71.7%
  Gradient boosting, raw columns       0.729    0.989      64.0%         65.9%
  Gradient boosting + velocity feats   0.901    0.997      81.0%         83.4%
  (random scoring has PR-AUC = fraud rate = 0.010)

== 2. Pick the alert threshold by MONEY, on the validation period
  assumptions: a missed fraud costs its amount; every flagged transaction costs $5 of analyst time
  chosen threshold (validation) = 0.0102
  policy on TEST                             flagged  fraud caught  total cost $  saved vs nothing
  flag nothing                                     0        0/211         25,808              0.0%
  flag everything                             20,515      211/211        102,575           -297.5%
  default threshold 0.5                          175      157/211         12,179             52.8%
  cost-optimal threshold (from validation)       551      200/211          4,321             83.3%
  at the chosen threshold: 2.69% of transactions flagged, precision 36.3%, recall 94.8%

== 3. Calibration of the boosted model's probabilities on TEST (are scores real probabilities?)
  score_bin     n  mean_predicted  observed_rate
  0.00-0.01 19962          0.0002         0.0006
  0.01-0.05   223          0.0236         0.0404
  0.05-0.20   105          0.0968         0.1333
  0.20-0.50    50          0.3536         0.4000
  0.50-0.80    24          0.6644         0.4167
  0.80-1.00   151          0.9699         0.9735

== 4. What the model uses (permutation importance on validation, drop in PR-AUC)
  amount                      0.0871
  is_online                   0.0796
  hour                        0.0461
  secs_since_prev             0.0426
  amount_sum_24h              0.0369
  country_mismatch            0.0325

== 5. Leakage check: same model, one extra feature computed from ALL labels (do NOT do this)
  honest features, same kind of model     : test PR-AUC 0.901
  + label-derived 'card fraud rate'       : test PR-AUC 0.957  <- leakage, not skill; it would collapse in production

Saved reports/metrics.json and figures. Total runtime 15s
```

### Reading the output

* **Section 1**: PR-AUC rises from **0.41** (logistic regression, raw columns) to **0.90** (gradient boosting + velocity features); random scoring would give 0.01. Both ingredients matter: velocity features lift the linear model from 0.41 to 0.74, and the non-linear model lifts raw features from 0.41 to 0.73. Together they reach 0.90. At a 1% review budget the best model catches **81% of fraud with 83% of the queue being real fraud**.
* **Section 2, money**: on the test period, flagging nothing costs about $25.8k, flagging everything about $102.6k (`-297%`), the default 0.5 threshold about $12.2k, and the **validation-chosen threshold about $4.3k, a 83% saving versus doing nothing**. It flags more transactions than 0.5 (551 vs 175) and catches 200 of 211 frauds because a missed fraud is much more expensive than a review.
* **Section 3, calibration**: scores in the low bins are close to observed rates, but the 0.5 to 0.8 bin is over-confident (predicted 0.66, observed 0.42). Probabilities from boosted trees are rankings first; if you need true probabilities (for expected-loss math), calibrate (isotonic or Platt) on validation data.
* **Section 5, leakage**: adding one label-derived feature ("card fraud rate over all time") lifts the *same* model's test PR-AUC from 0.90 to 0.96. That jump is not skill: the feature contains the answer, and it would not exist at prediction time.

Figures are in `reports/figures/` (`precision_recall.png`, `cost_vs_threshold.png`); numbers are in `reports/metrics.json`.

![Precision-recall curves](reports/figures/precision_recall.png)
![Cost vs threshold](reports/figures/cost_vs_threshold.png)

## Design decisions and trade-offs

* **Time split > random split**, always, for anything with temporal dependence. The price is a smaller, more recent test set and noisier estimates (validation and test fraud rates differ: 1.41% vs 1.03%).
* **Threshold on validation, report on test.** Tuning on the test set would overstate the saving.
* **Costs are assumptions, written down.** $5 per review and "missed fraud costs the transaction amount" are explicit parameters (`review_cost`, `fn_loss_share`); change them and the best threshold moves. In reality chargeback fees, customer friction and fraud-ring follow-ups also matter.
* **No class weights or resampling.** The cost-based threshold already handles imbalance, and unweighted training keeps the probabilities more meaningful.
* **Gradient boosting** (`HistGradientBoostingClassifier`) because it handles mixed scales and non-linear interactions without much tuning and trains in seconds here.

## Limitations

* The synthetic fraud patterns are simpler than real adversaries, who adapt to whatever you deploy. Scores on real data will be lower, and the monitoring repo in this series (`model-drift-monitoring-psi`) addresses that.
* Features are computed in batch with NumPy; a production system computes the same velocity features **online** from a low-latency store and must guarantee they match the offline ones (training/serving skew).
* No explainability or fairness analysis; regulated deployments need both.

## Tests

`python -m pytest -q` runs 8 tests: deterministic generator, hand-checked feature values, **the future-perturbation leak test**, chronological and disjoint splits, a model that beats random by a wide margin and benefits from the features, exact cost arithmetic, threshold optimality, review-budget recall, and calibration bins.

## Run it yourself

Requires Python 3.12 or newer (CI uses 3.12). Everything runs locally and offline; no accounts, keys or downloads are needed.

```bash
git clone https://github.com/RRamrakhya/fraud-detection-cost-sensitive-classification.git
cd fraud-detection-cost-sensitive-classification
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 8 tests
python -m fraud.demo
```

## Project layout

```text
fraud-detection-cost-sensitive-classification/
├── .github/
│   └── workflows/
│       └── ci.yml
├── docs/
│   ├── architecture.mmd
│   ├── architecture.png
│   └── demo_output.txt
├── fraud/
│   ├── __init__.py
│   ├── demo.py
│   ├── features.py
│   ├── generate.py
│   └── modeling.py
├── reports/
│   ├── figures/
│   │   ├── cost_vs_threshold.png
│   │   └── precision_recall.png
│   └── metrics.json
├── tests/
│   └── test_fraud.py
├── .gitignore
├── README.md
└── requirements.txt
```

A GitHub Actions workflow (`.github/workflows/ci.yml`) installs the pinned requirements, runs the tests and the demo on every push.

