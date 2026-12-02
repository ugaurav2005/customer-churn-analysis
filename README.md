# Customer Churn Analysis & Retention Optimisation

**Predictive churn analytics for an Indian e-commerce business.** The project answers three connected
questions with one reproducible pipeline: **who will churn**, **why**, and **which retention actions pay
for themselves**.

> Sigmoid AI Scientist campus case study (mock assignment, synthetic data). Built as a decision-support
> system, not just a model: 30 charts, calibrated probabilities, SHAP reason codes, segment-level plays and
> a unit-economics business case.

---

## Headline results

| Metric | Result |
|---|---|
| Customers analysed | 5,000 (906 churned, **18.1%** churn rate) |
| Historical order value from churners | **Rs. 69.8 lakh** |
| Selected model | **Random Forest** (isotonic-calibrated) |
| Holdout ROC-AUC | **0.724** |
| Precision / recall at business threshold (0.12) | **0.270 / 0.751** |
| Expected cost per holdout customer | **Rs. 104** (lowest of three models) |
| Top 20% by risk | Captures **46%** of churners (2.3× random) |
| Segments | **4** actionable K-Means segments (silhouette 0.13) |
| Value-weighted top-20% campaign | **Rs. 44,530 net, 26% ROI** on the full base |
| Break-even retention uplift | **19.8%** at a Rs. 150 offer |

### The most important finding

Churn is **behavioural, not demographic**. Satisfaction, recency, delivery delays and support friction
carry nearly all the signal. A retention programme ranked by *risk alone* only breaks even, because a
Rs. 170 all-in offer costs about as much as the average 12-month contribution margin it protects.
Ranking by **expected value at risk** (churn probability × customer value) makes the same budget
profitable. That distinction — rank by risk to *find* churners, allocate budget by value to *save* them —
is the core recommendation.

---

## Table of contents

1. [Business problem](#business-problem)
2. [Dataset](#dataset)
3. [Repository structure](#repository-structure)
4. [Tools used](#tools-used)
5. [Workflow](#workflow)
6. [Model architecture](#model-architecture)
7. [EDA: what the data shows](#eda-what-the-data-shows)
8. [Customer segmentation](#customer-segmentation)
9. [Modelling and evaluation](#modelling-and-evaluation)
10. [Explainability](#explainability)
11. [Business recommendations and impact](#business-recommendations-and-impact)
12. [Streamlit app](#streamlit-app)
13. [How to run](#how-to-run)
14. [Limitations](#limitations)
15. [Deliverables](#deliverables)

---

## Business problem

A leading Indian e-commerce company is losing customers after their first few purchases while
acquisition spend keeps rising. Management suspects satisfaction, delivery delays, purchasing behaviour,
pricing and support experiences all play a role. The task:

* analyse historical customer data to identify churn drivers,
* predict individual churn risk,
* segment customers and identify high-risk / high-value groups,
* recommend retention actions, and
* estimate the financial impact of intervention.

**Target:** `Churn` — 1 = churned, 0 = retained. **Constraint:** 80:20 split, `random_state = 42`, no
target leakage, no valid rows removed.

---

## Dataset

`sigmoid_ecommerce_churn_practice.csv` — 5,000 synthetic customer records, 14 columns. The supplied
file is a **pipe-delimited Markdown table**; `src/data_prep.py` detects and parses both that format and a
normal CSV. A comma-separated copy is kept at `data/raw/ecommerce_customers.csv`.

| Field | Type | Role |
|---|---|---|
| Customer_ID | ID | identifier only (never a feature) |
| Age | numeric | control |
| Gender | categorical | control |
| City | categorical | control |
| Tenure_Months | numeric | relationship length |
| Total_Orders | numeric | purchase frequency |
| Avg_Order_Value | numeric (Rs.) | monetary value |
| Days_Since_Last_Order | numeric | recency |
| Discount_Usage_Pct | numeric (%) | promotion dependence |
| Website_Visits_Per_Month | numeric | engagement |
| Customer_Support_Calls | numeric | service friction |
| Avg_Delivery_Delay_Days | numeric | service quality |
| Satisfaction_Score | ordinal 1–5 | stated satisfaction |
| **Churn** | binary | **target** |

**Data quality:** 0 missing values, 0 duplicate rows, 0 duplicate IDs, 0 out-of-range values.
452 IQR-flagged outliers are **retained** — they are legitimate VIP, long-delay and heavy-discount
customers. Removing them would delete the customers the business most needs to understand.

---

## Repository structure

```
customer-churn-analysis/
├── app.py                          # Streamlit decision-support app
├── README.md
├── requirements.txt                # runtime (app + pipeline)
├── requirements-dev.txt            # notebook + report/deck generation
├── .streamlit/config.toml          # professional theme
├── data/
│   ├── raw/                        # original pipe table + normalised CSV
│   └── processed/                  # cleaned dataset, train/test, segments
├── notebooks/
│   └── customer_churn_analysis.ipynb   # executed end-to-end, with outputs
├── src/
│   ├── config.py                   # paths, seed, business assumptions
│   ├── data_prep.py                # loading, cleaning, validation, features, split
│   ├── eda.py                      # 12 EDA charts + summary JSON
│   ├── segmentation.py             # K-Means + diagnostics + profiles
│   ├── modeling.py                 # LR / RF / XGBoost, calibration, thresholds
│   ├── explainability.py           # SHAP global + individual reason codes
│   ├── economics.py                # CLV and campaign-cost helpers
│   ├── scoring.py                  # shared calibrated scoring
│   ├── business_impact.py          # value at risk, scenarios, segment actions
│   ├── report_pdf.py               # 20-page PDF report
│   ├── presentation.py             # 10-slide PPTX
│   ├── make_notebook.py            # notebook builder
│   └── run_pipeline.py             # one-command orchestration
├── artifacts/
│   ├── models/churn_model.joblib   # pipeline + calibrator + threshold
│   ├── metrics.json                # all model metrics
│   ├── scored_customers.csv        # per-customer calibrated risk
│   ├── segment_actions.csv         # value at risk + recommended action
│   ├── business_impact.json        # scenarios, sensitivity, assumptions
│   └── *.json / *.csv              # EDA, SHAP, preprocessing, outliers
└── reports/
    ├── Customer_Churn_Case_Study_Report.pdf        # 20 pages
    ├── Customer_Churn_Case_Study_Presentation.pptx # 10 slides
    └── figures/                                    # 30 PNG charts
```

---

## Tools used

| Layer | Tools |
|---|---|
| Language | Python 3.13 |
| Data | pandas 2.3, NumPy 2.3 |
| Visualisation | Matplotlib 3.10, Seaborn 0.13 |
| Modelling | scikit-learn 1.7 (Logistic Regression, Random Forest, K-Means, calibration, CV), XGBoost 3.4 |
| Explainability | SHAP 0.54 (TreeExplainer, beeswarm, waterfall, mean-absolute importance) |
| Persistence | joblib (compressed model bundle) |
| App | Streamlit 1.51 |
| Analysis | Jupyter / nbformat / nbconvert |
| Deliverables | python-pptx (deck), ReportLab (PDF) |
| Version control | Git + GitHub |

No deep-learning framework is used: with 20 features and 5,000 rows, tree ensembles are the right
bias-variance trade-off and remain explainable.

---

## Workflow

```
Raw extract
   │
   ├─ 1. Load & clean ......... parse pipe table, normalise categories, coerce types,
   │                            validate domains, deduplicate, keep valid outliers
   ├─ 2. Engineer ............. 8 behavioural ratios/flags (frequency, recency ratio,
   │                            revenue-to-date, friction intensity, service flags)
   ├─ 3. Split ................ 80:20 stratified, seed 42
   ├─ 4. EDA ................. churn rate, satisfaction, tenure, recency, delay,
   │                            support, discount, city/gender, correlations, driver lift
   ├─ 5. Segment .............. K-Means (k=3..6 by silhouette), profile value & risk
   ├─ 6. Model ................ Logistic Regression baseline, Random Forest, XGBoost
   │                            (5-fold tuning on train only, preprocessing inside folds)
   ├─ 7. Calibrate ............ isotonic regression on out-of-fold predictions
   ├─ 8. Operate .............. threshold tuned on OOF expected business cost
   ├─ 9. Explain .............. permutation importance + SHAP global/local reason codes
   └─ 10. Monetise ............ value at risk, campaign scenarios, sensitivity, segment plays
```

Every stage writes an artifact; `python -m src.run_pipeline` rebuilds all of them.

---

## Model architecture

```
                         ┌──────────────────────────────┐
  Raw customer record →  │ Cleaning + validation        │
                         └──────────────┬───────────────┘
                                        ↓
                         ┌──────────────────────────────┐
                         │ Feature engineering (8)      │
                         └──────────────┬───────────────┘
                                        ↓
                ┌───────────────────────┴───────────────────────┐
                ↓                                               ↓
   ┌──────────────────────────┐                    ┌──────────────────────────┐
   │ ColumnTransformer        │                    │ K-Means segmentation     │
   │ • median impute + scale  │                    │ (unsupervised, 9 features)│
   │ • mode impute + one-hot  │                    └──────────────┬───────────┘
   └────────────┬─────────────┘                                   │
                ↓                                                 │
   ┌──────────────────────────┐                                   │
   │ Estimator                │  Logistic Regression              │
   │                          │  Random Forest  ← selected        │
   │                          │  XGBoost                          │
   └────────────┬─────────────┘                                   │
                ↓                                                 │
   ┌──────────────────────────┐                                   │
   │ Isotonic calibration     │  fitted on out-of-fold predictions│
   └────────────┬─────────────┘                                   │
                ↓                                                 │
   ┌──────────────────────────┐                                   │
   │ Business-cost threshold  │  FN = 12-month contribution value │
   │ (0.12)                   │  FP = offer + contact (Rs. 170)   │
   └────────────┬─────────────┘                                   │
                ↓                                                 ↓
   ┌──────────────────────────────────────────────────────────────────────┐
   │ Score + reason codes + segment + value at risk → Streamlit / CRM /   │
   │ nightly batch                                                        │
   └──────────────────────────────────────────────────────────────────────┘
```

**Why this architecture**

* **Single fitted bundle.** The exported `joblib` contains the preprocessing pipeline, the estimator,
  the isotonic calibrator and the decision threshold, so training and scoring cannot drift apart.
* **No leakage.** Imputation and scaling live inside the pipeline and are fitted inside every CV fold;
  the test set is untouched for fitting, tuning and threshold selection.
* **Calibration is part of the model.** Class weighting and tree averaging distort probability levels.
  Since the business case multiplies probabilities by money, calibrated probabilities are mandatory.
* **Threshold is a business decision, not a default.** The cost-optimal cut-off is learned on
  out-of-fold predictions and shipped with the model.

---

## EDA: what the data shows

| Finding | Evidence |
|---|---|
| Satisfaction is the strongest signal | 53% churn at 1 star → 41% at 2 → 22% at 3 → 14% at 4 → 6% at 5 |
| Recency is the earliest warning | 90+ days inactive: **41.5%** churn vs 15.5% for active customers (+26 pp) |
| Onboarding is the risk window | ≤12 months tenure: **25.3%** churn vs 16.4% later |
| Delivery delays compound risk | ≤1 day: 13.3% → 3–5 days: 22.3% → 5+ days: **30.7%** |
| Support friction | 0 calls: 12.5% → 3 calls: 30.4% → 5+ calls: ~48% |
| Demographics do not explain churn | City range 17.0–19.4%; gender gap 0.3 pp |
| Discounts do not buy loyalty | 40–50% discount users churn at 21.2% vs 16.2% at 0–10% |

![Churn by satisfaction](reports/figures/03_churn_by_satisfaction.png)
![Churn by recency](reports/figures/05_churn_by_recency.png)
![Driver lift](reports/figures/12_churn_driver_lift.png)

All 30 charts are in `reports/figures/`; the notebook shows them in context.

---

## Customer segmentation

K-Means on nine standardised behavioural and value features (tenure, orders, AOV, recency, discount,
visits, support calls, delivery delay, satisfaction). The target is excluded. **k = 4** was selected by
silhouette within the actionable range 3–6 (the global k=2 optimum merely splits engaged vs disengaged).

| Segment | Customers | Churn | Lifetime revenue | Risk | Value |
|---|---:|---:|---:|---|---|
| Flight-risk core | 688 | 32.4% | Rs. 8,580 | High | Medium |
| VIP at risk | 898 | 25.4% | Rs. 8,990 | High | High |
| Cost-sensitive occasional | 1,772 | 17.1% | Rs. 4,466 | Medium | Low |
| Loyal VIPs | 1,642 | 9.3% | Rs. 13,887 | Low | High |

Silhouette is 0.13: the segments are soft behavioural groupings, useful as decision aids rather than
natural tribes. Each segment maps to a different economic play — protect VIPs with service, automate
low-value re-engagement, reserve human outreach for high-value at-risk customers.

![Segment value-risk map](reports/figures/17_segment_value_risk_map.png)

---

## Modelling and evaluation

### Setup

* 80:20 stratified split: 4,000 train / 1,000 test (`random_state=42`).
* 5-fold stratified cross-validation on the training set only.
* Logistic Regression baseline; Random Forest and XGBoost tuned with randomized search.
* Isotonic calibration on out-of-fold predictions.
* Two thresholds per model: F1-optimal and business-cost-optimal, both chosen on out-of-fold data.

### Results at each model's business-optimal threshold

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold | Cost / customer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.745 | 0.587 | 0.270 | 0.751 | **0.397** | 0.724 | 0.417 | 0.12 | **Rs. 104** |
| XGBoost | 0.743 | 0.522 | 0.247 | 0.801 | 0.378 | 0.722 | 0.391 | 0.10 | Rs. 110 |
| Logistic Regression | 0.754 | 0.516 | 0.245 | 0.807 | 0.376 | 0.744 | 0.419 | 0.10 | Rs. 115 |

### Why Random Forest, even though Logistic Regression has a slightly higher ROC-AUC?

The selection metric is **expected cost per customer**, not AUC and definitely not accuracy:

```
expected cost = Σ contribution value of missed churners
              + Rs. 170 × number of customers flagged unnecessarily
```

A missed churner costs ~Rs. 1,302 of 12-month contribution margin; a false alarm costs Rs. 170. Missing
a churner is ~7.7× more expensive, so the optimal threshold sits well below 0.5. The Random Forest has
the lowest holdout cost (Rs. 104 vs Rs. 110 / Rs. 115) and a better precision-recall balance at that
operating point. Logistic Regression ranks marginally better overall but flags ~18% more customers for
a similar recall, which raises campaign cost. XGBoost is competitive but does not beat the forest on
this data size.

**Accuracy is deliberately not used for selection.** With an 18% churn rate, predicting “nobody churns”
scores 82% accuracy while catching zero churners.

### Threshold behaviour (selected model)

| Operating point | Precision | Recall | F1 | Flagged | Cost / customer |
|---|---:|---:|---:|---:|---:|
| 0.50 (default) | 0.587 | 0.243 | 0.344 | 75 | Rs. 158 |
| F1-optimal (0.19) | 0.333 | 0.580 | 0.423 | 315 | Rs. 113 |
| **Business-optimal (0.12)** | **0.270** | **0.751** | **0.397** | **504** | **Rs. 104** |

![ROC curves](reports/figures/19_roc_curves.png)
![Threshold trade-off](reports/figures/22_threshold_tradeoff.png)

### Evaluation metrics used

| Metric | Why it matters here |
|---|---|
| ROC-AUC | Threshold-free ranking quality; tie-breaker between models |
| PR-AUC | Honest under 18% class imbalance |
| Precision | Cost of wasted offers |
| Recall | Share of churners caught — the main source of value |
| F1 | Balanced summary, reported but not the selection metric |
| Confusion matrix | Shows the actual TP/FP/FN/TN economics |
| Expected cost / customer | **Primary selection metric** |
| Calibration curve | Confirms probabilities can be multiplied by money |

---

## Explainability

* **Permutation importance** on held-out data: satisfaction, recency ratio, days since last order,
  delivery delay and low-satisfaction flag dominate.
* **SHAP TreeExplainer**: global beeswarm and bar charts plus a local waterfall for individual customers.
* **Reason codes** for the app and CRM: raw feature values with signed impact, translated into a
  business sentence (e.g. “satisfaction 2, 118 days since last order and a 4-day delay push this
  customer to 86% risk”).

SHAP explains the *model*, not the world. Correlated features share credit, and the analysis is explicit
that these are associations, not causal effects.

![SHAP global importance](reports/figures/26_shap_global_bar.png)
![SHAP waterfall](reports/figures/27_shap_individual_waterfall.png)

---

## Business recommendations and impact

### Recommendations, each tied to a finding

| # | Recommendation | Evidence |
|---|---|---|
| 1 | First-90-days onboarding programme | ≤12 months tenure churns at 25.3% vs 16.4% later |
| 2 | 24-hour service recovery for dissatisfied customers | Satisfaction ≤2 churns at 41–53% |
| 3 | Delivery SLA with proactive credits | Delay ≥3 days adds ~16 pp churn |
| 4 | Support-call triage / first-contact resolution | 3+ calls roughly doubles churn |
| 5 | Human outreach for VIP-at-risk customers | 898 customers, 25% churn, high lifetime value |
| 6 | Replace blanket discounts with targeted offers | 40%+ discount users churn slightly more |
| 7 | 90-day inactivity reactivation | Recency >90 days churns at 41.5% |

### Assumptions

| Parameter | Value |
|---|---|
| Contribution margin | 30% of order revenue |
| Horizon | 12 months |
| Average 12-month customer value | Rs. 1,302 |
| Offer cost | Rs. 150 |
| Contact cost | Rs. 20 |
| Total cost per target | Rs. 170 |
| Assumed retention uplift | 25% |
| Estimation base | 1,000 held-out customers, scaled to 5,000 |

### Campaign scenarios (holdout, 1,000 customers)

| Scenario | Targeted | Net benefit | ROI |
|---|---:|---:|---:|
| All customers above threshold | 504 | **−Rs. 28,509** | −33% |
| Top 20% by churn risk | 200 | −Rs. 665 | −2% |
| **Top 20% by expected value at risk** | **200** | **+Rs. 8,906** | **+26%** |
| Churn probability ≥ 0.50 | 75 | +Rs. 3,947 | +31% |
| Random 20% (status quo) | 200 | −Rs. 22,221 | −65% |

**Scaled to the full 5,000-customer base:** the value-weighted top-20% programme targets 1,000
customers, protects Rs. 2.15 lakh of contribution value, costs Rs. 1.70 lakh and returns **Rs. 44,530
net (26% ROI)**. Random targeting of the same size loses Rs. 1.11 lakh.

**Break-even uplift is 19.8%** at a Rs. 150 offer. The sensitivity analysis covers 15%–35% uplift and
Rs. 100–Rs. 250 offers; the programme turns positive around the 20% uplift mark. That is why the
recommendation includes a randomised holdout: the next business case should use measured uplift, not an
assumption.

![Cumulative gains](reports/figures/28_cumulative_gains.png)
![Sensitivity](reports/figures/29_sensitivity_heatmap.png)

---

## Streamlit app

The app is a decision-support tool, not a model demo. Eight tabs:

1. **Executive summary** — KPIs, top drivers, three funded moves
2. **Exploratory analysis** — all 12 charts with business captions and segment tables
3. **Segments** — profiles, value-risk map and segment-specific actions
4. **Model performance** — comparison table, ROC/PR, confusion matrices, live threshold slider
5. **Score a customer** — form → calibrated risk, risk band, 12-month value, action
6. **Explainability** — SHAP drivers and individual reason codes
7. **Business impact** — assumptions, scenario table, gains, sensitivity, segment value at risk
8. **Data & method** — preprocessing log, cleaned data preview, CSV/PDF downloads

### Deploy on Streamlit Community Cloud (one click)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Open the one-click deploy link:
   `https://share.streamlit.io/deploy?repository=https://github.com/ugaurav2005/customer-churn-analysis&branch=main&mainModule=app.py`
3. Keep **main branch**, main file `app.py`, then click **Deploy**.

No secrets or external services are required; the app reads the committed artifacts. If artifacts are
missing, it rebuilds them once on first launch.

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## How to run

```bash
# 1. Install
pip install -r requirements.txt
pip install -r requirements-dev.txt   # notebook + PDF/PPT generation

# 2. Rebuild every artifact (cleaning → EDA → segments → models → SHAP → business case)
python -m src.run_pipeline

# 3. Optional: regenerate deliverables
python -m src.make_notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/customer_churn_analysis.ipynb
python -m src.report_pdf
python -m src.presentation

# 4. Launch the app
streamlit run app.py
```

The pipeline is deterministic (`random_state=42`) and takes roughly 5–7 minutes on a laptop.

---

## Limitations

* **Synthetic data** — relationships are realistic but not a production distribution; re-validate before
  financial commitments.
* **Correlation is not causation** — uplift is assumed, not measured. A randomised holdout is the next step.
* **Snapshot, not a timeline** — no seasonality or event sequence; a survival model on transaction logs
  is the natural extension.
* **Calibration drift** — re-fit the calibrator and cost threshold quarterly, and monitor feature drift.
* **Fairness** — age, gender and city are not material drivers, but monitor group-level error rates before
  customer-facing use.
* **Feedback loops** — retention offers change future behaviour, so the next training set is not the
  untreated population.

---

## Deliverables

| Deliverable | Location |
|---|---|
| Executed notebook with outputs | `notebooks/customer_churn_analysis.ipynb` |
| Cleaned & processed dataset | `data/processed/customers_clean.csv` |
| Train/test splits | `data/processed/train.csv`, `test.csv` |
| Trained model bundle | `artifacts/models/churn_model.joblib` |
| Metrics & comparison | `artifacts/metrics.json`, `model_comparison.csv` |
| Scored customers | `artifacts/scored_customers.csv` |
| Segment actions | `artifacts/segment_actions.csv` |
| EDA, segmentation & SHAP charts | `reports/figures/` (30 PNGs) |
| Detailed report (20 pages) | `reports/Customer_Churn_Case_Study_Report.pdf` |
| Presentation (10 slides) | `reports/Customer_Churn_Case_Study_Presentation.pptx` |
| Streamlit app | `app.py` |

---

*Built with Python, scikit-learn, XGBoost, SHAP and Streamlit. The dataset is synthetic and this analysis
is for assessment practice, not a production credit, pricing or eligibility decision.*
