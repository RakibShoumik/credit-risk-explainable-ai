# Credit Risk Prediction with Explainable AI

[![tests](https://github.com/RakibShoumik/credit-risk-explainable-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/RakibShoumik/credit-risk-explainable-ai/actions/workflows/tests.yml)

> **Personal portfolio project** by Syed Rakibul Hasan, started November 2026.
> It is not client work or paid work. It uses only a free, public dataset.
> Code written with help from an AI coding assistant (Claude); every analysis step is explained in the notebooks.

Predicting which credit card customers will miss their next payment, comparing three machine learning
models, and using **SHAP (SHapley Additive exPlanations)** to show *why* the model scores each customer
the way it does.

---

## 1. Problem

A bank wants to know, one month ahead, which credit card customers are likely to **default** (miss their
next payment), so it can contact them early, adjust credit limits or offer a payment plan.

A risk score alone is not enough. Credit teams, auditors and regulators need to know **why** a customer
was flagged. So this project answers two questions:

1. **How well can we predict default?** (three models compared)
2. **What drives each prediction?** (SHAP explanations, globally and for single customers)

## 2. Data

| | |
|---|---|
| **Dataset** | [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI Machine Learning Repository |
| **Size** | 30,000 customers × 23 features, one row per customer |
| **Period** | April–September 2005, a bank in Taiwan |
| **Target** | `default payment next month` (1 = defaulted) — 22.1% of customers |
| **Licence** | Creative Commons Attribution 4.0 (CC BY 4.0) |
| **Citation** | Yeh, I. C. & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480. |

Features: credit limit, education, marital status, age, repayment status for the last 6 months
(`PAY_1`–`PAY_6`), bill amounts (`BILL_AMT1`–`6`) and payment amounts (`PAY_AMT1`–`6`).

## 3. Method

| Step | What was done | Notebook |
|---|---|---|
| Data cleaning | Checked missing values and duplicates; merged undocumented category codes into "other"; renamed `PAY_0` to `PAY_1` | [01](notebooks/01_data_cleaning_and_eda.ipynb) |
| Feature engineering | Added average credit utilisation, payment ratio, number of late months, and longest delay | [01](notebooks/01_data_cleaning_and_eda.ipynb) |
| Hypothesis testing | Chi-square tests (with Cramér's V) and Mann-Whitney U tests (with rank-biserial r) | [01](notebooks/01_data_cleaning_and_eda.ipynb) |
| Modelling | Logistic regression, random forest and XGBoost; 80/20 stratified split; 5-fold cross-validation; class weighting for the 22% minority class | [02](notebooks/02_model_training_and_evaluation.ipynb) |
| Evaluation | ROC AUC, precision-recall AUC, precision, recall, F1, confusion matrix, threshold trade-off, Brier score | [02](notebooks/02_model_training_and_evaluation.ipynb) |
| Explainability | SHAP TreeExplainer: global importance, beeswarm, dependence plot, single-customer waterfalls; cross-check against logistic regression coefficients | [03](notebooks/03_explainability_shap.ipynb) |
| Model-risk checks | Gini and KS, gains table, hyperparameter tuning, probability calibration, cost-based threshold, fairness check by sex and age, plain-language reason codes | [04](notebooks/04_model_risk_checks.ipynb) |
| Testing | Unit tests for the cleaning and feature code, run automatically on GitHub for every change | [tests](tests/test_features.py) |

**Fairness choice:** `SEX` is excluded from the model, because gender should not drive a lending decision.

## 4. Results

### Model comparison (test set of 6,000 customers)

| Model | CV ROC AUC | Test ROC AUC | Test PR AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.763 | 0.752 | 0.502 | 0.436 | 0.601 | 0.506 |
| Random forest | 0.783 | 0.774 | **0.556** | **0.522** | 0.561 | **0.541** |
| **XGBoost** | **0.783** | **0.776** | 0.553 | 0.457 | **0.630** | 0.529 |

*Precision, recall and F1 use a 0.5 threshold. The PR AUC baseline (random guessing) is 0.22.*

XGBoost and random forest perform almost equally well and both beat logistic regression. XGBoost was
chosen for the explanations because it has the best ROC AUC and the highest recall (it catches 63% of
defaulters at the default threshold).

![ROC and precision-recall curves](figures/02_roc_and_pr_curves.png)

### Choosing the threshold is a business decision

| Threshold | Customers flagged | Precision | Recall |
|---|---|---|---|
| 0.3 | 61% | 0.31 | 0.86 |
| 0.4 | 43% | 0.38 | 0.73 |
| 0.5 | 31% | 0.46 | 0.63 |
| 0.6 | 23% | 0.53 | 0.54 |
| 0.7 | 15% | 0.62 | 0.43 |

A bank that wants to catch most defaulters would use a low threshold and accept more false alarms;
a bank with a small collections team would use a higher one.

### What drives default risk (SHAP)

![SHAP beeswarm](figures/03_shap_beeswarm.png)

![Why one customer was rated high risk](figures/03_shap_waterfall_high_risk.png)

### Key findings

1. **Payment behaviour dominates.** The three strongest drivers are the number of late months,
   the longest delay, and the latest repayment status. Customers who are already 2+ months late
   default about **70%** of the time, against 13–17% for customers who are not late.
   ![Default rate by repayment status](figures/01_default_rate_by_repayment_status.png)
2. **Higher credit limits and larger recent payments lower the risk.** Defaulters have clearly lower
   credit limits (Mann-Whitney U, p < 0.001, rank-biserial r = −0.24).
3. **Demographics matter very little.** Education and marital status are statistically significant
   but very weak (Cramér's V below 0.08); age shows no significant difference (p = 0.37).
4. **The transparent and the complex model agree.** The largest logistic regression coefficients
   point to the same drivers as XGBoost's SHAP values, which increases trust in the explanations.
5. **Accuracy vs. transparency.** XGBoost beats logistic regression by about 0.02 ROC AUC.
   SHAP makes it possible to use the stronger model and still explain every decision.

### Is the model ready for a bank? (notebook 04)

| Question a model-risk team would ask | Answer |
|---|---|
| Bank-standard metrics | XGBoost: **Gini 0.55, KS 0.42** |
| Where is the risk? | The riskiest 10% of customers hold **32% of all defaulters** (3.1 times the average rate) |
| Does tuning help? | A 30-setting randomised search added only **+0.005 ROC AUC**, so the simpler, already-explained model is kept |
| Are the scores real probabilities? | Not at first (average 41% against a real 22%). After **isotonic calibration** the average is 22% and the Brier score improves from 0.178 to 0.135 |
| Best threshold once mistakes are costed | If a missed defaulter costs 5 times a false alarm (an illustrative assumption), the best threshold is **0.16**, cutting the cost of mistakes by **25%** against 0.5 |
| Is it fair? | **Equal recall for women and men** (63%). Good customers aged 50+ are wrongly flagged more often (25% against 19%), a point to monitor |
| Can each decision be explained? | Yes: every customer gets their **top three reasons in plain words** (reason codes) |

![Calibration before and after](figures/04_calibration.png)

![Cost of mistakes at each threshold](figures/04_cost_threshold.png)

### Limitations

- The data is from one bank in Taiwan in 2005, so the patterns may not transfer to other markets today.
- The costs used to choose the threshold are illustrative; a bank would use its own loss figures.
- SHAP explains what the **model** learned, not what **causes** default.
- Removing `SEX` does not guarantee fairness; other features may still act as proxies.

## 5. How to run it

```bash
# 1. Get the code
git clone https://github.com/RakibShoumik/credit-risk-explainable-ai.git
cd credit-risk-explainable-ai

# 2. Create an environment (conda shown; venv also works)
conda create -n credit-risk python=3.11 -y
conda activate credit-risk
pip install -r requirements.txt

# 3. Download the dataset (about 5 MB) into data/raw/
python src/download_data.py

# 4. Open the notebooks and run them in order: 01 → 02 → 03 → 04
jupyter lab notebooks/

# 5. Run the unit tests
pytest
```

## 6. Project structure

```
credit-risk-explainable-ai/
├── data/raw/              # dataset goes here (downloaded by src/download_data.py, not stored in git)
├── figures/               # charts used in this README
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_model_training_and_evaluation.ipynb
│   ├── 03_explainability_shap.ipynb
│   └── 04_model_risk_checks.ipynb
├── results/               # model comparison, thresholds, tests, calibration, fairness, reason codes (CSV)
├── tests/                 # unit tests for src/features.py (run by GitHub Actions)
├── src/
│   ├── download_data.py   # downloads the dataset from UCI
│   └── features.py        # shared cleaning and feature engineering
├── requirements.txt
└── README.md
```

## 7. What I learned

- With imbalanced classes, accuracy is misleading; ROC AUC, PR AUC, precision and recall tell the real story.
- Choosing a probability threshold is a business decision, not a purely technical one.
- With 30,000 rows almost every test is "significant", so effect sizes are needed to judge what matters.
- SHAP spreads credit across correlated features, so related features have to be read together.
- Simple, well-designed features (number of late months, longest delay) were more useful than the raw columns.
