# Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-0066CC?style=flat)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2D9D2D?style=flat)

> An end-to-end pipeline that scores subscribers by churn risk and turns each score into a retention action, with all results reported on a held-out test set.

---

## Results at a Glance (held-out test set, 560 customers)

| | |
|---|---|
| Chosen model | Random Forest |
| ROC-AUC | **0.718** |
| Churners caught (recall) | **65%** (210 of 321) |
| Precision of churn flags | **71%** |
| Precision in the High-risk tier (score > 0.6) | **79%** (154 of 196) |

The model is moderately strong. It ranks customers well enough to tell a retention team where to look first, but it is not a near-perfect predictor. Section 6 explains what limits it.

---

## 1. The Problem

The dataset covers **2,800 subscribers** (sign-ups from Jan 2023 to Dec 2024) on three plans: Basic (199), Standard (399) and Premium (699) per month. **57.3%** of them churned.

The aim is to rank current customers by churn risk so a retention team can contact the riskiest ones first.

> The dataset doesn't say which currency the fees are in, so money figures below are in the dataset's own units.

![Churn Overview](plots/01_churn_crisis.png)

---

## 2. What the Data Shows

| Warning sign | Churned avg | Retained avg | Gap |
|---|---|---|---|
| Payment failures | 2.8 | 2.1 | +0.7 |
| Days since last login | 32.9 | 26.1 | +6.7 |
| Support tickets | 4.2 | 3.4 | +0.8 |
| Weekly usage (hrs) | 12.3 | 13.7 | -1.5 |

![Warning Signs](plots/03_warning_signs.png)

Findings:
- **Low usage is the clearest segment signal.** Customers using under 5 hours a week churn at **76%**, against **53%** for everyone else.
- **Tenure barely matters here.** Churn is about 55-58% in every tenure band (0-6, 6-12, 12-24 and 24+ months), so in this dataset new customers are *not* more likely to leave.
- **Every warning-sign gap is real but small.** That is why no single metric predicts churn well, and why the model's ceiling is moderate.

![Who Is Leaving](plots/02_who_is_leaving.png)

---

## 3. Approach

### Feature engineering (29 features from 9 raw columns)

All features live in `features.py`, so training and prediction use exactly the same logic.

| Feature group | Idea |
|---|---|
| Payment failures, failures per month, high-payment-risk flag | Billing friction |
| Days since login, inactive flag (30+ days), recency bucket | Disengagement |
| Support tickets, tickets per month, high-support flag | Unresolved problems |
| Usage hours, low-usage flag, usage per fee unit | Perceived value |
| Tenure, tenure bucket, log tenure | Customer age |
| Risk score, health score, total risk flags | Hand-weighted composite signals |
| Interactions (login x tickets, fee x failures, usage x tenure) | Risks that compound |

### Models compared

| Model | Why it was tested |
|---|---|
| Logistic Regression | Baseline |
| Random Forest | Non-linear; gives feature importances |
| Gradient Boosting | Strong on tabular data |
| XGBoost | Regularised boosting |
| LightGBM | Fast to retrain |

### Validation
- Stratified 80/20 train/test split; the scaler is fitted on the training set only
- Stratified 5-fold cross-validation on the training set (CV-AUC)
- All reported metrics come from the untouched 560-customer test set

### Why ranking and recall rather than accuracy
A missed churner loses about **5,211** a year in fees (average monthly fee x 12). A false alarm costs one outreach call, assumed at **50**. Because a miss costs so much more than a false alarm, the project uses ROC-AUC to judge ranking quality and recall to measure how many churners are caught.

---

## 4. Model Results (test set)

![Model Evaluation](plots/model_evaluation.png)

| Model | Accuracy | Recall | ROC-AUC | CV-AUC |
|---|---|---|---|---|
| **Random Forest** | **64.6%** | **65.4%** | **0.718** | 0.706 |
| Logistic Regression | 64.5% | 63.9% | 0.712 | **0.719** |
| Gradient Boosting | 64.1% | 71.0% | 0.711 | 0.697 |
| LightGBM | 64.1% | 66.0% | 0.711 | 0.685 |
| XGBoost | 62.9% | 64.8% | 0.709 | 0.687 |

**Confusion matrix (Random Forest, threshold 0.5):**

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actually stayed** | 152 | 87 (false alarms) |
| **Actually churned** | 111 (missed) | 210 (caught) |

**An honest note on model choice:** all five models are within about 0.01 AUC of each other. Random Forest has the best test-set AUC, but Logistic Regression has the best cross-validated AUC. Choosing on the test set slightly flatters the winner, so a simpler, fully explainable logistic regression would be an equally defensible choice.

**Top drivers (Random Forest importance):** risk score, weekly usage hours, health score, login x tickets, total risk flags, usage per fee unit.

---

## 5. From Score to Action

`predict.py` puts each customer in a risk tier and recommends an action:

| Risk tier | Test customers | Of whom churned | Recommended action |
|---|---|---|---|
| High (> 0.6) | 196 | 154 (79%) | Personal outreach + retention offer (cost 300) |
| Medium (0.3-0.6) | 269 | 142 (53%) | Automated nurture + check-in call (cost 50) |
| Low (< 0.3) | 95 | 25 (26%) | Standard engagement |

The High tier is where the model is most useful: almost 4 in 5 customers flagged there really did leave.

### Illustrative business impact (test set only)
Assumes a 40% save rate on contacted churners. That figure is an **assumption**, not something measured in this data.

| | |
|---|---|
| Churners caught at threshold 0.5 | 210 |
| Saved at an assumed 40% | 84 |
| Annual fees kept (84 x 5,211) | ~437,700 |
| Outreach cost (297 flagged x 50) | ~14,850 |
| **Net, per 560 customers** | **~422,900** |

The net figure is very sensitive to the save rate, which a real retention team would need to measure with an A/B test.

---

## 6. Limitations

- **Moderate signal.** An AUC around 0.72 means the warning signs only partly separate churners from stayers.
- **No time dimension.** Each customer is a single snapshot, so the data can't show how far ahead of cancellation these signals appear.
- **No stated churn window or currency.** "Churn" isn't tied to a period, so this isn't an annual churn rate.
- **Default threshold.** The model uses 0.5. Tuning the threshold on validation data against the real cost of misses and false alarms is the obvious next step.
- **Likely synthetic data.** Results may not carry over to a real subscriber base such as a South African telco or bank.

## 7. Next Steps
- Choose the threshold by cost instead of using 0.5
- SHAP explanations for individual customers, so outreach staff know *why* someone was flagged
- Probability calibration, so a 0.7 score really means about a 70% chance of churning
- Test on real, time-stamped customer data

---

## Project Structure

```
├── features.py       Feature engineering (shared by train + predict)
├── eda.py            Exploratory analysis and charts
├── train.py          Trains and compares 5 models, saves the best
├── predict.py        Scores customers, assigns risk tier and action
├── requirements.txt  Pinned dependencies
├── plots/            Charts
└── models/           Trained model artifacts
```

## How to Run

```bash
pip install -r requirements.txt
python3 eda.py      # charts -> plots/
python3 train.py    # trains models -> models/, plots/model_evaluation.png
python3 predict.py  # risk report
```

Results above were produced with the pinned versions in `requirements.txt`. Other library versions can shift the metrics slightly.

---

**Author:** Keetse Morotola Godlief, Postgraduate Diploma in Data Science (Distinction), University of the Witwatersrand
[kotlidata.co.za](https://kotlidata.co.za)
