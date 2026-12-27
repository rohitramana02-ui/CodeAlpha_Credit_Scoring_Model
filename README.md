# 💳 Credit Scoring Model — CodeAlpha ML Internship (Task 1)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20German%20Credit-2E7D32?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-007ACC?style=for-the-badge)

> An end-to-end, leak-free machine learning classification pipeline to predict an individual's creditworthiness (`Creditworthy` vs. `High Risk`) using historical financial data. Built as **Task 1** of the **CodeAlpha Machine Learning Internship**.

---

## 🎯 Project Objective

Banks and financial institutions rely on credit scoring to evaluate loan applicants and minimize default risk. This project implements a production-style `scikit-learn` pipeline that:
- Fetches and caches real-world credit data with **zero paid API keys**.
- Engineers financial ratio features to capture repayment burden.
- Prevents data leakage using `ColumnTransformer` preprocessing pipelines.
- Benchmarks multiple classifiers with **5-fold Stratified Cross-Validation** and generates visual evaluation reports.

---

## 📊 Dataset Overview

> [!NOTE]
> The dataset is fetched automatically via `ucimlrepo` on the first run and cached locally at `data/german_credit.csv` (excluded from Git via `.gitignore`).

| Property | Details |
| :--- | :--- |
| **Source** | [UCI Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (`id=144`) |
| **Records** | 1,000 loan applicants |
| **Features** | 20 mixed numeric & categorical attributes |
| **Target Variable** | `creditworthy` — `1` = Good credit (Low risk), `0` = Bad credit (High risk) |
| **API Key Required** | None (Free / Open-source) |

---

## 📂 Project Structure

```text
CodeAlpha_Credit_Scoring_Model/
├── .gitignore                        # Ignores cache, virtual envs, and local data/
├── requirements.txt                  # Python dependencies
├── credit_scoring.py                 # End-to-end training & evaluation pipeline
├── metrics_summary.csv               # Exported model comparison metrics (generated)
├── roc_curve_comparison.png          # ROC curves for all 3 models (generated)
├── confusion_matrix_best_model.png   # Confusion matrix of top ROC-AUC model (generated)
├── feature_importance_rf.png         # Top 12 Random Forest feature importances (generated)
└── README.md                         # Project documentation
```

---

## ⚙️ Methodology & Pipeline

```text
┌──────────────────────────────────────────┐
│   UCI German Credit Data (id=144)        │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   Local Cache: data/german_credit.csv    │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   Feature Engineering                    │
│   • monthly_installment_est              │
│   • amount_per_age                       │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   Stratified 80/20 Train-Test Split      │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   ColumnTransformer (No Data Leakage)    │
│   • Numeric: Median Impute + Scaler      │
│   • Categorical: Mode Impute + One-Hot   │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   5-Fold Stratified CV & Model Training  │
│   • Logistic Regression                  │
│   • Decision Tree (max_depth=5)          │
│   • Random Forest (300 trees)            │
└───────────────────┬──────────────────────┘
                    ▼
┌──────────────────────────────────────────┐
│   Evaluation & Artifact Export           │
│   • metrics_summary.csv                  │
│   • 3 Visualization PNGs                 │
└──────────────────────────────────────────┘
```

### Models Evaluated
| Model | Type | Purpose in Benchmark |
| :--- | :--- | :--- |
| **Logistic Regression** | Linear Classifier | Fast, interpretable baseline model |
| **Decision Tree** (`max_depth=5`) | Tree-based | Captures non-linear rules while limiting overfitting |
| **Random Forest** (`n_estimators=300`) | Ensemble (Bagging) | Robust, high-performing benchmark + feature importance |

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/] [https://github.com/rohitramana/CodeAlpha_Credit_Scoring_Model.git]
   cd CodeAlpha_Credit_Scoring_Model
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline:**
   ```bash
   python credit_scoring.py
   ```

---

## 📈 Expected Output Files & Results

After running `credit_scoring.py`, the terminal prints full classification reports for each model and saves four artifacts in the project folder:

| File | Description |
| :--- | :--- |
| `metrics_summary.csv` | Tabular comparison of CV ROC-AUC, Test Precision, Recall, F1-Score, and ROC-AUC |
| `roc_curve_comparison.png` | Overlaid ROC curves comparing all 3 models against random guessing |
| `confusion_matrix_best_model.png` | Heatmap of true vs. predicted labels for the top ROC-AUC model |
| `feature_importance_rf.png` | Bar chart of the top 12 predictive features from Random Forest |

### Model Comparison Summary

| Model | CV ROC-AUC | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.798 | 0.809 | 0.907 | 0.855 | 0.795 |
| Logistic Regression | 0.787 | 0.784 | 0.829 | 0.806 | 0.761 |
| Decision Tree | 0.726 | 0.740 | 0.793 | 0.766 | 0.620 |

> **Key Takeaway:** Random Forest achieved the strongest overall ranking ability (`0.795` test ROC-AUC, `0.855` F1), driven heavily by engineered repayment ratios (`monthly_installment_est`, `amount_per_age`). However, its confusion matrix shows 30 high-risk applicants predicted as creditworthy, so a production lender would tune decision thresholds or class weights before deployment.


## 🖼️ Visualizations

*(Auto-populated once `credit_scoring.py` finishes running)*

### 1. ROC Curve Comparison
![ROC Curve Comparison](roc_curve_comparison.png)

### 2. Confusion Matrix (Best Model)
![Confusion Matrix](confusion_matrix_best_model.png)

### 3. Feature Importance (Random Forest)
![Feature Importance](feature_importance_rf.png)

---

## 🏆 Acknowledgments
- Built for the **CodeAlpha Machine Learning Internship** (Task 1).
- Dataset courtesy of the **UCI Machine Learning Repository** (*Statlog German Credit Data*).
