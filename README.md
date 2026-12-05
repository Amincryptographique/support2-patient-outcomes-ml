# Predicting Patient Functional Outcomes — Data Cleaning & Machine Learning

**EDHEC Business School — Data Mining & Machine Learning (course 7957), December 2024**

📄 **[Read the full report (PDF)](report/Data_Mining_Report_Diker.pdf)**

## Objective

Predict the functional disability level of critically ill patients two months after hospital admission (`sfdm2`, 5 classes, from "no disability" to "death") using the **SUPPORT** dataset: 9,105 patients, 47 demographic, clinical and physiological variables.

The project covered the full data pipeline on a real-world, messy dataset: heavy missing values, extreme outliers, a categorical ordinal target and strong class imbalance.

## Approach

**1. Exploration & descriptive analysis**
- Univariate analysis (distributions, boxplots, pie charts) and bivariate analysis (correlation heatmap, target vs. features)
- Identification of redundant variables (`charges` / `totcst`, `sps` / `aps`)

**2. Data cleaning**
- Missing-value audit per column
- Median imputation for numerical variables, `"unknown"` category for categorical ones
- KNN imputation on key clinical variables (`alb`, `glucose`, target)
- Outliers capped at the 99th percentile

**3. Feature selection**
- Correlation analysis with the target
- Removal of variables at risk of leakage / overfitting (`d.time`, `surv2m`, `prg2m`) in some iterations

**4. Modelling** (detailed in the report)
- Logistic Regression (with standardisation) vs. Random Forest
- 5-fold cross-validation

## Results

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 43.1% | 0.62 |
| **Random Forest** | **65.0%** | **0.86** |

Random Forest clearly outperforms the linear baseline thanks to its ability to capture non-linear relationships. The main predictors are the physiological severity scores (`sps`, `aps`) and length of stay (`slos`). Both models struggle with minority classes (coma / intubated), so the next steps would be SMOTE oversampling, class weighting and gradient boosting.

## Repository structure

```
├── data/support2.csv                            # SUPPORT dataset (public)
├── notebooks/
│   ├── 01_dataset_overview.ipynb                # dataset justification, univariate & bivariate analysis
│   ├── 02_descriptive_analysis.ipynb            # descriptive statistics and correlations
│   └── 03_missing_values_and_imputation.ipynb   # missing-value analysis and KNN imputation
└── report/Data_Mining_Report_Diker.pdf          # final report
```

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Data source

SUPPORT2 — *Study to Understand Prognoses and Preferences for Outcomes and Risks of Treatments* (US, 1989–1994), publicly available on the UCI Machine Learning Repository.

**Tools:** Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
