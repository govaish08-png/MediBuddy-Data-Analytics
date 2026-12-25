<p align="center">
  <img src="visuals/medibuddy-project-banner.png" alt="MediBuddy Insurance Data Analytics Banner" width="100%">
</p>

# MediBuddy Insurance Data Analytics

An end-to-end insurance data analytics project combining **Python, exploratory data analysis (EDA), machine learning, and Power BI** to investigate insurance charge patterns and evaluate predictive models.

## Project Overview

This project analyzes insurance data to understand how demographic and policy-related attributes are associated with insurance charges. It includes data preparation, exploratory analysis, regression modeling, hyperparameter tuning, model validation, feature importance analysis, and an interactive Power BI dashboard.

## Project Objectives

- Prepare and combine insurance datasets.
- Explore charge patterns across age, BMI, smoking status, sex, dependents, and region.
- Identify important predictive features.
- Compare multiple regression algorithms.
- Tune and validate the selected machine learning model.
- Generate predictions and evaluate model performance.
- Communicate findings through an interactive Power BI dashboard.

## Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Development | Jupyter Notebook |
| Business intelligence | Microsoft Power BI |
| Version control | Git, GitHub |

## Dataset

The analysis uses two Excel source files containing insurance policy details and insurance charge information.

- **Records:** 1,338
- **Columns:** 8
- **Merge key:** `Policy no.`

The two datasets were merged using the policy number as the common identifier, with a one-to-one merge validation.

The resulting dataset contains demographic and policy-related attributes, including age, sex, BMI, children, smoker status, region, and insurance charge values.

**Data availability:** Original and processed datasets are excluded from this public repository. They are maintained separately.

**Currency note:** The currency denomination of the original charge values has not been independently verified. Results are therefore described as charge values rather than confirmed USD or INR.

## Exploratory Data Analysis

The exploratory analysis examined insurance charge patterns across demographic and policy-related attributes.

Key observations:

- Average charge values were higher among smokers than non-smokers in this dataset.
- BMI and age showed meaningful predictive relationships with charge values.
- Regional and dependent-count groups showed differences in average charge values.
- The dataset contained no missing values or duplicate records after preparation.

Visual analysis and supporting aggregate reports are available in the `visuals/` and `reports/` directories.

## Machine Learning

Three regression algorithms were evaluated:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

The workflow included preprocessing, an 80/20 train-test split, baseline model comparison, hyperparameter tuning using `RandomizedSearchCV`, and five-fold cross-validation.

### Baseline Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4,181.19 | 5,796.28 | 0.7836 |
| Random Forest | 2,525.80 | 4,611.37 | 0.8630 |
| Gradient Boosting | 2,389.11 | 4,311.13 | 0.8803 |

### Final Model Performance

The tuned Gradient Boosting model was selected based on cross-validation performance.

| Metric | Final Result |
|---|---:|
| MAE | 2,454.26 |
| RMSE | 4,337.84 |
| R² Score | 0.8788 |

The final model achieved an R² score of approximately **87.88%** on the holdout evaluation split.

### Cross-Validation Results

| Model | Mean CV RMSE |
|---|---:|
| Baseline Gradient Boosting | 4,622.88 |
| Tuned Gradient Boosting | 4,544.73 |

The tuned model achieved a lower mean cross-validation RMSE.

**Evaluation limitation:** The holdout test set was also used during earlier model comparisons and feature-importance analysis. It was therefore not a completely untouched independent validation set. These results represent internal evaluation, not external validation.

## Feature Importance

Permutation importance was used to evaluate how much each feature contributed to predictive performance on the holdout data.

The leading predictive features were:

1. Smoking status
2. BMI
3. Age

Other features included children, region, and sex.

These results indicate predictive associations within this dataset. They should not be interpreted as causal effects.

## Power BI Dashboard

The project includes an interactive Power BI report with two pages:

**1. Insurance Analytics Overview**
- Insurance charge analysis
- Demographic and policy-related patterns
- Comparative visualizations

**2. ML Model Performance**
- Final model performance KPIs
- Actual vs. predicted charge values
- Baseline model comparison
- Cross-validation comparison
- Permutation feature importance

The interactive `.pbix` dashboard is maintained separately and is available upon request for private review. It is not included in this public repository because it contains imported row-level data.

### Dashboard Preview

![MediBuddy Insurance Analytics Dashboard](visuals/insurance-analytics-overview.png)

*Interactive Power BI dashboard featuring customer demographics, policy distribution, and insurance charge insights.*

## Repository Structure

```text
MediBuddy-Data-Analytics/
│
├── models/
│   ├── best_model_initial.pkl
│   ├── best_model_tuned.pkl
│   └── final_model.pkl
│
├── notebooks/
│   └── MediBuddy_Analysis.ipynb
│
├── powerbi/
│   └── 960px-MedibuddyWithName.svg
│
├── reports/
│   ├── model_comparison.csv
│   ├── tuned_model_metrics.csv
│   ├── final_model_metrics.csv
│   ├── cross_validation_comparison.csv
│   ├── feature_importance.csv
│   └── ...
│
├── visuals/
│   └── EDA charts and visualizations
│
├── .gitignore
├── eda.py
├── feature_importance.py
├── generate_predictions.py
├── prepare_data.py
├── train_model.py
├── tune_model.py
├── validate_model.py
├── requirements.txt
└── README.md
```

**Note:** Raw and processed data directories and Power BI dashboard files are excluded from the public repository.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/govaish08-png/MediBuddy-Data-Analytics.git
cd MediBuddy-Data-Analytics
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Git Bash:

```bash
source .venv/Scripts/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the datasets

Place the two original Excel source files in the expected local `data/raw/` directory before running the preparation script.

The source datasets are not included in this public repository.

### 5. Run the analysis

Run the scripts from the project root:

```bash
python prepare_data.py
python eda.py
python train_model.py
python tune_model.py
python validate_model.py
python feature_importance.py
python generate_predictions.py
```

The Jupyter analysis notebook is available in `notebooks/`.

## Key Takeaways

- Smoking status, BMI, and age were the strongest predictive features in the permutation-importance analysis.
- Gradient Boosting outperformed the other baseline regression models in the initial holdout comparison.
- Hyperparameter tuning improved the model's cross-validation RMSE.
- Power BI brings the analytical results and model evaluation together in an interactive reporting experience.

## Disclaimer

This project is intended for educational and analytical purposes. Model predictions are estimates based on the supplied dataset and should not be treated as actual insurance quotations, underwriting decisions, or professional insurance advice.

The findings describe patterns in the available dataset and should not be generalized beyond its scope without further validation.
