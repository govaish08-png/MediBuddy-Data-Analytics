# MediBuddy Insurance Data Analytics

An end-to-end insurance analytics project combining data preparation, exploratory data analysis, machine learning, and Power BI visualization.

## Project Objectives

- Analyze insurance charges across demographic and policy-related attributes.
- Explore patterns involving age, BMI, smoking status, dependents, sex, and region.
- Compare machine learning regression models.
- Tune and validate the selected model.
- Generate predictions and evaluate model performance.
- Present findings through an interactive Power BI dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Power BI

## Dataset

The project uses two Excel source files containing insurance policy details and insurance charge information.

The datasets are merged using `Policy no.` as the common identifier. The merged dataset contains 1,338 records and 8 columns.

The currency denomination of the original charge values has not been independently verified. Therefore, the results should be interpreted as charge values rather than confirmed USD or INR.

## Machine Learning

The project compares Linear Regression, Random Forest, and Gradient Boosting regression models.

The tuned Gradient Boosting model was selected following cross-validation.

### Final Model Performance

| Metric | Result |
|---|---:|
| MAE | 2,454.26 |
| RMSE | 4,337.84 |
| R² Score | 0.8788 |

The model achieved an R² score of approximately 87.88%.

These are internal evaluation results. The test set was also used during earlier model comparison and feature-importance analysis, so it was not a completely untouched independent validation set.

### Feature Importance

Permutation importance identified smoking status, BMI, and age as the leading predictive features.

These are predictive associations and should not be interpreted as proof of causation.

## Power BI Dashboard

**Power BI Dashboard:** The interactive `.pbix` dashboard is maintained separately and is available upon request for private review. It is not included in this public repository because it contains imported row-level data.

The report contains two pages:

1. Insurance Analytics Overview
2. ML Model Performance

## Project Structure

- `data/raw/` – Original Excel datasets
- `data/processed/` – Cleaned and merged datasets
- `models/` – Saved machine learning models
- `notebooks/` – Jupyter analysis notebook
- `powerbi/` – Power BI dashboard
- `reports/` – Model metrics, predictions, and reports
- `visuals/` – Exploratory data analysis charts

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Analysis

Run these scripts from the project root:

```bash
python prepare_data.py
python eda.py
python train_model.py
python tune_model.py
python validate_model.py
python feature_importance.py
python generate_predictions.py
```

The Jupyter notebook is available in the `notebooks/` directory.

## Disclaimer

This project is intended for educational and analytical purposes. Model predictions are estimates based on the supplied dataset and should not be treated as actual insurance quotations or professional insurance advice.