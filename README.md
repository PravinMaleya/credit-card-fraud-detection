### Credit Card Fraud Detection

An end-to-end data science project using the Kaggle Playground Series Season 6, Episode 11 credit card fraud dataset. The notebooks move from exploratory and statistical analysis through feature engineering to model comparison, threshold analysis, interpretation, and error analysis.

The work focuses on the practical trade-off between identifying fraudulent transactions and incorrectly flagging legitimate ones. It is a portfolio and learning project; it has not been deployed or evaluated in a live payment environment.

#### Project overview

The training data contains **699,960 transactions** and 26 columns. The competition test data contains **299,984 transactions** and 25 columns. The target, `is_fraud`, is available only in the training data: 11,689 transactions (1.67%) are labeled fraud, making accuracy alone a poor measure of model quality.

The project evaluates precision, recall, F1-score, ROC-AUC, and especially PR-AUC (average precision). These metrics describe different parts of the detection trade-off; no single score establishes that a model is suitable for operational use.

#### Repository structure

```text
credit-card-fraud-detection/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/
│       ├── train_engineered.parquet
│       └── test_engineered.parquet
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_statistical_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling.ipynb
├── src/
│   └── credit_card_fraud_detection/
│       └── __init__.py
├── .python-version
├── pyproject.toml
└── uv.lock
```

The raw CSV files and engineered Parquet files are present in the repository under `data/`. The notebooks use paths relative to the `notebooks/` directory. Run Jupyter from the repository root and open the notebooks there so paths such as `../data/raw/train.csv` resolve as expected.

#### Notebooks and workflow

1. **`01_eda.ipynb` — Exploratory data analysis:** inspects data quality, class balance, feature distributions, and observed fraud rates across transaction characteristics.
2. **`02_statistical_analysis.ipynb` — Statistical analysis:** investigates associations between fraud and selected indicators using group comparisons, chi-square tests, Cramér's V, relative risk, odds ratios, and confidence intervals. These are unadjusted associations, not evidence of causation.
3. **`03_feature_engineering.ipynb` — Feature engineering:** creates indicator, interaction, time, and log-transformed features, then saves the engineered train and test tables to `data/processed/`.
4. **`04_modeling.ipynb` — Model development and evaluation:** compares six model configurations on a stratified training/validation split, tunes selected candidates, studies thresholds, measures permutation importance, and examines errors. It deliberately does not load or score the unlabeled competition test data.

#### Recorded modeling results

The following values are recorded in `04_modeling.ipynb` for its held-out validation partition. They are notebook results, not independently reproduced here, and should be interpreted as validation performance on this dataset and split.

| Candidate | Validation PR-AUC | Precision at 0.50 | Recall at 0.50 | F1 at 0.50 |
|---|---:|---:|---:|---:|
| CatBoost (baseline) | **0.5121** | 0.7926 | 0.3007 | 0.4360 |
| XGBoost (tuned) | 0.5076 | 0.7575 | 0.3152 | **0.4452** |
| Logistic Regression (tuned) | 0.5007 | 0.7686 | 0.3041 | 0.4358 |
| Logistic Regression (baseline) | 0.5005 | 0.7681 | 0.3045 | 0.4361 |
| XGBoost (baseline) | 0.4943 | 0.7404 | 0.3135 | 0.4405 |

CatBoost had the highest baseline validation PR-AUC in this comparison; tuned XGBoost had the highest F1 at the default 0.50 threshold. For the CatBoost baseline, the notebook's best F1 among the tested thresholds was **0.4979 at 0.25**, with **55.85% precision**, **44.91% recall**, and **1,880 alerts** on the validation partition. That operating point included 830 false positives and 1,288 missed fraud cases. The threshold was selected by examining validation results, so it is exploratory and would need to be chosen against real operating costs and independently assessed before any use beyond this project.

The permutation-importance analysis ranks merchant risk score, velocity score, and authentication method among the most influential features for the fitted CatBoost model on the validation data. Importance measures describe model reliance in this analysis; they do not show causal effects.

#### Setup

The project uses **Python 3.13**, declares its dependencies in `pyproject.toml`, and pins the environment in `uv.lock`. Install [uv](https://docs.astral.sh/uv/) if it is not already available.

From the repository root, synchronize the project environment and start Jupyter Lab with its notebook kernel:

```bash
uv sync
uv run --with jupyter --with ipykernel jupyter lab notebooks
```

Open and run the notebooks in order, beginning with `01_eda.ipynb`. The feature-engineering notebook writes `data/processed/train_engineered.parquet` and `data/processed/test_engineered.parquet`; the modeling notebook expects those files to exist. Re-run notebook 03 if you need to regenerate them.

The declared project dependencies are CatBoost, Matplotlib, pandas, PyArrow, scikit-learn, Seaborn, statsmodels, and XGBoost. `uv sync` resolves the versions from the lockfile. Jupyter and `ipykernel` are added for notebook use at launch and are not declared as application dependencies.

#### Data source and files

The data comes from the [Kaggle Playground Series Season 6, Episode 11 competition](https://www.kaggle.com/competitions/playground-series-s6e11). The repository includes `data/raw/train.csv` and `data/raw/test.csv`, plus the generated Parquet files in `data/processed/`. The test file has no `is_fraud` labels. This project reports no test-set metrics or competition leaderboard score.

#### Limitations

- The data is from a Kaggle competition and may not reflect transactions, fraud patterns, or operating conditions at a real financial institution.
- The reported model comparison uses a stratified holdout from the labeled training data; it does not establish performance on future, external, or live data.
- The competition test labels are unavailable here, so independent test-set performance has not been measured.
- The threshold analysis explores validation trade-offs without a cost model supplied by a financial institution.
- Statistical associations and feature importance do not establish causality.
- Deployment, integration, latency, monitoring, drift detection, and ongoing model governance are outside the scope of this repository.

#### Tools

Python · Jupyter Notebook · uv · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · statsmodels · XGBoost · CatBoost · PyArrow
