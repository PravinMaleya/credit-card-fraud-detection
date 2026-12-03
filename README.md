## Credit Card Fraud Detection

An end-to-end data science project using the Kaggle Playground Series Season 6, Episode 11 credit card fraud dataset. The notebooks cover exploratory and statistical analysis, feature engineering, model comparison, threshold analysis, interpretation, and error analysis. A saved CatBoost scikit-learn pipeline and `predict_transactions()` inference workflow provide a reproducible way to score transactions and flag cases for review.

The project studies the trade-off between identifying fraudulent transactions and incorrectly flagging legitimate ones. It is a portfolio and learning project; it has not been deployed or evaluated in a live payment environment.

### Project overview

The training data contains **699,960 transactions** and 26 columns. The competition test data contains **299,984 transactions** and 25 columns. The target, `is_fraud`, is available only in the training data: 11,689 transactions (1.67%) are labeled fraud, making accuracy alone a poor measure of model quality.

The project evaluates precision, recall, F1-score, ROC-AUC, and especially PR-AUC (average precision). These metrics describe different parts of the detection trade-off; no single score establishes that a model is suitable for operational use.

### Repository structure

```text
credit-card-fraud-detection/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/
│       ├── train_engineered.parquet
│       └── test_engineered.parquet
├── models/
│   ├── catboost_fraud_pipeline.joblib
│   └── model_metadata.json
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

The tree highlights the project's main inputs, analysis, model artifacts, and package configuration. The actual Python package also contains the inference workflow and associated tests. Data and generated artifacts may be local-only depending on the repository's ignore rules; obtain the Kaggle data separately if it is not present in your checkout. Notebook paths are relative to `notebooks/`; run Jupyter from the repository root and open the notebooks there so paths resolve as expected.

### Notebooks and workflow

1. **`01_eda.ipynb` — Exploratory data analysis:** inspects data quality, class balance, feature distributions, and observed fraud rates across transaction characteristics.
2. **`02_statistical_analysis.ipynb` — Statistical analysis:** investigates associations between fraud and selected indicators using group comparisons, chi-square tests, Cramér's V, relative risk, odds ratios, and confidence intervals. These are unadjusted associations, not evidence of causation.
3. **`03_feature_engineering.ipynb` — Feature engineering:** creates indicator, interaction, time, and log-transformed features, then saves engineered train and test tables. The inference path applies the same feature engineering expected by the fitted pipeline, so input transactions must follow the documented raw-feature schema.
4. **`04_modeling.ipynb` — Model development and evaluation:** compares model configurations on a stratified training/validation split, tunes selected candidates, studies thresholds, measures permutation importance, examines errors, and saves the CatBoost pipeline with metadata. It does not report competition test-set metrics.

### Recorded modeling results

The following values are recorded for the notebook's held-out validation partition. They are notebook results, not independently reproduced here, and should be interpreted as validation performance on this dataset and split.

| Candidate | Validation PR-AUC | Precision at 0.50 | Recall at 0.50 | F1 at 0.50 |
|---|---:|---:|---:|---:|
| CatBoost (baseline) | **0.5121** | 0.7926 | 0.3007 | 0.4360 |
| XGBoost (tuned) | 0.5076 | 0.7575 | 0.3152 | **0.4452** |
| Logistic Regression (tuned) | 0.5007 | 0.7686 | 0.3041 | 0.4358 |
| Logistic Regression (baseline) | 0.5005 | 0.7681 | 0.3045 | 0.4361 |
| XGBoost (baseline) | 0.4943 | 0.7404 | 0.3135 | 0.4405 |

CatBoost is the strongest statistical candidate on this validation split because it has the highest baseline validation PR-AUC in this comparison. Tuned XGBoost has the higher F1 at the default 0.50 threshold. These results do not establish a production winner.

The saved metadata records **0.25** as the provisional review threshold. In the notebook's tested threshold grid, that threshold gave the CatBoost baseline its best validation F1 (**0.4979**), with **55.85% precision**, **44.91% recall**, and **1,880 alerts** on the validation partition. That operating point included 830 false positives and 1,288 missed fraud cases. This is a validation-derived provisional threshold, not a business-optimized decision rule. A real operating threshold requires cost-sensitive analysis, review-capacity constraints, and independent evaluation.

The permutation-importance analysis ranks merchant risk score, velocity score, and authentication method among the most influential features for the fitted CatBoost model on validation data. Importance measures describe model reliance in this analysis; they do not show causal effects.

### Inference

The fitted preprocessing and CatBoost estimator are saved together as a scikit-learn pipeline at `models/catboost_fraud_pipeline.joblib`. `models/model_metadata.json` records the model details, validation metrics, positive class, and provisional `decision_threshold`.

Use the package's `predict_transactions()` function to score transaction records with the saved pipeline. It returns fraud risk scores and review flags based on the metadata threshold. The function performs the required feature engineering consistently with training; provide the expected raw transaction columns and compatible types. Keep the model artifact and its metadata together so the review threshold and model remain aligned. The 0.25 threshold is a starting point for validation review only and should be changed only after an appropriate business and independent validation process.

### Setup

The project uses **Python 3.13**, declares its dependencies in `pyproject.toml`, and pins the environment in `uv.lock`. Install [uv](https://docs.astral.sh/uv/) if it is not already available.

From the repository root, synchronize the environment and start Jupyter Lab:

```bash
uv sync
uv run --with jupyter --with ipykernel jupyter lab notebooks
```

Open and run the notebooks in order, beginning with `01_eda.ipynb`. The feature-engineering notebook generates the processed Parquet tables required by the modeling notebook. Run the project's test suite in the synchronized environment using its configured test command; the tests cover the inference workflow and help check feature and artifact behavior. Test file locations and counts are intentionally omitted here so the README does not imply unverified details.

The declared project dependencies include CatBoost, Matplotlib, pandas, PyArrow, scikit-learn, Seaborn, statsmodels, and XGBoost. `uv sync` resolves versions from the lockfile. Jupyter and `ipykernel` are added for notebook use at launch and are not declared as application dependencies.

### Data source and files

The data comes from the [Kaggle Playground Series Season 6, Episode 11 competition](https://www.kaggle.com/competitions/playground-series-s6e11). Download the competition data from Kaggle and place it in the expected `data/raw/` location if it is not already available locally. Processed Parquet tables are generated by the feature-engineering notebook. Whether data and model artifacts are present in a clone depends on the repository's tracked files and ignore rules. The competition test file has no `is_fraud` labels. This project reports no test-set metrics or competition leaderboard score.

### Limitations

- The data is from a Kaggle competition and may not reflect transactions, fraud patterns, or operating conditions at a real financial institution.
- The reported model comparison uses a stratified holdout from labeled training data; it does not establish performance on future, external, or live data.
- Competition test labels are unavailable here, so independent test-set performance has not been measured.
- The 0.25 threshold was selected from validation results on a tested grid. It has not been selected against institution-specific costs or review capacity, nor independently validated for operational use.
- Statistical associations and feature importance do not establish causality.
- Deployment, integration, latency, monitoring, drift detection, and ongoing model governance are outside the scope of this repository.

### Tools

Python · Jupyter Notebook · uv · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · statsmodels · XGBoost · CatBoost · PyArrow
