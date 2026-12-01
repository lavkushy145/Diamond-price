# Diamond Price Prediction | End-to-End Regression

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

A modular machine learning project that estimates diamond prices from physical characteristics and quality grades. The repository contains data ingestion, feature preprocessing, regression model comparison, serialized artifacts and a Flask inference interface.

## Architecture

```mermaid
flowchart LR
    A[Gemstone CSV] --> B[70/30 train-test split]
    B --> C[ColumnTransformer]
    C --> D[Regression models]
    D --> E[Model and preprocessor artifacts]
    E --> F[Flask inference]
```

## Dataset and features

The original project references the [Kaggle Playground Series S3E8 dataset](https://www.kaggle.com/competitions/playground-series-s3e8/data?select=train.csv). Verify dataset provenance and competition terms before reuse or redistribution.

| Type | Columns |
| --- | --- |
| Numerical | carat, depth, table, x, y, z |
| Ordinal categorical | cut, color, clarity |
| Target | price |
| Excluded identifier | id |

## Model pipeline

- **Ingestion:** pandas CSV reader, 70/30 split with random seed 42.
- **Numerical preprocessing:** median imputation and standard scaling.
- **Categorical preprocessing:** most-frequent imputation, explicit ordinal category ordering and standard scaling.
- **Training:** Linear Regression, Lasso, Ridge, ElasticNet and Decision Tree.
- **Evaluation:** R² on the current test split.
- **Inference:** serialized preprocessing and model artifacts loaded by a Flask application.

Preprocessing is fitted on the training set and applied to test data without refitting.

## Repository structure

```text
Diamond-price/
  application.py
  requirements.txt
  setup.py
  src/
    components/       # Ingestion, transformation, model training
    pipelines/        # Training and prediction entry points
    utils.py          # Serialization and model evaluation
    logger.py
    exception.py
  notebooks/          # Exploratory analysis and data
  templates/          # Flask interface
  artifacts/          # Generated model and preprocessing files
```

The repository also currently contains historical build outputs and logs.

## Getting started

Run from the repository root. Use a clean environment and review dependency compatibility before installing; the existing requirements include an older MLflow version.

```bash
git clone https://github.com/lavkushy145/Diamond-price.git
cd Diamond-price
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows activate with `.venv\Scripts\activate`.

### Train

Ensure the expected input exists at `notebooks/data/gemstone.csv` with the schema above, including the excluded id field.

```bash
python -m src.pipelines.training_pipeline
```

### Run the local demonstration

After training, verify that `artifacts/model.pkl` and `artifacts/preprocessor.pkl` exist and are trusted.

```bash
flask --app application run
```

Open http://127.0.0.1:5000. The application provides a form at `/predict`. Do not expose the development server publicly. Only deserialize trusted pickle files, or retrain locally.

## Evaluation integrity and limitations

- The current trainer selects the highest-scoring model using test-set R². This makes that split a model-selection set rather than an independent final test set.
- Use cross-validation on training data for model selection and reserve a final untouched test set. Report MAE, RMSE and R² after rerunning the revised protocol.
- Unknown categories and invalid numerical inputs need explicit handling.
- DVC and MLflow appear in the requirements, but an active tracking or versioning workflow has not been verified.
- No newly reproduced performance numbers or production readiness claims are made.

## Engineering roadmap

- [ ] Add cross-validated model selection and independent final evaluation.
- [ ] Establish a mean/median baseline and save reproducible metrics.
- [ ] Pin tested dependency versions.
- [ ] Validate inference inputs and unknown categories.
- [ ] Add unit tests, integration tests and GitHub Actions.
- [ ] Separate generated files from source control while preserving required data and artifacts.

## Intended use

Educational regression and ML engineering demonstration, not a certified diamond appraisal system.
