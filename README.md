# Diamond Price Prediction | Applied ML & MLOps

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-REST_API-000000?logo=flask&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white)

A reproducible educational regression project for diamond price estimation, with grouped evaluation, local experiment tracking, unified model artifacts, a validated inference API and continuous integration.

## Architecture

```mermaid
flowchart TD
  A[Gemstone CSV] --> B[Schema validation and feature grouping]
  B --> C[Group-isolated train / holdout split]
  C --> D[Training-only five-fold grouped CV]
  D --> E[Select model by CV MAE]
  E --> F[Refit unified pipeline]
  F --> G[Independent holdout metrics]
  C --> G
  F --> H[Run-specific model and manifest]
  H --> I[Flask UI and JSON API]
  I --> J[Docker inference runtime]
```

## Evaluation protocol

| Component | Implementation |
| --- | --- |
| Numerical features | carat, depth, table, x, y, z |
| Ordinal features | cut, color, clarity |
| Target | price (dataset units) |
| Excluded | id and all unrelated columns |
| Holdout | GroupShuffleSplit, approximately 20% of distinct feature groups |
| Model selection | 5-fold GroupKFold on training partition only, minimum mean MAE |
| Candidates | Median baseline, Ridge, Histogram Gradient Boosting |
| Preprocessing | Numeric median imputation and scaling; categorical mode imputation and explicit ordinal encoding |
| Final metrics | MAE, RMSE, R² for winner and median baseline |
| Reproducibility | Seed 42 by default, dataset SHA-256, dependency versions and model hash |

Exact observed feature vectors are grouped before splitting so identical feature rows cannot cross partitions or CV folds. This does not establish independence of near duplicates or diamonds with different recorded features, and it is not a temporal or external validation.

Dataset: `notebooks/data/gemstone.csv`. The original README references the [Kaggle Playground Series S3E8 dataset](https://www.kaggle.com/competitions/playground-series-s3e8/data?select=train.csv). Verify provenance, measurement units, currency and reuse rights before relying on the data.

## Getting started

Use Python 3.11 and run commands from the repository root.

```bash
git clone https://github.com/lavkushy145/Diamond-price.git
cd Diamond-price
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Windows activation: `.venv\Scripts\activate`. Direct dependencies are pinned; this is not a fully locked transitive environment.

### Train and track experiments

```bash
# Full dataset
python -m src.pipelines.training_pipeline --output ml_runs/full-001

# Optional reproducible sampled smoke run
python -m src.pipelines.training_pipeline --max-rows 3000 --output ml_runs/smoke-001
```

Every run uses a new directory, refusing to overwrite an existing one. It produces `model.joblib` (preprocessor and estimator together), `metrics.json` (CV folds and final holdout metrics) and `manifest.json` (input hash, evaluated row count, library versions, schema and model hash). Only load artifacts you trained or independently trust; joblib deserialization can execute code.

### Local inference

```bash
export DIAMOND_MODEL=ml_runs/full-001/model.joblib
flask --app application run
```

Open http://127.0.0.1:5000 for the HTML form.

```bash
curl http://127.0.0.1:5000/health
curl -X POST http://127.0.0.1:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"carat":0.8,"depth":61,"table":57,"x":5.9,"y":5.9,"z":3.6,"cut":"Ideal","color":"G","clarity":"VS1"}'
```

The API validates fields and categories, returns 400 for invalid inputs and 503 for unavailable inference. The health endpoint checks artifact presence, not a complete model self-test. The response is an educational price estimate in dataset units.

### Container inference

```bash
docker build -t diamond-ml .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/ml_runs/full-001:/models:ro" diamond-ml
```

Open http://127.0.0.1:8000. The container runs Gunicorn as a non-root user and mounts a trusted trained model read-only. Ensure the mounted directory and artifact are readable by UID 10001. No model is downloaded or bundled into the image.

## Continuous integration

GitHub Actions is configured to install dependencies, compile Python sources, run pytest, train on a deterministic 3,000-row sample of the existing CSV, smoke-test the API, upload run metadata and build the Docker image. See the Actions tab for actual execution status. A sampled run is not the full-data benchmark.

## Repository layout

- `src/diamond_ml.py`: validation, preprocessing, grouped evaluation and experiment metadata.
- `src/pipelines/training_pipeline.py`: training CLI.
- `src/pipelines/prediction_pipeline.py`: trusted artifact loading and inference.
- `application.py`, `templates/form.html`: REST API and responsive form.
- `tests/`: group isolation, holdout independence, artifact integrity and API checks.
- `.github/workflows/ci.yml`: automated quality checks.
- `Dockerfile`: non-root inference image.

Legacy components, notebooks and previously tracked artifacts are retained for history. The new entry points do not use the legacy pickles. The revised ignore rules prevent new generated files from being tracked, but do not remove files already in Git.

## Limitations and next steps

No performance values are hardcoded. Review the run outputs before claiming predictive performance. The historical dataset has already been used in earlier development; a new group holdout is not a genuinely new external dataset. Model output is not a certified appraisal. Production use would require external validation, drift monitoring, security review and appropriate access controls. Local JSON-based tracking is implemented; MLflow registry, DVC pipelines and cloud deployment are not implemented in this revision.
