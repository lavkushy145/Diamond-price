"""Reproducible regression with group-isolated evaluation."""
import hashlib
import json
from pathlib import Path
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
CATEGORIES = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": list("DEFGHIJ"),
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
FEATURES = NUMERIC + list(CATEGORIES)
TARGET = "price"
SEED = 42

def prepare(frame, training=False):
    required = FEATURES + ([TARGET] if training else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Missing fields: " + ", ".join(sorted(missing)))
    data = frame[required].copy()
    for name in NUMERIC + ([TARGET] if training else []):
        raw = data[name]
        col = pd.to_numeric(raw, errors="coerce").astype(float)
        if (raw.notna() & col.isna()).any() or np.isinf(col).any():
            raise ValueError(f"Invalid numeric value: {name}")
        if (col < 0).any() or (name in ("carat", TARGET) and (col <= 0).any()):
            raise ValueError(f"Out-of-range value: {name}")
        if not training and col.isna().any():
            raise ValueError(f"Missing numeric value: {name}")
        if not training and name in ("depth", "table", "x", "y", "z") and (col <= 0).any():
            raise ValueError(f"{name} must be positive")
        data[name] = col
    for name, allowed in CATEGORIES.items():
        col = data[name].map(lambda x: str(x).strip() if pd.notna(x) else np.nan)
        if (col.notna() & ~col.isin(allowed)).any() or (not training and col.isna().any()):
            raise ValueError(f"Invalid category: {name}")
        data[name] = col
    if training and (data[TARGET].isna().any() or len(data) < 30 or data[FEATURES].isna().all().any()):
        raise ValueError("Training needs at least 30 rows, valid targets and observed features.")
    return data

def make_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=list(CATEGORIES.values()), handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, list(CATEGORIES))])
    return Pipeline([("preprocess", prep), ("model", model)])

def metrics(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred, force_finite=True))}

def train(frame, seed=SEED):
    data = prepare(frame, training=True)
    X, y = data[FEATURES], data[TARGET]
    # Identical observed feature vectors cannot cross partitions or CV folds.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    if len(np.unique(groups)) < 10:
        raise ValueError("At least ten distinct feature groups are required.")
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, groups))
    if len(te) < 2 or len(np.unique(groups[tr])) < 5:
        raise ValueError("Insufficient independent groups for evaluation.")
    models = {
        "median": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=1.0),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=31, l2_regularization=1.0,
            random_state=seed, early_stopping=False
        ),
    }
    cv = GroupKFold(n_splits=5)
    scores = {}
    for name, model in models.items():
        folds = -cross_val_score(make_pipeline(model), X.iloc[tr], y.iloc[tr],
            groups=groups[tr], cv=cv, scoring="neg_mean_absolute_error", error_score="raise", n_jobs=1)
        scores[name] = {"mean_mae": float(folds.mean()), "std_mae": float(folds.std()), "fold_mae": folds.tolist()}
    winner = min(scores, key=lambda name: scores[name]["mean_mae"])
    fitted = make_pipeline(models[winner]).fit(X.iloc[tr], y.iloc[tr])
    baseline = make_pipeline(DummyRegressor(strategy="median")).fit(X.iloc[tr], y.iloc[tr])
    report = {"selected_model": winner, "cv": scores, "holdout": metrics(y.iloc[te], fitted.predict(X.iloc[te])),
        "baseline_holdout": metrics(y.iloc[te], baseline.predict(X.iloc[te])),
        "train_rows": len(tr), "holdout_rows": len(te), "train_groups": len(np.unique(groups[tr])),
        "holdout_groups": len(np.unique(groups[te])), "seed": seed}
    return fitted, report, tr, te

def train_run(csv_path, output, max_rows=None, seed=SEED):
    csv_path, output = Path(csv_path), Path(output)
    raw = csv_path.read_bytes()
    from io import BytesIO
    frame = pd.read_csv(BytesIO(raw))
    source_rows = len(frame)
    if max_rows is not None:
        if max_rows < 30:
            raise ValueError("max_rows must be at least 30")
        frame = frame.sample(n=min(max_rows, len(frame)), random_state=seed).reset_index(drop=True)
    model, report, _, _ = train(frame, seed=seed)
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "model.joblib"
    joblib.dump(model, model_path)
    manifest = {"schema_version": 1, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_rows": source_rows, "evaluated_rows": len(frame), "max_rows": max_rows,
        "features": FEATURES, "target": TARGET, "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "joblib": joblib.__version__, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return report
