"""Load an explicitly trusted unified pipeline for local inference."""
from functools import lru_cache
from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd
from src.diamond_ml import FEATURES, prepare

@lru_cache(maxsize=2)
def load_pipeline(path):
    # joblib is executable deserialization: only load locally trained trusted files.
    return joblib.load(path)

class PredictPipeline:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("DIAMOND_MODEL", "ml_runs/local/model.joblib")).resolve()

    def predict(self, features):
        data = prepare(features, training=False)
        if not self.path.is_file():
            raise FileNotFoundError("Train a model and configure DIAMOND_MODEL.")
        result = np.asarray(load_pipeline(str(self.path)).predict(data), dtype=float)
        if not np.isfinite(result).all():
            raise ValueError("Model produced non-finite output")
        return result

class CustomData:
    def __init__(self, **values):
        self.values = values

    def get_data_as_dataframe(self):
        return prepare(pd.DataFrame([self.values]), training=False)[FEATURES]
