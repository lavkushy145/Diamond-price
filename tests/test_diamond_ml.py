import json
import hashlib
import numpy as np
import pandas as pd
import pytest
from src.diamond_ml import FEATURES, TARGET, train, train_run, prepare
from application import create_app

@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    n = 80
    carat = rng.uniform(.2, 2.5, n)
    data = pd.DataFrame({
        "carat": carat, "depth": rng.uniform(55, 65, n), "table": rng.uniform(52, 65, n),
        "x": carat + 4, "y": carat + 4.1, "z": carat + 2,
        "cut": ["Ideal", "Good"] * 40, "color": ["D", "H"] * 40,
        "clarity": ["VS1", "SI1"] * 40,
        "price": 1000 + 3000 * carat + rng.normal(0, 30, n),
    })
    return pd.concat([data, data.iloc[:10]], ignore_index=True)

def test_group_isolation(sample):
    _, report, tr, te = train(sample)
    hashes = pd.util.hash_pandas_object(prepare(sample, True)[FEATURES], index=False)
    assert not set(hashes.iloc[tr]) & set(hashes.iloc[te])
    assert report["selected_model"] == min(report["cv"], key=lambda name: report["cv"][name]["mean_mae"])
    assert all(np.isfinite(v) for v in report["holdout"].values())

def test_holdout_label_change_does_not_change_training(sample):
    model, report, _, te = train(sample)
    changed = sample.copy()
    changed.loc[te, TARGET] += 10000
    replay, replay_report, _, new_te = train(changed)
    np.testing.assert_array_equal(te, new_te)
    assert report["cv"] == replay_report["cv"]
    assert report["selected_model"] == replay_report["selected_model"]
    np.testing.assert_allclose(model.predict(sample[FEATURES]), replay.predict(sample[FEATURES]))

def test_training_only_scaler(sample):
    model, _, tr, _ = train(sample)
    scaler = model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_[0], sample.iloc[tr]["carat"].mean())

@pytest.mark.parametrize("field,value", [("carat", -1), ("x", 0), ("cut", "invalid"), ("depth", float("inf")), ("table", None)])
def test_invalid_input(sample, field, value):
    bad = sample.iloc[:1][FEATURES].copy()
    bad[field] = value
    with pytest.raises(ValueError):
        prepare(bad)

def test_artifacts_and_api(sample, tmp_path):
    csv = tmp_path / "data.csv"
    sample.to_csv(csv, index=False)
    output = tmp_path / "run"
    train_run(csv, output)
    report = json.loads((output / "metrics.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset_sha256"] == hashlib.sha256(csv.read_bytes()).hexdigest()
    assert manifest["model_sha256"] == hashlib.sha256((output / "model.joblib").read_bytes()).hexdigest()
    assert report["train_rows"] + report["holdout_rows"] == len(sample)
    with pytest.raises(FileExistsError):
        train_run(csv, output)
    app = create_app(output / "model.joblib")
    client = app.test_client()
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    payload = sample.iloc[0][FEATURES].to_dict()
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert np.isfinite(response.json["predicted_price"])
    assert client.post("/predict", data=payload).status_code == 200
    assert client.post("/predict", json={"carat": -1}).status_code == 400
    assert client.post("/predict", json=[]).status_code == 400
    missing = create_app(tmp_path / "missing.joblib").test_client()
    assert missing.get("/health").status_code == 503
    assert missing.post("/predict", json=payload).status_code == 503
