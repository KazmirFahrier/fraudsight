"""The API must build the same features as training, and refuse impossible payments."""
import joblib
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from src import serve
from src.data import make_synthetic
from src.train import FEATURES, engineer, train_and_evaluate

GOOD = {"card_id": 1, "ts": "2026-01-20T03:00:00Z", "amount": 950.0,
        "history": [{"ts": "2026-01-19T20:00:00Z", "amount": 40.0}]}


@pytest.fixture(scope="module")
def raw():
    return make_synthetic(n=8_000, n_cards=400, fraud_rate=0.02, seed=1)


@pytest.fixture()
def client(raw, tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    artifact = train_and_evaluate(engineer(raw), n_boot=20)["artifact"]
    joblib.dump(artifact, tmp_path / "models/fraudsight_pipeline.joblib")
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "_artifact", None)
    monkeypatch.delenv("FRAUD_THRESHOLD", raising=False)
    client = TestClient(serve.app)
    client.artifact = artifact
    return client


def test_api_features_equal_training_features(raw):
    trained = engineer(raw)
    for i in [7_999, 7_000, 5_000]:
        row = trained.iloc[i]
        card = raw[(raw["card_id"] == row["card_id"]) & (raw["ts"] < row["ts"])]
        payment = serve.Payment(
            card_id=int(row["card_id"]), ts=row["ts"].tz_localize("UTC"), amount=row["amount"],
            history=[{"ts": t.tz_localize("UTC"), "amount": a} for t, a in zip(card["ts"], card["amount"])])
        np.testing.assert_allclose(serve.to_features(payment).iloc[0].to_numpy(float),
                                   row[FEATURES].to_numpy(float))


def test_predict_uses_the_threshold_saved_with_the_model(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["threshold"] == client.artifact["threshold"]
    assert body["decision"] == ("review" if body["score"] >= body["threshold"] else "approve")


@pytest.mark.parametrize("change", [{"amount": -5}, {"amount": 0}, {"ts": "2026-01-20T03:00:00"},
                                    {"ts": "2026-01-20T99:00:00Z"}])
def test_impossible_payments_are_refused(client, change):
    assert client.post("/predict", json={**GOOD, **change}).status_code == 422


def test_model_with_other_features_is_refused(client):
    path = serve.ROOT / "models/fraudsight_pipeline.joblib"
    joblib.dump({**client.artifact, "features": FEATURES + ["V1"]}, path)
    with pytest.raises(RuntimeError, match="Kaggle"):
        serve.get_artifact()
