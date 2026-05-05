"""Tests de la API FastAPI con mock del modelo."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    with patch("api.predictor.predictor") as mock_pred:
        mock_pred.is_ready.return_value = True
        mock_pred.version = "1"
        mock_pred.run_id = "abc123"
        mock_pred.model_name = "ec-omnicanal-propensity"
        mock_pred.metrics = {"auc_roc": 0.82, "ks_statistic": 0.45}
        mock_pred.predict_proba.return_value = np.array([0.73])

        from api.main import app
        yield TestClient(app)


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_version" in data


def test_model_info(client):
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "auc_roc" in data["metrics"]


def test_predict_single(client):
    payload = {
        "client": {
            "tea": 25.0,
            "ingreso_neto": 2000.0,
            "monto": 15000.0,
            "grp_campecs06m": "G4",
        },
        "margin_factor": 0.30,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["propensity_score"] <= 1.0
    assert data["tlv_score"] >= 0.0
    assert data["segment"] in ["Diamante", "Potencial", "Premium Durmiente", "Bajo Retorno"]
    assert data["priority"] in [1, 2, 3, 4]


def test_predict_batch(client):
    with patch("api.predictor.predictor") as mock_pred:
        mock_pred.is_ready.return_value = True
        mock_pred.version = "1"
        mock_pred.predict_proba.return_value = np.array([0.73, 0.12])

        from api.main import app
        test_client = TestClient(app)
        payload = {
            "clients": [
                {"tea": 25.0, "monto": 15000.0},
                {"tea": 50.0, "monto": 5000.0},
            ],
            "margin_factor": 0.30,
        }
        resp = test_client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["n_clients"] == 2
        assert len(data["predictions"]) == 2
