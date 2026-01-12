from fastapi.testclient import TestClient
import sys
import os
sys.path.append(os.path.abspath("src"))

from api import app


client = TestClient(app)


# -------------------------
# TEST 1: Health endpoint
# -------------------------
def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# -------------------------
# TEST 2: Valid prediction
# -------------------------
def test_predict_valid_input():
    payload = {
        "amount": 5000,
        "hour": 14,
        "day_of_week": 2,
        "distance_from_home": 12.5,
        "merchant_category": "electronics"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    data = response.json()
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert "reasoning" in data
    assert "prediction_time_ms" in data


# -------------------------
# TEST 3: Invalid input
# -------------------------
def test_predict_invalid_input():
    payload = {
        "amount": -100,     # ❌ invalid
        "hour": 30,        # ❌ invalid
        "day_of_week": 10, # ❌ invalid
        "distance_from_home": -5,  # ❌ invalid
        "merchant_category": "electronics"
    }

    response = client.post("/predict", json=payload)

    # FastAPI validation error
    assert response.status_code == 422
