"""Request validation and prediction response tests for the FastAPI app."""
from fastapi.testclient import TestClient

import api.main as api

client = TestClient(api.app)
VALID_PAYLOAD = {
    "households_served": 1200,
    "commercial_units": 45,
    "days_since_collection": 2,
    "previous_fill_level": 54.5,
    "footfall_index": 62.0,
    "recycling_participation": 35.0,
    "rainfall": 8.0,
    "public_event": 0,
}


def test_valid_prediction_request() -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["predicted_collection_volume_m3"], float)
    assert body["unit"] == "m3"


def test_negative_households_are_rejected() -> None:
    payload = {**VALID_PAYLOAD, "households_served": -1}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_recycling_above_80_is_rejected() -> None:
    payload = {**VALID_PAYLOAD, "recycling_participation": 81}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
