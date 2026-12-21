from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

VALID_INPUT = {
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
    "type": "M"
}


def test_home():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_valid_prediction():
    response = client.post("/predict", json=VALID_INPUT)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1, 2, 3, 4]
    assert "failure_type" in result


def test_invalid_machine_type():
    data = VALID_INPUT.copy()
    data["type"] = "X"

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_negative_tool_wear():
    data = VALID_INPUT.copy()
    data["tool_wear"] = -10

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_missing_field():
    data = VALID_INPUT.copy()
    del data["torque"]

    response = client.post("/predict", json=data)

    assert response.status_code == 422