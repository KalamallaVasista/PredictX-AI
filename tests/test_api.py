
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def create_valid_history():
    sensor_fields = [
        "sensor_2", "sensor_3", "sensor_4",
        "sensor_6", "sensor_7", "sensor_8",
        "sensor_9", "sensor_11", "sensor_12",
        "sensor_13", "sensor_14", "sensor_15",
        "sensor_17", "sensor_20", "sensor_21"
    ]

    history = []

    for cycle in range(1, 6):
        reading = {
            "engine_id": 1,
            "cycle": cycle,
            "setting_1": 0.1,
            "setting_2": 0.2
        }

        for index, sensor in enumerate(sensor_fields):
            reading[sensor] = float(index + cycle)

        history.append(reading)

    return history


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_successful_prediction(client):
    response = client.post(
        "/predict",
        json={"history": create_valid_history()}
    )

    assert response.status_code == 200
    assert response.json()["engine_id"] == 1
    assert response.json()["predicted_rul_cycles"] >= 0


def test_insufficient_history(client):
    history = create_valid_history()[:4]

    response = client.post(
        "/predict",
        json={"history": history}
    )

    assert response.status_code == 422


def test_different_engine_ids(client):
    history = create_valid_history()
    history[4]["engine_id"] = 2

    response = client.post(
        "/predict",
        json={"history": history}
    )

    assert response.status_code == 400


def test_duplicate_cycles(client):
    history = create_valid_history()
    history[4]["cycle"] = 4

    response = client.post(
        "/predict",
        json={"history": history}
    )

    assert response.status_code == 400
