from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

VALID_DATA = {
    "CreditScore": 650,
    "Gender": 0,
    "Age": 42,
    "Tenure": 3,
    "Balance": 50000.0,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 75000.0,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid():
    response = client.post("/predict", json=VALID_DATA)
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


def test_predict_invalid_type():
    data = VALID_DATA.copy()
    data["Age"] = "bonjour"

    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_invalid_age():
    data = VALID_DATA.copy()
    data["Age"] = -10

    response = client.post("/predict", json=data)
    assert response.status_code == 422


def test_predict_missing_feature():
    data = VALID_DATA.copy()
    del data["Age"]

    response = client.post("/predict", json=data)
    assert response.status_code == 422
