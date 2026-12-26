from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200

def test_predict_valid():
    r = client.post("/predict", json={"values": [1.0] * 24})
    assert r.status_code == 200
    assert "prediction" in r.json()

def test_predict_invalid_length():
    r = client.post("/predict", json={"values": [1.0] * 10})
    assert r.status_code == 422