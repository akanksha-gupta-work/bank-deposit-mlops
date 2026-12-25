import json
from fastapi.testclient import TestClient
from app import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200


def test_predict_one_customer():
    with open("one_customer.json") as f:
        customer = json.load(f)
    with TestClient(app) as client:
        r = client.post("/predict", json=customer)
        assert r.status_code == 200
        body = r.json()
        probs = [v for v in body.values() if isinstance(v, float)]
        # Same probability as the notebook, Docker and Kubernetes
        assert any(abs(p - 0.3957) < 0.001 for p in probs)


def test_predict_bad_input_gives_422():
    with TestClient(app) as client:
        r = client.post("/predict", json={"age": "not a number"})
        assert r.status_code == 422