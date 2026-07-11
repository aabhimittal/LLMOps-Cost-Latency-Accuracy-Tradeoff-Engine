from fastapi.testclient import TestClient

from router.app import app


def test_route_endpoint_returns_decision():
    with TestClient(app) as client:
        resp = client.post("/route", json={"prompt": "What is the capital of Japan?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["selected_model"]
        assert "complexity_tier" in body
        assert "retrieval_depth" in body
        assert isinstance(body["candidates"], list)


def test_route_rejects_empty_prompt():
    with TestClient(app) as client:
        resp = client.post("/route", json={"prompt": "  "})
        assert resp.status_code == 422


def test_models_endpoint_lists_catalog():
    with TestClient(app) as client:
        resp = client.get("/models")
        assert resp.status_code == 200
        assert resp.json()["count"] >= 1


def test_health_and_ready():
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200


def test_metrics_endpoint_exposes_prometheus():
    with TestClient(app) as client:
        client.post("/route", json={"prompt": "hello"})
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "router_requests_total" in resp.text
