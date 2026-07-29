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


def test_feedback_updates_circuit_and_calibration():
    with TestClient(app) as client:
        resp = client.post(
            "/feedback",
            json={
                "model": "nano-8b",
                "success": True,
                "observed_latency_ms": 150,
                "predicted_latency_ms": 100,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["circuit_state"] == "closed"
        assert body["latency_factor"] is not None
        assert body["latency_factor"] > 1.0


def test_feedback_unknown_model_404s():
    with TestClient(app) as client:
        resp = client.post(
            "/feedback", json={"model": "no-such-model", "success": True}
        )
        assert resp.status_code == 404


def test_feedback_failures_trip_circuit_and_router_avoids_model():
    with TestClient(app) as client:
        for _ in range(5):
            client.post("/feedback", json={"model": "nano-8b", "success": False})
        ops = client.get("/ops").json()
        assert ops["circuits"]["nano-8b"] == "open"
        # A trivial prompt would normally go to nano-8b; it must route around.
        decision = client.post("/route", json={"prompt": "hi"}).json()
        assert decision["selected_model"] != "nano-8b"
        # Recover so later tests see a clean state.
        client.post("/feedback", json={"model": "nano-8b", "success": True})


def test_ops_endpoint_reports_state():
    with TestClient(app) as client:
        resp = client.get("/ops")
        assert resp.status_code == 200
        body = resp.json()
        assert "circuits" in body
        assert "latency_calibration" in body
        assert "budget" in body
