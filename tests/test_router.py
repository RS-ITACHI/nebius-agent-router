from fastapi.testclient import TestClient
import app as mod

client = TestClient(mod.app)


def test_routing_and_circuit_breaker():
    # Reset state
    for k in mod.BREAKER_FAILURES:
        mod.BREAKER_FAILURES[k] = 0

    cheap = client.post("/api/route", json={"prompt": "Hi there", "priority": "cost"})
    assert cheap.status_code == 200
    assert cheap.json()["tier"] == "fast"

    qual = client.post("/api/route", json={"prompt": "Prove the convergence bound", "priority": "quality"})
    assert qual.status_code == 200
    assert qual.json()["tier"] == "reasoning"

    # Trip DeepSeek-R1 circuit breaker (3 failures) and verify automatic fallback
    for _ in range(3):
        rep = client.post("/api/breaker/report", json={"model_id": "deepseek-ai/DeepSeek-R1", "failed": True})
        assert rep.status_code == 200
    assert rep.json()["circuit_open"] is True

    fb = client.post("/api/route", json={"prompt": "Prove again", "priority": "quality"})
    assert fb.status_code == 200
    assert fb.json()["selected_model"] != "deepseek-ai/DeepSeek-R1"
