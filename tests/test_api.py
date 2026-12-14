"""Integration tests for all four FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app
from mmm_engine.config import DEMO_CSV_PATH


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["artifacts_loaded"] is True


def test_demo_metrics_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/demo/metrics")

    assert response.status_code == 200
    body = response.json()
    assert "channels" in body
    assert "saturation_curves" in body
    assert "adstock_profiles" in body
    assert "diagnostics" in body


def test_optimize_endpoint_returns_valid_allocation() -> None:
    payload = {
        "total_budget": 150000.0,
        "num_weeks": 4,
    }
    with TestClient(app) as client:
        response = client.post("/optimize", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["total_budget"] == 150000.0
    assert len(body["allocations"]) == 4
    assert body["optimal_projected_revenue"] >= body["current_projected_revenue"]


def test_optimize_endpoint_rejects_infeasible_bounds() -> None:
    payload = {
        "total_budget": 50000.0,
        "num_weeks": 4,
        "channel_bounds": {
            "spend_meta": {"min_spend": 40000.0, "max_spend": 60000.0},
            "spend_google": {"min_spend": 40000.0, "max_spend": 60000.0},
        },
    }
    with TestClient(app) as client:
        response = client.post("/optimize", json=payload)

    assert response.status_code == 400
    assert "Infeasible bounds" in response.json()["detail"]


def test_validate_csv_endpoint_accepts_demo_csv() -> None:
    csv_bytes = DEMO_CSV_PATH.read_bytes()
    with TestClient(app) as client:
        response = client.post(
            "/validate-csv",
            files={"file": ("demo_store_weekly.csv", csv_bytes, "text/csv")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["is_valid"] is True
    assert body["n_rows"] == 156


def test_validate_csv_endpoint_rejects_non_csv() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/validate-csv",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )

    assert response.status_code == 400