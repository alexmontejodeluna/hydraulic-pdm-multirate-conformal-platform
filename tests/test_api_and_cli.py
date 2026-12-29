"""Offline FastAPI (15 endpoints) and CLI tests."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from hydraulic_pdm_ai.api.app import app
from hydraulic_pdm_ai.cli.main import main as cli_main
from hydraulic_pdm_ai.config import SAMPLE_CYCLE_PATH


def test_all_14_get_endpoints_return_200() -> None:
    client = TestClient(app)
    for path in [
        "/health", "/metadata", "/summary", "/regimes", "/benchmark",
        "/ablation", "/conformal", "/economics", "/equity/severity",
        "/equity/compound", "/sensors/importance", "/case-studies",
        "/audit/ledger", "/audit/assertions",
    ]:
        r = client.get(path)
        assert r.status_code == 200, f"{path}: {r.status_code}"
    assert client.get("/audit/ledger").json()["verification"]["valid"] is True
    assert len(client.get("/regimes").json()) == 3


def test_predict_cycle_endpoint_scores_sample() -> None:
    client = TestClient(app)
    cyc = json.loads(SAMPLE_CYCLE_PATH.read_text(encoding="utf-8"))
    r = client.post(
        "/predict/cycle",
        json={
            "t23_shape_features": cyc["t23_shape_features"],
            "t1_raw_features": cyc["t1_raw_features"],
            "cycle_code": cyc["cycle_code"],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["cycle_code"] == cyc["cycle_code"]
    assert len(body["valve_t23_shape"]["probabilities"]) == 4
    assert len(body["pump_t1_1hz"]["probabilities"]) == 3
    assert "DISCLAIMER" in body["disclaimer"]


def test_cli_verify_saved_and_score() -> None:
    assert cli_main(["verify-saved"]) == 0
    assert cli_main(["score", str(SAMPLE_CYCLE_PATH)]) == 0
