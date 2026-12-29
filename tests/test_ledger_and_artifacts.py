"""Offline SHA-256 ledger, charts, dossier, and zero-CDN Studio tests."""

from __future__ import annotations

from hydraulic_pdm_ai.config import ASSETS_DIR, DOSSIER_PATH, LEDGER_PATH, STUDIO_HTML_PATH
from hydraulic_pdm_ai.governance.ledger import verify_audit_ledger
from hydraulic_pdm_ai.pipeline import verify_saved_artifacts


def test_audit_ledger_hash_chain_valid() -> None:
    res = verify_audit_ledger(LEDGER_PATH)
    assert res["valid"] is True
    assert res["row_count"] >= 50


def test_verify_saved_artifacts_passes() -> None:
    res = verify_saved_artifacts()
    assert res["ok"] is True
    assert res["sql_assertions_passed"] == 8
    assert res["serving_sha_match"] is True


def test_charts_dossier_and_zero_cdn_studio() -> None:
    for name in (
        "hydraulic_multirate_thermal_paradox.png",
        "hydraulic_conformal_and_pdm_cost.png",
        "hydraulic_sensors_and_cases.png",
    ):
        p = ASSETS_DIR / name
        assert p.exists() and p.stat().st_size > 40000
    assert "DISCLAIMER" in DOSSIER_PATH.read_text(encoding="utf-8")
    html = STUDIO_HTML_PATH.read_text(encoding="utf-8")
    assert "https://cdn" not in html and "unpkg.com" not in html and "googleapis.com" not in html
    assert "Simulador Interactivo ISO 17359" in html
