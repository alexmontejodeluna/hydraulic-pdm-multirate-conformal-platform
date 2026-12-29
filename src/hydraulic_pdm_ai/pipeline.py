"""End-to-end orchestration and offline artifact verification."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from hydraulic_pdm_ai.config import (
    ASSETS_DIR,
    BENCHMARK_CSV_PATH,
    DISCLAIMER_TEXT,
    DOSSIER_PATH,
    LEDGER_PATH,
    METRICS_PATH,
    RESULTS_DIR,
    SAMPLE_CSV_PATH,
    SAMPLE_CYCLE_PATH,
    SERVING_MODEL_PATH,
    STUDIO_HTML_PATH,
    UCI_CITATION,
    UCI_DOI,
    UCI_LICENSE,
    UCI_URL,
)
from hydraulic_pdm_ai.data.loader import (
    build_medallion_warehouse,
    export_sample_files,
    load_uci447_dataset,
)
from hydraulic_pdm_ai.evaluation.benchmark import run_benchmark_suite
from hydraulic_pdm_ai.evaluation.economics import run_economics_analysis
from hydraulic_pdm_ai.evaluation.equity import run_equity_analysis
from hydraulic_pdm_ai.evaluation.explain import run_explain_and_case_studies
from hydraulic_pdm_ai.governance.dossier import write_dossier
from hydraulic_pdm_ai.governance.ledger import build_audit_ledger, verify_audit_ledger
from hydraulic_pdm_ai.reporting.charts import generate_all_charts
from hydraulic_pdm_ai.web.studio_builder import build_offline_studio


def _write_csv(metrics: dict[str, Any], path: Path = BENCHMARK_CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target", "feature_key", "model_family", "n_features", "random_acc", "hot_oil_acc", "cold_oil_acc", "unstable_acc"])
        for t_name, rows in metrics["benchmark"]["matrix"].items():
            for r in rows:
                w.writerow([t_name, r["feature_key"], r["model_family"], r["n_features"], r["random_acc"], r["hot_oil_acc"], r["cold_oil_acc"], r["unstable_acc"]])


def run_all() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_uci447_dataset()
    wh = build_medallion_warehouse(ds)
    art = run_benchmark_suite(ds)
    eco = run_economics_analysis(art)
    eq = run_equity_analysis(art)
    ex = run_explain_and_case_studies(art)

    export_sample_files(ds, SAMPLE_CSV_PATH, SAMPLE_CYCLE_PATH, preferred_cycle_code=ex["hot_oil_valve_rescue"]["cycle_code"])

    bundle = {
        "valve": {
            "feature_set": "T2_T3_shape_noDC (72)",
            "scaler": art.valve_serving_scaler.to_dict(),
            "model": art.valve_serving_model.to_dict(),
            "aci_q_hat": round(art.valve_aci_q_hat, 8),
            "aci_alpha_t": round(art.valve_aci_alpha_t, 8),
        },
        "pump": {
            "feature_set": "T1_1Hz_raw (64)",
            "scaler": art.pump_serving_scaler.to_dict(),
            "model": art.pump_serving_model.to_dict(),
            "aci_q_hat": round(art.pump_aci_q_hat, 8),
            "aci_alpha_t": round(art.pump_aci_alpha_t, 8),
        },
        "disclaimer": DISCLAIMER_TEXT,
    }
    b_bytes = json.dumps(bundle, indent=2).encode("utf-8")
    SERVING_MODEL_PATH.write_bytes(b_bytes)
    b_sha = hashlib.sha256(b_bytes).hexdigest()

    metrics: dict[str, Any] = {
        "version": "1.0.0",
        "author": "Alejandro Montejo de Luna",
        "dataset": {
            "name": "UCI ML Repository #447 — Condition Monitoring of Hydraulic Systems",
            "url": UCI_URL,
            "doi": UCI_DOI,
            "license": UCI_LICENSE,
            "citation": UCI_CITATION,
            "synthetic_rows": 0,
        },
        "disclaimer": DISCLAIMER_TEXT,
        "warehouse": wh,
        "benchmark": art.summary,
        "economics": eco,
        "equity": eq,
        "explain": ex,
        "serving_model_sha256": b_sha,
    }
    metrics["audit_ledger"] = build_audit_ledger(metrics, LEDGER_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(metrics, BENCHMARK_CSV_PATH)
    write_dossier(metrics, DOSSIER_PATH)
    generate_all_charts(metrics, ASSETS_DIR)
    build_offline_studio(metrics, STUDIO_HTML_PATH)
    return metrics


def verify_saved_artifacts() -> dict[str, Any]:
    required = [
        METRICS_PATH, SERVING_MODEL_PATH, BENCHMARK_CSV_PATH, LEDGER_PATH,
        DOSSIER_PATH, STUDIO_HTML_PATH, SAMPLE_CSV_PATH, SAMPLE_CYCLE_PATH,
        ASSETS_DIR / "hydraulic_multirate_thermal_paradox.png",
        ASSETS_DIR / "hydraulic_conformal_and_pdm_cost.png",
        ASSETS_DIR / "hydraulic_sensors_and_cases.png",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return {"ok": False, "missing": missing}
    led = verify_audit_ledger(LEDGER_PATH)
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    sha_ok = hashlib.sha256(SERVING_MODEL_PATH.read_bytes()).hexdigest() == m.get("serving_model_sha256")
    sql_ok = all(a["passed"] for a in m["warehouse"]["sql_assertions"])
    return {
        "ok": bool(led["valid"] and sha_ok and sql_ok and led["row_count"] >= 50),
        "n_cycles": m["warehouse"]["n_cycles"],
        "sql_assertions_passed": sum(1 for a in m["warehouse"]["sql_assertions"] if a["passed"]),
        "ledger": led,
        "serving_sha_match": sha_ok,
    }
