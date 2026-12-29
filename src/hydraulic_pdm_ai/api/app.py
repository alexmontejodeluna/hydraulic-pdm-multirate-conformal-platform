"""FastAPI application for Hydraulic Multi-Rate PdM & Online Conformal Platform."""

from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hydraulic_pdm_ai import __author__, __version__
from hydraulic_pdm_ai.config import (
    DISCLAIMER_TEXT,
    LEDGER_PATH,
    METRICS_PATH,
    PUMP_CODES,
    RECALIBRATION_SET_SIZE_THRESHOLD,
    SERVING_MODEL_PATH,
    VALVE_CODES,
)
from hydraulic_pdm_ai.governance.ledger import verify_audit_ledger
from hydraulic_pdm_ai.models.preprocessing import SignedLogStandardScaler
from hydraulic_pdm_ai.models.softmax import MulticlassSoftmax

app = FastAPI(
    title="Hydraulic Multi-Rate PdM & Online Conformal API",
    version=__version__,
    description=DISCLAIMER_TEXT,
)


class CycleRequest(BaseModel):
    t23_shape_features: list[float] = Field(..., min_length=72, max_length=72)
    t1_raw_features: list[float] = Field(..., min_length=64, max_length=64)
    cycle_code: str | None = Field(default="API-CYCLE")


@lru_cache(maxsize=1)
def _load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="metrics.json not found")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    if not SERVING_MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="serving_model.json not found")
    raw = json.loads(SERVING_MODEL_PATH.read_text(encoding="utf-8"))
    return {
        "valve_sc": SignedLogStandardScaler.from_dict(raw["valve"]["scaler"]),
        "valve_m": MulticlassSoftmax.from_dict(raw["valve"]["model"]),
        "valve_q": float(raw["valve"]["aci_q_hat"]),
        "valve_alpha": float(raw["valve"]["aci_alpha_t"]),
        "pump_sc": SignedLogStandardScaler.from_dict(raw["pump"]["scaler"]),
        "pump_m": MulticlassSoftmax.from_dict(raw["pump"]["model"]),
        "pump_q": float(raw["pump"]["aci_q_hat"]),
        "pump_alpha": float(raw["pump"]["aci_alpha_t"]),
    }


def _score_one(x: list[float], sc: SignedLogStandardScaler, m: MulticlassSoftmax, q_hat: float, codes: list[int]) -> dict[str, Any]:
    arr = np.asarray(x, dtype=np.float64).reshape(1, -1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite input feature detected")
    probs = m.predict_proba(sc.transform(arr))[0]
    pred_i = int(np.argmax(probs))
    mask = (1.0 - probs) <= q_hat
    if not np.any(mask):
        mask[pred_i] = True
    c_set = [codes[i] for i in range(len(codes)) if mask[i]]
    sz = len(c_set)
    return {
        "predicted_code": codes[pred_i],
        "probabilities": {str(codes[i]): round(float(probs[i]), 5) for i in range(len(codes))},
        "conformal_set": c_set,
        "set_size": sz,
        "recalibration_alert": sz > RECALIBRATION_SET_SIZE_THRESHOLD,
        "routing": "AUTO_ACCEPT_SINGLETON" if sz == 1 else "ROUTE_HITL_INSPECTION",
    }


def score_cycle_payload(payload: dict[str, Any]) -> dict[str, Any]:
    b = _load_bundle()
    valve_out = _score_one(payload["t23_shape_features"], b["valve_sc"], b["valve_m"], b["valve_q"], VALVE_CODES)
    pump_out = _score_one(payload["t1_raw_features"], b["pump_sc"], b["pump_m"], b["pump_q"], PUMP_CODES)
    return {
        "cycle_code": payload.get("cycle_code", "CLI-CYCLE"),
        "valve_t23_shape": valve_out,
        "pump_t1_1hz": pump_out,
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__, "author": __author__}


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    m = _load_metrics()
    return {"dataset": m["dataset"], "author": __author__, "version": __version__, "disclaimer": DISCLAIMER_TEXT}


@app.get("/summary")
def summary() -> dict[str, Any]:
    m = _load_metrics()
    return {
        "n_cycles": m["warehouse"]["n_cycles"],
        "total_samples": m["warehouse"]["total_samples"],
        "paradox_highlights": m["benchmark"]["paradox_highlights"],
        "hot_oil_savings_pct": m["economics"]["hot_oil_savings_pct"],
        "ledger_rows": m["audit_ledger"]["row_count"],
    }


@app.get("/regimes")
def regimes() -> list[dict[str, Any]]:
    return _load_metrics()["warehouse"]["regimes"]


@app.get("/benchmark")
def benchmark() -> dict[str, Any]:
    return _load_metrics()["benchmark"]


@app.get("/ablation")
def ablation() -> dict[str, Any]:
    return _load_metrics()["benchmark"]["matrix"]


@app.get("/conformal")
def conformal() -> list[dict[str, Any]]:
    return _load_metrics()["benchmark"]["conformal"]


@app.get("/economics")
def economics() -> dict[str, Any]:
    return _load_metrics()["economics"]


@app.get("/equity/severity")
def equity_severity() -> dict[str, Any]:
    eq = _load_metrics()["equity"]
    return {"valve_hot_severity": eq["valve_hot_severity"], "pump_cold_severity": eq["pump_cold_severity"]}


@app.get("/equity/compound")
def equity_compound() -> list[dict[str, Any]]:
    return _load_metrics()["equity"]["compound_faults"]


@app.get("/sensors/importance")
def sensors_importance() -> dict[str, Any]:
    ex = _load_metrics()["explain"]
    return {"valve": ex["valve_sensor_importance"], "pump": ex["pump_sensor_importance"]}


@app.get("/case-studies")
def case_studies() -> dict[str, Any]:
    ex = _load_metrics()["explain"]
    return {"hot_oil_valve_rescue": ex["hot_oil_valve_rescue"], "cold_oil_pump_trap": ex["cold_oil_pump_trap"]}


@app.get("/audit/ledger")
def audit_ledger() -> dict[str, Any]:
    ver = verify_audit_ledger(LEDGER_PATH)
    conn = sqlite3.connect(str(LEDGER_PATH))
    try:
        tail = conn.execute("SELECT seq, event_type, entry_hash FROM audit_chain ORDER BY seq DESC LIMIT 5").fetchall()
    finally:
        conn.close()
    return {"verification": ver, "recent_entries": [{"seq": r[0], "event_type": r[1], "entry_hash": r[2]} for r in tail]}


@app.get("/audit/assertions")
def audit_assertions() -> list[dict[str, Any]]:
    return _load_metrics()["warehouse"]["sql_assertions"]


@app.post("/predict/cycle")
def predict_cycle(req: CycleRequest) -> dict[str, Any]:
    try:
        return score_cycle_payload(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
