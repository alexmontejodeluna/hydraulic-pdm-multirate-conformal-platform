"""Build and verify a tamper-evident SHA-256 hash-chained SQLite audit ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hydraulic_pdm_ai.config import LEDGER_PATH

GENESIS_HASH = "0" * 64


def _entry_hash(prev: str, seq: int, ev: str, payload_json: str) -> str:
    return hashlib.sha256(f"{prev}|{seq}|{ev}|{payload_json}".encode("utf-8")).hexdigest()


def build_audit_ledger(metrics: dict[str, Any], db_path: Path = LEDGER_PATH) -> dict[str, Any]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: list[tuple[str, dict[str, Any]]] = [
        (
            "DATASET_PROVENANCE",
            {
                "uci_id": 447,
                "doi": metrics["dataset"]["doi"],
                "raw_sha256": metrics["warehouse"]["raw_sha256"],
                "n_cycles": metrics["warehouse"]["n_cycles"],
                "total_samples": metrics["warehouse"]["total_samples"],
                "synthetic_rows": 0,
            },
        )
    ]
    for a in metrics["warehouse"]["sql_assertions"]:
        entries.append(("SQL_ASSERTION", a))
    for r in metrics["warehouse"]["regimes"]:
        entries.append(("REGIME_AUDIT", {"cooler_state": r["cooler_state"], "n_cycles": r["n_cycles"], "n_compound_ge2": r["n_compound_ge2"], "ts1_mean_c": r["ts1_mean_c"]}))
    for t_name, rows in metrics["benchmark"]["matrix"].items():
        for row in rows:
            entries.append(("BENCHMARK_RUN", {"target": t_name, **row}))
    for c in metrics["benchmark"]["conformal"]:
        entries.append(("CONFORMAL_SCHEME", c))
    for p in metrics["economics"]["hot_oil_policies"]:
        entries.append(("ECONOMICS_HOT_OIL", p))
    for p in metrics["economics"]["unstable_policies"]:
        entries.append(("ECONOMICS_UNSTABLE", p))
    for s in metrics["equity"]["compound_faults"]:
        entries.append(("COMPOUND_EQUITY", s))
    entries.append(("CASE_VALVE_RESCUE", {"cycle_code": metrics["explain"]["hot_oil_valve_rescue"]["cycle_code"], "aci_covers_true": metrics["explain"]["hot_oil_valve_rescue"]["aci_covers_true"]}))
    entries.append(("CASE_PUMP_TRAP", {"cycle_code": metrics["explain"]["cold_oil_pump_trap"]["cycle_code"], "aci_covers_true": metrics["explain"]["cold_oil_pump_trap"]["aci_covers_true"]}))
    entries.append(("SERVING_BUNDLE_HASH", {"sha256": metrics["serving_model_sha256"], "disclaimer": "EDUCATIONAL_NOT_ISO13849"}))

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE audit_chain (
                seq INTEGER PRIMARY KEY,
                created_utc TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT UNIQUE NOT NULL
            )
            """
        )
        prev = GENESIS_HASH
        for seq, (ev, payload) in enumerate(entries, start=1):
            p_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            h = _entry_hash(prev, seq, ev, p_json)
            cur.execute("INSERT INTO audit_chain VALUES (?, ?, ?, ?, ?, ?)", (seq, now_iso, ev, p_json, prev, h))
            prev = h
        conn.commit()
    finally:
        conn.close()

    return {"ledger_path": db_path.name, "row_count": len(entries), "head_hash": prev, "genesis_hash": GENESIS_HASH}


def verify_audit_ledger(db_path: Path = LEDGER_PATH) -> dict[str, Any]:
    if not db_path.exists():
        raise FileNotFoundError(f"Audit ledger missing: {db_path}")
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT seq, event_type, payload_json, prev_hash, entry_hash FROM audit_chain ORDER BY seq ASC").fetchall()
    finally:
        conn.close()

    prev = GENESIS_HASH
    for idx, (seq, ev, p_json, prev_hash, entry_hash) in enumerate(rows, start=1):
        if seq != idx or prev_hash != prev or entry_hash != _entry_hash(prev_hash, seq, ev, p_json):
            return {"valid": False, "row_count": len(rows), "error": f"Integrity error at seq={seq}"}
        prev = entry_hash
    return {"valid": True, "row_count": len(rows), "head_hash": prev}
