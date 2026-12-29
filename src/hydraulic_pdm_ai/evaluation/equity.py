"""Severity-level and compound-fault equity slices."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydraulic_pdm_ai.config import PUMP_CODES, PUMP_LABELS, VALVE_CODES, VALVE_LABELS
from hydraulic_pdm_ai.evaluation.benchmark import HydraulicBenchmarkArtifacts


def _fault_counts(ds, idxs: np.ndarray) -> np.ndarray:
    return (
        (ds.cooler[idxs] != 100).astype(int)
        + (ds.valve[idxs] != 100).astype(int)
        + (ds.pump[idxs] != 0).astype(int)
        + (ds.accum[idxs] != 130).astype(int)
    )


def run_equity_analysis(art: HydraulicBenchmarkArtifacts) -> dict[str, Any]:
    """Slice accuracy & ACI coverage by fault severity and compound fault count."""
    ds = art.ds

    # 1. Valve Hot-Oil by severity
    yh = art.valve_hot_y
    pred_shp = np.argmax(art.valve_hot_probs["T2_T3_shape_noDC"], axis=1)
    pred_all = np.argmax(art.valve_hot_probs["ALL_100Hz_raw"], axis=1)
    cov_aci = art.valve_hot_sets["shape_aci"][np.arange(len(yh)), yh]
    sz_aci = np.sum(art.valve_hot_sets["shape_aci"], axis=1)
    valve_severity: list[dict[str, Any]] = []
    for c, (code, lbl) in enumerate(zip(VALVE_CODES, VALVE_LABELS)):
        m = yh == c
        if not np.any(m):
            continue
        valve_severity.append(
            {
                "subsystem": "valve",
                "code": code,
                "label": lbl,
                "n_eval": int(np.sum(m)),
                "acc_all100_raw": round(float(np.mean(pred_all[m] == c)), 4),
                "acc_t23_shape": round(float(np.mean(pred_shp[m] == c)), 4),
                "aci_coverage": round(float(np.mean(cov_aci[m])), 4),
                "aci_mean_set_size": round(float(np.mean(sz_aci[m])), 3),
            }
        )

    # 2. Pump Cold-Oil by severity
    yp = art.pump_cold_y
    pp_t1 = np.argmax(art.pump_cold_probs["T1_1Hz_raw"], axis=1)
    pp_all = np.argmax(art.pump_cold_probs["ALL_100Hz_raw"], axis=1)
    pcov = art.pump_cold_sets["t1_aci"][np.arange(len(yp)), yp]
    psz = np.sum(art.pump_cold_sets["t1_aci"], axis=1)
    pump_severity: list[dict[str, Any]] = []
    for c, (code, lbl) in enumerate(zip(PUMP_CODES, PUMP_LABELS)):
        m = yp == c
        if not np.any(m):
            continue
        pump_severity.append(
            {
                "subsystem": "pump_leak",
                "code": code,
                "label": lbl,
                "n_eval": int(np.sum(m)),
                "acc_all100_raw": round(float(np.mean(pp_all[m] == c)), 4),
                "acc_t1_1hz": round(float(np.mean(pp_t1[m] == c)), 4),
                "aci_coverage": round(float(np.mean(pcov[m])), 4),
                "aci_mean_set_size": round(float(np.mean(psz[m])), 3),
            }
        )

    # 3. Compound faults (0, 1, 2, 3+) in Valve Hot-Oil (note: Cooler=3 already counts as 1 fault)
    fc_hot = _fault_counts(ds, art.valve_hot_idx)
    fc_cold = _fault_counts(ds, art.pump_cold_idx)
    compound_rows: list[dict[str, Any]] = []
    for bucket_lbl, fn in [("0 fallos", lambda x: x == 0), ("1 fallo", lambda x: x == 1), ("2 fallos", lambda x: x == 2), ("3+ fallos", lambda x: x >= 3)]:
        mh = fn(fc_hot)
        mc = fn(fc_cold)
        if not np.any(mh) and not np.any(mc):
            continue
        compound_rows.append(
            {
                "bucket": bucket_lbl,
                "hot_n": int(np.sum(mh)),
                "hot_valve_shape_acc": round(float(np.mean(pred_shp[mh] == yh[mh])), 4) if np.any(mh) else None,
                "hot_valve_aci_cov": round(float(np.mean(cov_aci[mh])), 4) if np.any(mh) else None,
                "cold_n": int(np.sum(mc)),
                "cold_pump_t1_acc": round(float(np.mean(pp_t1[mc] == yp[mc])), 4) if np.any(mc) else None,
                "cold_pump_all100_acc": round(float(np.mean(pp_all[mc] == yp[mc])), 4) if np.any(mc) else None,
            }
        )

    return {
        "valve_hot_severity": valve_severity,
        "pump_cold_severity": pump_severity,
        "compound_faults": compound_rows,
    }
