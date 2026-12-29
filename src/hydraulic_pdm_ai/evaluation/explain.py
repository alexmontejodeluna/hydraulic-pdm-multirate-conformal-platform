"""17-sensor grouped permutation importance & real Hot-Oil/Cold-Oil rescue case studies."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydraulic_pdm_ai.config import (
    ALL_SENSORS,
    FEATURES_PER_SENSOR,
    PUMP_CODES,
    RANDOM_SEED,
    SENSOR_TIER_MAP,
    TIER1_1HZ,
    TIER2_10HZ,
    TIER3_100HZ,
    VALVE_CODES,
)
from hydraulic_pdm_ai.evaluation.benchmark import HydraulicBenchmarkArtifacts
from hydraulic_pdm_ai.models.preprocessing import SignedLogStandardScaler
from hydraulic_pdm_ai.models.softmax import MulticlassSoftmax


def _encode(arr: np.ndarray, codes: list[int]) -> np.ndarray:
    m = {c: i for i, c in enumerate(codes)}
    return np.array([m[int(v)] for v in arr], dtype=np.int64)


def _group_perm_importance(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    sensors: list[str],
    n_classes: int,
    seed: int = RANDOM_SEED,
    n_repeats: int = 3,
) -> tuple[float, list[dict[str, Any]]]:
    sc = SignedLogStandardScaler().fit(X_tr)
    Z_tr, Z_te = sc.transform(X_tr), sc.transform(X_te)
    clf = MulticlassSoftmax(n_classes=n_classes, l2=1e-2, lr=0.35, max_iter=350, class_balanced=True).fit(Z_tr, y_tr)
    base_acc = float(np.mean(clf.predict(Z_te) == y_te))
    rng = np.random.default_rng(seed)
    n_te = len(y_te)
    rows: list[dict[str, Any]] = []
    for pos, s in enumerate(sensors):
        cols = list(range(pos * FEATURES_PER_SENSOR, (pos + 1) * FEATURES_PER_SENSOR))
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(n_te)
            Zp = Z_te.copy()
            Zp[:, cols] = Z_te[perm][:, cols]
            drops.append((base_acc - float(np.mean(clf.predict(Zp) == y_te))) * 100.0)
        rows.append(
            {
                "sensor_id": s,
                "tier": SENSOR_TIER_MAP[s],
                "accuracy_drop_pp": round(float(np.mean(drops)), 3),
                "std_pp": round(float(np.std(drops)), 3),
            }
        )
    rows.sort(key=lambda r: r["accuracy_drop_pp"], reverse=True)
    return base_acc, rows


def run_explain_and_case_studies(art: HydraulicBenchmarkArtifacts) -> dict[str, Any]:
    """Compute grouped sensor permutation importance and pick 2 real rescue cases."""
    ds = art.ds
    y_valve = _encode(ds.valve, VALVE_CODES)
    y_pump = _encode(ds.pump, PUMP_CODES)

    # 1. Valve Hot-Oil (all 17 sensors using DC-stripped shape features)
    m_hot_tr, m_hot_te = ds.cooler != 3, ds.cooler == 3
    v_base, v_imp = _group_perm_importance(
        ds.X_shape[m_hot_tr], y_valve[m_hot_tr], ds.X_shape[m_hot_te], y_valve[m_hot_te],
        ALL_SENSORS, 4, seed=RANDOM_SEED,
    )

    # 2. Pump Cold-Oil (all 17 sensors using raw features -> exposes thermal drift sensors!)
    m_cold_tr, m_cold_te = ds.cooler != 100, ds.cooler == 100
    p_base, p_imp = _group_perm_importance(
        ds.X_raw[m_cold_tr], y_pump[m_cold_tr], ds.X_raw[m_cold_te], y_pump[m_cold_te],
        ALL_SENSORS, 3, seed=RANDOM_SEED + 5,
    )

    # Case 1: Real Hot-Oil (Cooler=3) degraded valve (73 or 80) rescued by T2+T3 shape + ACI
    p_t1 = art.valve_hot_probs["T1_1Hz_raw"]
    p_all = art.valve_hot_probs["ALL_100Hz_raw"]
    p_shp = art.valve_hot_probs["T2_T3_shape_noDC"]
    s_aci = art.valve_hot_sets["shape_aci"]
    yh = art.valve_hot_y

    cands1 = np.where(
        (yh <= 1)  # degraded 73% or 80%
        & (np.argmax(p_t1, axis=1) != yh)
        & (np.argmax(p_all, axis=1) != yh)
        & (np.argmax(p_shp, axis=1) == yh)
        & (s_aci[np.arange(len(yh)), yh])
    )[0]
    if len(cands1) == 0:
        cands1 = np.where((yh <= 1) & (np.argmax(p_shp, axis=1) == yh))[0]
    if len(cands1) == 0:
        cands1 = np.where(np.argmax(p_shp, axis=1) == yh)[0]
    pick1 = int(cands1[np.argmax(p_shp[cands1, yh[cands1]])])
    g1 = int(art.valve_hot_idx[pick1])
    y1 = int(yh[pick1])
    valve_case = {
        "case_id": "hot_oil_valve_rescue",
        "cycle_code": ds.cycle_codes[g1],
        "cooler_state": int(ds.cooler[g1]),
        "stable_flag": int(ds.stable[g1]),
        "true_valve": int(VALVE_CODES[y1]),
        "pred_t1_1hz": int(VALVE_CODES[int(np.argmax(p_t1[pick1]))]),
        "pred_all100_raw": int(VALVE_CODES[int(np.argmax(p_all[pick1]))]),
        "pred_t23_shape": int(VALVE_CODES[int(np.argmax(p_shp[pick1]))]),
        "probs_t1_1hz": {str(VALVE_CODES[c]): round(float(p_t1[pick1, c]), 4) for c in range(4)},
        "probs_all100_raw": {str(VALVE_CODES[c]): round(float(p_all[pick1, c]), 4) for c in range(4)},
        "probs_t23_shape": {str(VALVE_CODES[c]): round(float(p_shp[pick1, c]), 4) for c in range(4)},
        "aci_set": [int(VALVE_CODES[c]) for c in range(4) if s_aci[pick1, c]],
        "aci_covers_true": bool(s_aci[pick1, y1]),
    }

    # Case 2: Real Cold-Oil (Cooler=100) Pump Leak where ALL_100Hz_raw fails & T1_1Hz_raw wins!
    pp_t1 = art.pump_cold_probs["T1_1Hz_raw"]
    pp_all = art.pump_cold_probs["ALL_100Hz_raw"]
    ps_aci = art.pump_cold_sets["t1_aci"]
    yp = art.pump_cold_y

    cands2 = np.where(
        (yp >= 1)  # actual leakage 1 or 2
        & (np.argmax(pp_all, axis=1) != yp)
        & (np.argmax(pp_t1, axis=1) == yp)
        & (ps_aci[np.arange(len(yp)), yp])
    )[0]
    if len(cands2) == 0:
        cands2 = np.where((np.argmax(pp_all, axis=1) != yp) & (np.argmax(pp_t1, axis=1) == yp))[0]
    pick2 = int(cands2[np.argmax(pp_t1[cands2, yp[cands2]])])
    g2 = int(art.pump_cold_idx[pick2])
    y2 = int(yp[pick2])
    pump_case = {
        "case_id": "cold_oil_pump_trap",
        "cycle_code": ds.cycle_codes[g2],
        "cooler_state": int(ds.cooler[g2]),
        "stable_flag": int(ds.stable[g2]),
        "true_pump": int(PUMP_CODES[y2]),
        "pred_all100_raw": int(PUMP_CODES[int(np.argmax(pp_all[pick2]))]),
        "pred_t1_1hz": int(PUMP_CODES[int(np.argmax(pp_t1[pick2]))]),
        "probs_all100_raw": {str(PUMP_CODES[c]): round(float(pp_all[pick2, c]), 4) for c in range(3)},
        "probs_t1_1hz": {str(PUMP_CODES[c]): round(float(pp_t1[pick2, c]), 4) for c in range(3)},
        "aci_set": [int(PUMP_CODES[c]) for c in range(3) if ps_aci[pick2, c]],
        "aci_covers_true": bool(ps_aci[pick2, y2]),
    }

    return {
        "valve_base_all_shape_acc": round(v_base, 4),
        "pump_base_all_raw_acc": round(p_base, 4),
        "valve_sensor_importance": v_imp,
        "pump_sensor_importance": p_imp,
        "hot_oil_valve_rescue": valve_case,
        "cold_oil_pump_trap": pump_case,
        "tier_summary": {"1Hz": TIER1_1HZ, "10Hz": TIER2_10HZ, "100Hz": TIER3_100HZ},
    }
