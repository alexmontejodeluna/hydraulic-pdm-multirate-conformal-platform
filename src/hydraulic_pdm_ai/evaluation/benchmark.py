"""Multi-rate sensor paradox, thermal-block shift & Online ACI conformal benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hydraulic_pdm_ai.config import (
    ACCUM_CODES,
    ACI_GAMMA,
    ACI_WINDOW,
    CONFORMAL_ALPHA,
    COOLER_CODES,
    IDX_ALL,
    IDX_T1,
    IDX_T12,
    IDX_T23,
    PUMP_CODES,
    RANDOM_SEED,
    RECALIBRATION_SET_SIZE_THRESHOLD,
    VALVE_CODES,
)
from hydraulic_pdm_ai.data.loader import HydraulicDataset
from hydraulic_pdm_ai.models.conformal import (
    MondrianConformalLAC,
    OnlineACIConformal,
    StaticConformalLAC,
)
from hydraulic_pdm_ai.models.ovr_gbt import OvRHistGBT
from hydraulic_pdm_ai.models.preprocessing import SignedLogStandardScaler
from hydraulic_pdm_ai.models.softmax import MulticlassSoftmax


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        if not np.any(y_true == c):
            continue
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2.0 * tp) / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def _encode(y_raw: np.ndarray, codes: list[int]) -> np.ndarray:
    m = {c: i for i, c in enumerate(codes)}
    return np.array([m[int(v)] for v in y_raw], dtype=np.int64)


def _stratified_split(y: np.ndarray, n_classes: int, train_frac: float = 0.8, seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr: list[int] = []
    te: list[int] = []
    for c in range(n_classes):
        idxs = np.where(y == c)[0].copy()
        rng.shuffle(idxs)
        cut = int(round(train_frac * len(idxs)))
        tr.extend(idxs[:cut].tolist())
        te.extend(idxs[cut:].tolist())
    return np.asarray(tr, dtype=np.int64), np.asarray(te, dtype=np.int64)


def _fit_pred_softmax(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int, class_balanced: bool = True
) -> tuple[SignedLogStandardScaler, MulticlassSoftmax, np.ndarray]:
    sc = SignedLogStandardScaler().fit(X_tr)
    clf = MulticlassSoftmax(n_classes=n_classes, l2=1e-2, lr=0.35, max_iter=350, class_balanced=class_balanced)
    clf.fit(sc.transform(X_tr), y_tr)
    return sc, clf, clf.predict_proba(sc.transform(X_te))


def _fit_pred_gbt(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int
) -> np.ndarray:
    sc = SignedLogStandardScaler().fit(X_tr)
    gbt = OvRHistGBT(n_classes=n_classes, n_estimators=40, learning_rate=0.22, n_bins=16, l2_reg=2.0)
    gbt.fit(sc.transform(X_tr), y_tr)
    return gbt.predict_proba(sc.transform(X_te))


def _summarize_conformal(key: str, label_es: str, y_true: np.ndarray, pred_sets: np.ndarray) -> dict[str, Any]:
    cov = pred_sets[np.arange(len(y_true)), y_true]
    sz = np.sum(pred_sets, axis=1)
    mean_sz = float(np.mean(sz))
    return {
        "scheme_key": key,
        "label_es": label_es,
        "n_eval": int(len(y_true)),
        "target_coverage": round(1.0 - CONFORMAL_ALPHA, 4),
        "coverage": round(float(np.mean(cov)), 4),
        "mean_set_size": round(mean_sz, 3),
        "singleton_rate": round(float(np.mean(sz == 1)), 4),
        "ambiguous_rate": round(float(np.mean(sz > 1)), 4),
        "uncovered_error_rate": round(float(np.mean(~cov)), 4),
        "recalibration_alert": bool(mean_sz > RECALIBRATION_SET_SIZE_THRESHOLD),
    }


def _split_train_cal(mask: np.ndarray, seed: int = RANDOM_SEED, cal_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    idxs = np.where(mask)[0].copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(idxs)
    cut = int(round((1.0 - cal_frac) * len(idxs)))
    return idxs[:cut], idxs[cut:]


@dataclass
class HydraulicBenchmarkArtifacts:
    ds: HydraulicDataset
    valve_hot_idx: np.ndarray
    valve_hot_y: np.ndarray
    valve_hot_probs: dict[str, np.ndarray]
    valve_hot_sets: dict[str, np.ndarray]
    valve_unst_idx: np.ndarray
    valve_unst_y: np.ndarray
    valve_unst_probs: dict[str, np.ndarray]
    valve_unst_sets: dict[str, np.ndarray]
    pump_cold_idx: np.ndarray
    pump_cold_y: np.ndarray
    pump_cold_probs: dict[str, np.ndarray]
    pump_cold_sets: dict[str, np.ndarray]
    valve_serving_scaler: SignedLogStandardScaler
    valve_serving_model: MulticlassSoftmax
    valve_aci_q_hat: float
    valve_aci_alpha_t: float
    pump_serving_scaler: SignedLogStandardScaler
    pump_serving_model: MulticlassSoftmax
    pump_aci_q_hat: float
    pump_aci_alpha_t: float
    summary: dict[str, Any]


def run_benchmark_suite(ds: HydraulicDataset) -> HydraulicBenchmarkArtifacts:
    """Evaluate 6 feature sets + GBT across 3 targets & 4 regimes + conformal 95%."""
    feature_sets: list[tuple[str, str, np.ndarray]] = [
        ("T1_1Hz_raw", "T1 1 Hz raw (64)", ds.X_raw[:, IDX_T1]),
        ("T1_T2_10Hz_raw", "T1+T2 10 Hz raw (80)", ds.X_raw[:, IDX_T12]),
        ("ALL_100Hz_raw", "Todos 100 Hz raw (136)", ds.X_raw[:, IDX_ALL]),
        ("T2_T3_raw_noTemp", "T2+T3 raw sin Temp (72)", ds.X_raw[:, IDX_T23]),
        ("T2_T3_shape_noDC", "T2+T3 shape sin DC (72)", ds.X_shape[:, IDX_T23]),
        ("ALL_shape_noDC", "Todos shape sin DC (136)", ds.X_shape[:, IDX_ALL]),
    ]

    targets: list[tuple[str, list[int], np.ndarray]] = [
        ("valve", VALVE_CODES, _encode(ds.valve, VALVE_CODES)),
        ("pump_leak", PUMP_CODES, _encode(ds.pump, PUMP_CODES)),
        ("accumulator", ACCUM_CODES, _encode(ds.accum, ACCUM_CODES)),
    ]

    # Regime masks
    m_c3_tr, m_c3_te = ds.cooler != 3, ds.cooler == 3
    m_c100_tr, m_c100_te = ds.cooler != 100, ds.cooler == 100
    m_st_tr, m_st_te = ds.stable == 0, ds.stable == 1

    # Cooler sanity check (T1 1Hz raw, random 80/20)
    y_cool = _encode(ds.cooler, COOLER_CODES)
    tr_c, te_c = _stratified_split(y_cool, len(COOLER_CODES))
    _, _, p_cool = _fit_pred_softmax(ds.X_raw[tr_c][:, IDX_T1], y_cool[tr_c], ds.X_raw[te_c][:, IDX_T1], len(COOLER_CODES))
    cooler_sanity = {
        "feature_set": "T1_1Hz_raw",
        "accuracy": round(float(np.mean(np.argmax(p_cool, axis=1) == y_cool[te_c])), 4),
        "macro_f1": round(macro_f1(y_cool[te_c], np.argmax(p_cool, axis=1), len(COOLER_CODES)), 4),
    }

    matrix: dict[str, list[dict[str, Any]]] = {}
    for t_name, codes, y in targets:
        k = len(codes)
        tr_r, te_r = _stratified_split(y, k)
        rows: list[dict[str, Any]] = []
        for f_key, f_label, Xf in feature_sets:
            _, _, pr = _fit_pred_softmax(Xf[tr_r], y[tr_r], Xf[te_r], k)
            _, _, pc3 = _fit_pred_softmax(Xf[m_c3_tr], y[m_c3_tr], Xf[m_c3_te], k)
            _, _, pc100 = _fit_pred_softmax(Xf[m_c100_tr], y[m_c100_tr], Xf[m_c100_te], k)
            _, _, pst = _fit_pred_softmax(Xf[m_st_tr], y[m_st_tr], Xf[m_st_te], k)
            rows.append(
                {
                    "feature_key": f_key,
                    "label_es": f_label,
                    "model_family": "softmax",
                    "n_features": int(Xf.shape[1]),
                    "random_acc": round(float(np.mean(np.argmax(pr, axis=1) == y[te_r])), 4),
                    "random_f1": round(macro_f1(y[te_r], np.argmax(pr, axis=1), k), 4),
                    "hot_oil_acc": round(float(np.mean(np.argmax(pc3, axis=1) == y[m_c3_te])), 4),
                    "hot_oil_f1": round(macro_f1(y[m_c3_te], np.argmax(pc3, axis=1), k), 4),
                    "cold_oil_acc": round(float(np.mean(np.argmax(pc100, axis=1) == y[m_c100_te])), 4),
                    "cold_oil_f1": round(macro_f1(y[m_c100_te], np.argmax(pc100, axis=1), k), 4),
                    "unstable_acc": round(float(np.mean(np.argmax(pst, axis=1) == y[m_st_te])), 4),
                    "unstable_f1": round(macro_f1(y[m_st_te], np.argmax(pst, axis=1), k), 4),
                }
            )
        # Also benchmark OvR HistGBT on the strongest physics set per target
        gbt_key = "T2_T3_shape_noDC" if t_name != "pump_leak" else "T1_1Hz_raw"
        Xg = ds.X_shape[:, IDX_T23] if t_name != "pump_leak" else ds.X_raw[:, IDX_T1]
        pr_g = _fit_pred_gbt(Xg[tr_r], y[tr_r], Xg[te_r], k)
        pc3_g = _fit_pred_gbt(Xg[m_c3_tr], y[m_c3_tr], Xg[m_c3_te], k)
        pc100_g = _fit_pred_gbt(Xg[m_c100_tr], y[m_c100_tr], Xg[m_c100_te], k)
        pst_g = _fit_pred_gbt(Xg[m_st_tr], y[m_st_tr], Xg[m_st_te], k)
        rows.append(
            {
                "feature_key": f"{gbt_key}_HistGBT",
                "label_es": f"{gbt_key} (OvR HistGBT)",
                "model_family": "ovr_hist_gbt",
                "n_features": int(Xg.shape[1]),
                "random_acc": round(float(np.mean(np.argmax(pr_g, axis=1) == y[te_r])), 4),
                "random_f1": round(macro_f1(y[te_r], np.argmax(pr_g, axis=1), k), 4),
                "hot_oil_acc": round(float(np.mean(np.argmax(pc3_g, axis=1) == y[m_c3_te])), 4),
                "hot_oil_f1": round(macro_f1(y[m_c3_te], np.argmax(pc3_g, axis=1), k), 4),
                "cold_oil_acc": round(float(np.mean(np.argmax(pc100_g, axis=1) == y[m_c100_te])), 4),
                "cold_oil_f1": round(macro_f1(y[m_c100_te], np.argmax(pc100_g, axis=1), k), 4),
                "unstable_acc": round(float(np.mean(np.argmax(pst_g, axis=1) == y[m_st_te])), 4),
                "unstable_f1": round(macro_f1(y[m_st_te], np.argmax(pst_g, axis=1), k), 4),
            }
        )
        matrix[t_name] = rows

    # --- Conformal 95% Experiments (Static LAC, Mondrian LAC, Online ACI) ---
    aci = OnlineACIConformal(alpha=CONFORMAL_ALPHA, gamma=ACI_GAMMA, window=ACI_WINDOW)
    y_valve = _encode(ds.valve, VALVE_CODES)
    y_pump = _encode(ds.pump, PUMP_CODES)
    y_accum = _encode(ds.accum, ACCUM_CODES)

    # A. Valve -> Hot-Oil (Cooler=3)
    tr_v, cal_v = _split_train_cal(m_c3_tr, seed=RANDOM_SEED)
    te_v_hot_idx = np.where(m_c3_te)[0]
    y_v_hot = y_valve[te_v_hot_idx]

    _, _, p_v_all_cal = _fit_pred_softmax(ds.X_raw[tr_v][:, IDX_ALL], y_valve[tr_v], ds.X_raw[cal_v][:, IDX_ALL], 4)
    _, _, p_v_all_hot = _fit_pred_softmax(ds.X_raw[tr_v][:, IDX_ALL], y_valve[tr_v], ds.X_raw[te_v_hot_idx][:, IDX_ALL], 4)
    _, _, p_v_t1_hot = _fit_pred_softmax(ds.X_raw[tr_v][:, IDX_T1], y_valve[tr_v], ds.X_raw[te_v_hot_idx][:, IDX_T1], 4)
    _, _, p_v_shp_cal = _fit_pred_softmax(ds.X_shape[tr_v][:, IDX_T23], y_valve[tr_v], ds.X_shape[cal_v][:, IDX_T23], 4)
    _, _, p_v_shp_hot = _fit_pred_softmax(ds.X_shape[tr_v][:, IDX_T23], y_valve[tr_v], ds.X_shape[te_v_hot_idx][:, IDX_T23], 4)

    st_v_all = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_v_all_cal, y_valve[cal_v])
    sets_v_all_hot_st = st_v_all.predict_sets(p_v_all_hot)
    res_v_all_hot_aci = aci.run_stream(p_v_all_cal, y_valve[cal_v], p_v_all_hot, y_v_hot)

    st_v_shp = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_v_shp_cal, y_valve[cal_v])
    sets_v_shp_hot_st = st_v_shp.predict_sets(p_v_shp_hot)
    res_v_shp_hot_aci = aci.run_stream(p_v_shp_cal, y_valve[cal_v], p_v_shp_hot, y_v_hot)

    # B. Valve -> Stable (0) to Unstable (1)
    tr_vs, cal_vs = _split_train_cal(m_st_tr, seed=RANDOM_SEED + 1)
    te_v_unst_idx = np.where(m_st_te)[0]
    y_v_unst = y_valve[te_v_unst_idx]

    _, _, p_vs_all_cal = _fit_pred_softmax(ds.X_raw[tr_vs][:, IDX_ALL], y_valve[tr_vs], ds.X_raw[cal_vs][:, IDX_ALL], 4)
    _, _, p_vs_all_un = _fit_pred_softmax(ds.X_raw[tr_vs][:, IDX_ALL], y_valve[tr_vs], ds.X_raw[te_v_unst_idx][:, IDX_ALL], 4)
    _, _, p_vs_shp_cal = _fit_pred_softmax(ds.X_shape[tr_vs][:, IDX_T23], y_valve[tr_vs], ds.X_shape[cal_vs][:, IDX_T23], 4)
    _, _, p_vs_shp_un = _fit_pred_softmax(ds.X_shape[tr_vs][:, IDX_T23], y_valve[tr_vs], ds.X_shape[te_v_unst_idx][:, IDX_T23], 4)

    st_vs_shp = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_vs_shp_cal, y_valve[cal_vs])
    mond_vs_shp = MondrianConformalLAC(4, CONFORMAL_ALPHA).fit(p_vs_shp_cal, y_valve[cal_vs])
    sets_vs_shp_st = st_vs_shp.predict_sets(p_vs_shp_un)
    sets_vs_shp_mond = mond_vs_shp.predict_sets(p_vs_shp_un)
    res_vs_shp_aci = aci.run_stream(p_vs_shp_cal, y_valve[cal_vs], p_vs_shp_un, y_v_unst)

    # C. Accumulator -> Hot-Oil (Cooler=3, severe prior + thermal shift!)
    _, _, p_ac_cal = _fit_pred_softmax(ds.X_shape[tr_v][:, IDX_T23], y_accum[tr_v], ds.X_shape[cal_v][:, IDX_T23], 4)
    _, _, p_ac_hot = _fit_pred_softmax(ds.X_shape[tr_v][:, IDX_T23], y_accum[tr_v], ds.X_shape[te_v_hot_idx][:, IDX_T23], 4)
    st_ac = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_ac_cal, y_accum[cal_v])
    sets_ac_hot_st = st_ac.predict_sets(p_ac_hot)
    res_ac_hot_aci = aci.run_stream(p_ac_cal, y_accum[cal_v], p_ac_hot, y_accum[te_v_hot_idx])

    # D. Pump Leak -> Cold-Oil (Cooler=100, multi-rate paradox: T1 1Hz beats ALL 100Hz!)
    tr_pc, cal_pc = _split_train_cal(m_c100_tr, seed=RANDOM_SEED + 2)
    te_p_cold_idx = np.where(m_c100_te)[0]
    y_p_cold = y_pump[te_p_cold_idx]

    _, _, p_pc_t1_cal = _fit_pred_softmax(ds.X_raw[tr_pc][:, IDX_T1], y_pump[tr_pc], ds.X_raw[cal_pc][:, IDX_T1], 3)
    _, _, p_pc_t1_cold = _fit_pred_softmax(ds.X_raw[tr_pc][:, IDX_T1], y_pump[tr_pc], ds.X_raw[te_p_cold_idx][:, IDX_T1], 3)
    _, _, p_pc_all_cal = _fit_pred_softmax(ds.X_raw[tr_pc][:, IDX_ALL], y_pump[tr_pc], ds.X_raw[cal_pc][:, IDX_ALL], 3)
    _, _, p_pc_all_cold = _fit_pred_softmax(ds.X_raw[tr_pc][:, IDX_ALL], y_pump[tr_pc], ds.X_raw[te_p_cold_idx][:, IDX_ALL], 3)

    st_pc_t1 = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_pc_t1_cal, y_pump[cal_pc])
    sets_pc_t1_st = st_pc_t1.predict_sets(p_pc_t1_cold)
    res_pc_t1_aci = aci.run_stream(p_pc_t1_cal, y_pump[cal_pc], p_pc_t1_cold, y_p_cold)
    st_pc_all = StaticConformalLAC(CONFORMAL_ALPHA).fit(p_pc_all_cal, y_pump[cal_pc])
    sets_pc_all_st = st_pc_all.predict_sets(p_pc_all_cold)
    res_pc_all_aci = aci.run_stream(p_pc_all_cal, y_pump[cal_pc], p_pc_all_cold, y_p_cold)

    conformal_summary = [
        _summarize_conformal("valve_hot_all100_static", "Valve Hot-Oil · ALL 100Hz + LAC fijo", y_v_hot, sets_v_all_hot_st),
        _summarize_conformal("valve_hot_all100_aci", "Valve Hot-Oil · ALL 100Hz + Online ACI", y_v_hot, res_v_all_hot_aci.pred_sets),
        _summarize_conformal("valve_hot_shape_static", "Valve Hot-Oil · T2+T3 shape + LAC fijo", y_v_hot, sets_v_shp_hot_st),
        _summarize_conformal("valve_hot_shape_aci", "Valve Hot-Oil · T2+T3 shape + Online ACI", y_v_hot, res_v_shp_hot_aci.pred_sets),
        _summarize_conformal("valve_unst_shape_static", "Valve Unstable · T2+T3 shape + LAC fijo", y_v_unst, sets_vs_shp_st),
        _summarize_conformal("valve_unst_shape_mondrian", "Valve Unstable · T2+T3 shape + Mondrian", y_v_unst, sets_vs_shp_mond),
        _summarize_conformal("valve_unst_shape_aci", "Valve Unstable · T2+T3 shape + Online ACI", y_v_unst, res_vs_shp_aci.pred_sets),
        _summarize_conformal("accum_hot_shape_static", "Accum Hot-Oil · T2+T3 shape + LAC fijo", y_accum[te_v_hot_idx], sets_ac_hot_st),
        _summarize_conformal("accum_hot_shape_aci", "Accum Hot-Oil · T2+T3 shape + Online ACI", y_accum[te_v_hot_idx], res_ac_hot_aci.pred_sets),
        _summarize_conformal("pump_cold_t1_static", "Pump Cold-Oil · T1 1Hz + LAC fijo", y_p_cold, sets_pc_t1_st),
        _summarize_conformal("pump_cold_t1_aci", "Pump Cold-Oil · T1 1Hz + Online ACI", y_p_cold, res_pc_t1_aci.pred_sets),
        _summarize_conformal("pump_cold_all100_static", "Pump Cold-Oil · ALL 100Hz + LAC fijo", y_p_cold, sets_pc_all_st),
        _summarize_conformal("pump_cold_all100_aci", "Pump Cold-Oil · ALL 100Hz + Online ACI", y_p_cold, res_pc_all_aci.pred_sets),
    ]

    # Fit final serving models on full dataset using best physics-grounded feature tiers
    valve_sc, valve_clf, _ = _fit_pred_softmax(ds.X_shape[:, IDX_T23], y_valve, ds.X_shape[:2, IDX_T23], 4)
    pump_sc, pump_clf, _ = _fit_pred_softmax(ds.X_raw[:, IDX_T1], y_pump, ds.X_raw[:2, IDX_T1], 3)

    # Headline paradox deltas for docs & tests
    v_rows = {r["feature_key"]: r for r in matrix["valve"]}
    p_rows = {r["feature_key"]: r for r in matrix["pump_leak"]}
    paradox_highlights = {
        "pump_cold_t1_vs_all100_pp": round((p_rows["T1_1Hz_raw"]["cold_oil_acc"] - p_rows["ALL_100Hz_raw"]["cold_oil_acc"]) * 100.0, 2),
        "pump_random_vs_cold_all100_pp": round((p_rows["ALL_100Hz_raw"]["random_acc"] - p_rows["ALL_100Hz_raw"]["cold_oil_acc"]) * 100.0, 2),
        "valve_hot_shape_vs_t1_pp": round((v_rows["T2_T3_shape_noDC"]["hot_oil_acc"] - v_rows["T1_1Hz_raw"]["hot_oil_acc"]) * 100.0, 2),
        "valve_hot_shape_vs_all100_pp": round((v_rows["T2_T3_shape_noDC"]["hot_oil_acc"] - v_rows["ALL_100Hz_raw"]["hot_oil_acc"]) * 100.0, 2),
        "valve_unst_shape_vs_t1_pp": round((v_rows["T2_T3_shape_noDC"]["unstable_acc"] - v_rows["T1_1Hz_raw"]["unstable_acc"]) * 100.0, 2),
    }

    summary = {
        "cooler_sanity": cooler_sanity,
        "matrix": matrix,
        "paradox_highlights": paradox_highlights,
        "conformal": conformal_summary,
        "aci_params": {
            "alpha": CONFORMAL_ALPHA,
            "gamma": ACI_GAMMA,
            "window": ACI_WINDOW,
            "recalibration_set_size_threshold": RECALIBRATION_SET_SIZE_THRESHOLD,
            "causal_note": (
                "Online ACI updates alpha_t after observing y_t in strict causal order "
                "(1-step-ahead). In real hydraulic plants with delayed teardown inspections, "
                "transient coverage dips remain wider until labels arrive."
            ),
        },
    }

    return HydraulicBenchmarkArtifacts(
        ds=ds,
        valve_hot_idx=te_v_hot_idx,
        valve_hot_y=y_v_hot,
        valve_hot_probs={
            "T1_1Hz_raw": p_v_t1_hot,
            "ALL_100Hz_raw": p_v_all_hot,
            "T2_T3_shape_noDC": p_v_shp_hot,
        },
        valve_hot_sets={
            "all100_static": sets_v_all_hot_st,
            "all100_aci": res_v_all_hot_aci.pred_sets,
            "shape_static": sets_v_shp_hot_st,
            "shape_aci": res_v_shp_hot_aci.pred_sets,
        },
        valve_unst_idx=te_v_unst_idx,
        valve_unst_y=y_v_unst,
        valve_unst_probs={
            "ALL_100Hz_raw": p_vs_all_un,
            "T2_T3_shape_noDC": p_vs_shp_un,
        },
        valve_unst_sets={
            "shape_static": sets_vs_shp_st,
            "shape_mondrian": sets_vs_shp_mond,
            "shape_aci": res_vs_shp_aci.pred_sets,
        },
        pump_cold_idx=te_p_cold_idx,
        pump_cold_y=y_p_cold,
        pump_cold_probs={
            "T1_1Hz_raw": p_pc_t1_cold,
            "ALL_100Hz_raw": p_pc_all_cold,
        },
        pump_cold_sets={
            "t1_static": sets_pc_t1_st,
            "t1_aci": res_pc_t1_aci.pred_sets,
            "all100_static": sets_pc_all_st,
            "all100_aci": res_pc_all_aci.pred_sets,
        },
        valve_serving_scaler=valve_sc,
        valve_serving_model=valve_clf,
        valve_aci_q_hat=res_v_shp_hot_aci.final_q_hat,
        valve_aci_alpha_t=res_v_shp_hot_aci.final_alpha_t,
        pump_serving_scaler=pump_sc,
        pump_serving_model=pump_clf,
        pump_aci_q_hat=res_pc_t1_aci.final_q_hat,
        pump_aci_alpha_t=res_pc_t1_aci.final_alpha_t,
        summary=summary,
    )
