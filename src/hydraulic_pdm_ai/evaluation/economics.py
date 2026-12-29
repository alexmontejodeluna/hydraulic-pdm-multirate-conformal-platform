"""Strictly illustrative ISO 17359 hydraulic PdM triage cost simulation."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydraulic_pdm_ai.config import (
    ILLUSTRATIVE_HITL_INSPECTION_EUR,
    ILLUSTRATIVE_MISSED_FAULT_EUR,
)
from hydraulic_pdm_ai.evaluation.benchmark import HydraulicBenchmarkArtifacts


def _point_policy(key: str, label_es: str, regime: str, y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    err = float(np.mean(preds != y_true))
    return {
        "policy_key": key,
        "label_es": label_es,
        "regime": regime,
        "mode": "point",
        "auto_accept_rate": 1.0,
        "hitl_inspection_rate": 0.0,
        "singleton_error_rate": round(err, 4),
        "uncovered_error_rate": round(err, 4),
        "coverage": round(1.0 - err, 4),
        "cost_eur_per_1k": round(err * 1000.0 * ILLUSTRATIVE_MISSED_FAULT_EUR, 2),
    }


def _conformal_policy(key: str, label_es: str, regime: str, y_true: np.ndarray, pred_sets: np.ndarray) -> dict[str, Any]:
    sizes = np.sum(pred_sets, axis=1)
    covered = pred_sets[np.arange(len(y_true)), y_true]
    singleton = sizes == 1
    ambiguous = sizes > 1
    singleton_err = singleton & (~covered)
    cost = (
        float(np.sum(singleton_err)) * ILLUSTRATIVE_MISSED_FAULT_EUR
        + float(np.sum(ambiguous)) * ILLUSTRATIVE_HITL_INSPECTION_EUR
    )
    return {
        "policy_key": key,
        "label_es": label_es,
        "regime": regime,
        "mode": "conformal_hitl",
        "auto_accept_rate": round(float(np.mean(singleton)), 4),
        "hitl_inspection_rate": round(float(np.mean(ambiguous)), 4),
        "singleton_error_rate": round(float(np.mean(singleton_err)), 4),
        "uncovered_error_rate": round(float(np.mean(~covered)), 4),
        "coverage": round(float(np.mean(covered)), 4),
        "cost_eur_per_1k": round((cost / len(y_true)) * 1000.0, 2),
    }


def run_economics_analysis(art: HydraulicBenchmarkArtifacts) -> dict[str, Any]:
    """Compare point vs conformal HITL PdM triage (STRICTLY ILLUSTRATIVE EUR)."""
    yh = art.valve_hot_y
    yu = art.valve_unst_y

    hot_policies = [
        _point_policy("hot_t1_point", "Hot-Oil · T1 1Hz (punto)", "hot_oil", yh, art.valve_hot_probs["T1_1Hz_raw"]),
        _point_policy("hot_all100_point", "Hot-Oil · ALL 100Hz (punto)", "hot_oil", yh, art.valve_hot_probs["ALL_100Hz_raw"]),
        _point_policy("hot_shape_point", "Hot-Oil · T2+T3 shape (punto)", "hot_oil", yh, art.valve_hot_probs["T2_T3_shape_noDC"]),
        _conformal_policy("hot_all100_aci", "Hot-Oil · ALL 100Hz + ACI", "hot_oil", yh, art.valve_hot_sets["all100_aci"]),
        _conformal_policy("hot_shape_static", "Hot-Oil · T2+T3 shape + LAC", "hot_oil", yh, art.valve_hot_sets["shape_static"]),
        _conformal_policy("hot_shape_aci", "Hot-Oil · T2+T3 shape + ACI", "hot_oil", yh, art.valve_hot_sets["shape_aci"]),
    ]
    unst_policies = [
        _point_policy("unst_all100_point", "Unstable · ALL 100Hz (punto)", "unstable", yu, art.valve_unst_probs["ALL_100Hz_raw"]),
        _point_policy("unst_shape_point", "Unstable · T2+T3 shape (punto)", "unstable", yu, art.valve_unst_probs["T2_T3_shape_noDC"]),
        _conformal_policy("unst_shape_static", "Unstable · T2+T3 shape + LAC", "unstable", yu, art.valve_unst_sets["shape_static"]),
        _conformal_policy("unst_shape_mondrian", "Unstable · T2+T3 shape + Mondrian", "unstable", yu, art.valve_unst_sets["shape_mondrian"]),
        _conformal_policy("unst_shape_aci", "Unstable · T2+T3 shape + ACI", "unstable", yu, art.valve_unst_sets["shape_aci"]),
    ]

    best_hot = min(hot_policies, key=lambda p: p["cost_eur_per_1k"])
    base_hot = hot_policies[1]["cost_eur_per_1k"]  # ALL 100Hz point
    savings_hot_pct = round(((base_hot - best_hot["cost_eur_per_1k"]) / base_hot) * 100.0, 2) if base_hot > 0 else 0.0

    best_unst = min(unst_policies, key=lambda p: p["cost_eur_per_1k"])
    base_unst = unst_policies[0]["cost_eur_per_1k"]
    savings_unst_pct = round(((base_unst - best_unst["cost_eur_per_1k"]) / base_unst) * 100.0, 2) if base_unst > 0 else 0.0

    return {
        "illustrative_only": True,
        "tariff_missed_fault_eur": ILLUSTRATIVE_MISSED_FAULT_EUR,
        "tariff_hitl_inspection_eur": ILLUSTRATIVE_HITL_INSPECTION_EUR,
        "note": (
            "Strictly illustrative ISO 17359 industrial maintenance triage simulation. "
            "Assumes EUR 1,800 per wrong auto-accepted valve state and EUR 140 per "
            "human-in-the-loop borescope/pressure-gauge inspection when conformal set |C| > 1."
        ),
        "hot_oil_policies": hot_policies,
        "unstable_policies": unst_policies,
        "best_hot_oil_policy": best_hot["policy_key"],
        "hot_oil_savings_pct": savings_hot_pct,
        "best_unstable_policy": best_unst["policy_key"],
        "unstable_savings_pct": savings_unst_pct,
    }
