"""Offline conformal coverage, illustrative economics, and compound-fault equity tests."""

from __future__ import annotations

import json

from hydraulic_pdm_ai.config import METRICS_PATH


def _load() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_online_aci_beats_static_under_accumulator_and_valve_shift() -> None:
    confs = {c["scheme_key"]: c for c in _load()["benchmark"]["conformal"]}
    assert confs["accum_hot_shape_aci"]["coverage"] > confs["accum_hot_shape_static"]["coverage"] + 0.15
    assert confs["valve_hot_shape_aci"]["coverage"] >= 0.90
    assert confs["pump_cold_t1_aci"]["coverage"] >= 0.90
    assert confs["accum_hot_shape_aci"]["recalibration_alert"] is True


def test_illustrative_economics_savings_and_flags() -> None:
    eco = _load()["economics"]
    assert eco["illustrative_only"] is True
    assert eco["tariff_missed_fault_eur"] == 1800.0
    assert eco["tariff_hitl_inspection_eur"] == 140.0
    assert eco["hot_oil_savings_pct"] > 0.0
    assert len(eco["hot_oil_policies"]) == 6
    assert len(eco["unstable_policies"]) == 5


def test_equity_severity_and_compound_fault_slices() -> None:
    eq = _load()["equity"]
    assert len(eq["valve_hot_severity"]) == 4
    assert len(eq["pump_cold_severity"]) == 3
    assert len(eq["compound_faults"]) >= 3
