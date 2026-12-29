"""Offline multi-rate paradox and DC-stripped shape recovery tests."""

from __future__ import annotations

import json

from hydraulic_pdm_ai.config import METRICS_PATH


def _load() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_cooler_sanity_near_perfect() -> None:
    cs = _load()["benchmark"]["cooler_sanity"]
    assert cs["accuracy"] >= 0.95


def test_pump_cold_oil_multirate_paradox() -> None:
    rows = {r["feature_key"]: r for r in _load()["benchmark"]["matrix"]["pump_leak"]}
    assert rows["ALL_100Hz_raw"]["random_acc"] >= 0.98
    assert rows["T1_1Hz_raw"]["cold_oil_acc"] > rows["ALL_100Hz_raw"]["cold_oil_acc"] + 0.25


def test_valve_shape_features_beat_raw_in_hot_oil_and_unstable() -> None:
    rows = {r["feature_key"]: r for r in _load()["benchmark"]["matrix"]["valve"]}
    assert rows["T2_T3_shape_noDC"]["hot_oil_acc"] > rows["T1_1Hz_raw"]["hot_oil_acc"] + 0.12
    assert rows["T2_T3_shape_noDC"]["hot_oil_acc"] > rows["ALL_100Hz_raw"]["hot_oil_acc"] + 0.05
    assert rows["T2_T3_shape_noDC"]["unstable_acc"] > rows["T1_1Hz_raw"]["unstable_acc"] + 0.45


def test_both_real_rescue_case_studies_documented() -> None:
    ex = _load()["explain"]
    assert len(ex["valve_sensor_importance"]) == 17
    assert len(ex["pump_sensor_importance"]) == 17
    assert ex["hot_oil_valve_rescue"]["cooler_state"] == 3
    assert ex["hot_oil_valve_rescue"]["aci_covers_true"] is True
    assert ex["cold_oil_pump_trap"]["cooler_state"] == 100
    assert ex["cold_oil_pump_trap"]["aci_covers_true"] is True
