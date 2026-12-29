"""Offline warehouse and sample-file integrity tests."""

from __future__ import annotations

import csv
import json

from hydraulic_pdm_ai.config import (
    EXPECTED_CYCLES,
    EXPECTED_TOTAL_SAMPLES,
    METRICS_PATH,
    SAMPLE_CSV_PATH,
    SAMPLE_CYCLE_PATH,
)


def test_metrics_warehouse_provenance_and_8_assertions() -> None:
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    wh = m["warehouse"]
    assert m["dataset"]["synthetic_rows"] == 0
    assert wh["n_cycles"] == EXPECTED_CYCLES
    assert wh["total_samples"] == EXPECTED_TOTAL_SAMPLES
    assert wh["n_sensors"] == 17
    assert wh["nan_count"] == 0
    assert wh["exact_duplicates"] == 0
    assert len(wh["sql_assertions"]) == 8
    assert all(a["passed"] for a in wh["sql_assertions"])


def test_three_contiguous_cooler_blocks_and_prior_shift() -> None:
    wh = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["warehouse"]
    by_c = {r["cooler_state"]: r for r in wh["regimes"]}
    assert set(by_c.keys()) == {3, 20, 100}
    assert by_c[3]["n_cycles"] == 732
    assert by_c[20]["n_cycles"] == 732
    assert by_c[100]["n_cycles"] == 741
    assert by_c[3]["accum_counts"]["130"] == 333
    assert by_c[20]["accum_counts"]["130"] == 133


def test_offline_sample_csv_and_json_valid() -> None:
    with SAMPLE_CSV_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    assert {int(r["cooler_state"]) for r in rows} == {3, 20, 100}

    cyc = json.loads(SAMPLE_CYCLE_PATH.read_text(encoding="utf-8"))
    assert len(cyc["t23_shape_features"]) == 72
    assert len(cyc["t1_raw_features"]) == 64
    assert cyc["cooler_state"] == 3
