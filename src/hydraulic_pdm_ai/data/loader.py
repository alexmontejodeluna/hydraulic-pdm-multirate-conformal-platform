"""Download, verify, parse UCI #447 (96.3M samples) & build Medallion SQLite warehouse."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hydraulic_pdm_ai.config import (
    ACCUM_CODES,
    ALL_SENSORS,
    COOLER_CODES,
    DATA_RAW_DIR,
    EXPECTED_CYCLES,
    EXPECTED_RAW_SHA256,
    EXPECTED_TOTAL_SAMPLES,
    FEATURES_CACHE_PATH,
    IDX_T1,
    IDX_T23,
    PUMP_CODES,
    RAW_FEATURE_NAMES,
    RAW_ZIP_PATH,
    SAMPLE_CSV_PATH,
    SAMPLE_CYCLE_PATH,
    SHAPE_FEATURE_NAMES,
    TIER1_1HZ,
    TIER2_10HZ,
    TIER3_100HZ,
    UCI_URL,
    VALVE_CODES,
    WAREHOUSE_PATH,
)


@dataclass
class HydraulicDataset:
    X_raw: np.ndarray        # (2205, 136) float64
    X_shape: np.ndarray      # (2205, 136) float64
    cooler: np.ndarray       # raw codes {3, 20, 100}
    valve: np.ndarray        # raw codes {73, 80, 90, 100}
    pump: np.ndarray         # raw codes {0, 1, 2}
    accum: np.ndarray        # raw codes {90, 100, 115, 130}
    stable: np.ndarray       # {0, 1}
    cycle_codes: list[str]
    raw_sha256: str
    raw_size_bytes: int
    total_samples: int
    nan_count: int
    exact_duplicates: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_uci447(dest: Path = RAW_ZIP_PATH, force: bool = False) -> tuple[Path, str, int]:
    """Download UCI #447 zip archive and verify its SHA-256 fingerprint."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        digest = sha256_file(dest)
        if digest == EXPECTED_RAW_SHA256:
            return dest, digest, dest.stat().st_size

    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        UCI_URL, headers={"User-Agent": "hydraulic-pdm-ai/1.0"}
    )
    with urllib.request.urlopen(req, context=ctx, timeout=240) as resp:
        payload = resp.read()
    dest.write_bytes(payload)
    digest = sha256_file(dest)
    if digest != EXPECTED_RAW_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for UCI #447 zip: expected {EXPECTED_RAW_SHA256}, got {digest}"
        )
    return dest, digest, dest.stat().st_size


def _extract_sensor_features(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 8 raw stats and 8 DC-stripped cycle-shape stats per sensor."""
    n_t = arr.shape[1]
    mu = arr.mean(axis=1)
    sd = arr.std(axis=1)
    step = max(1, n_t // 600)
    sub = arr[:, ::step]
    q10, q50, q90 = np.quantile(sub, [0.10, 0.50, 0.90], axis=1)
    k1 = max(1, n_t // 6)
    m_early = arr[:, :k1].mean(axis=1)
    m_mid = arr[:, n_t // 3 : 2 * n_t // 3].mean(axis=1)
    m_late = arr[:, -k1:].mean(axis=1)
    slope = m_late - m_early
    d1 = np.abs(np.diff(sub, axis=1)).mean(axis=1)
    raw = np.column_stack([mu, sd, q10, q50, q90, slope, m_mid - m_early, d1])
    sd_safe = np.maximum(sd, 1e-6)
    shape = np.column_stack(
        [
            (q90 - q10) / sd_safe,
            (q50 - mu) / sd_safe,
            (m_early - mu) / sd_safe,
            (m_mid - mu) / sd_safe,
            (m_late - mu) / sd_safe,
            d1 / sd_safe,
            sd,
            slope,
        ]
    )
    return raw, shape


def load_uci447_dataset(
    zip_path: Path = RAW_ZIP_PATH,
    cache_path: Path = FEATURES_CACHE_PATH,
) -> HydraulicDataset:
    """Parse all 17 multi-rate sensor matrices (or load verified SHA-256 feature cache)."""
    zip_path, digest, size_bytes = download_uci447(zip_path)
    cycle_codes = [f"HYD-{i + 1:04d}" for i in range(EXPECTED_CYCLES)]

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        cached_sha = str(data["raw_sha256"])
        if cached_sha == digest:
            X_raw = data["X_raw"]
            X_shape = data["X_shape"]
            cooler = data["cooler"]
            valve = data["valve"]
            pump = data["pump"]
            accum = data["accum"]
            stable = data["stable"]
            total_samples = int(data["total_samples"])
            nan_count = int(data["nan_count"])
            dups = _count_exact_duplicates(X_raw)
            return HydraulicDataset(
                X_raw=X_raw,
                X_shape=X_shape,
                cooler=cooler,
                valve=valve,
                pump=pump,
                accum=accum,
                stable=stable,
                cycle_codes=cycle_codes,
                raw_sha256=digest,
                raw_size_bytes=size_bytes,
                total_samples=total_samples,
                nan_count=nan_count,
                exact_duplicates=dups,
            )

    raw_list: list[np.ndarray] = []
    shape_list: list[np.ndarray] = []
    total_samples = 0
    nan_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        prof = np.loadtxt(io.BytesIO(zf.read("profile.txt"))).astype(np.int64)
        if prof.shape != (EXPECTED_CYCLES, 5):
            raise ValueError(f"Unexpected profile.txt shape: {prof.shape}")
        cooler, valve, pump, accum, stable = prof.T

        for sensor in ALL_SENSORS:
            buf = zf.read(f"{sensor}.txt").decode("ascii")
            arr = np.fromstring(buf, dtype=np.float64, sep=" ").reshape(EXPECTED_CYCLES, -1)
            nan_count += int(np.isnan(arr).sum())
            total_samples += int(arr.size)
            r_feat, s_feat = _extract_sensor_features(arr)
            raw_list.append(r_feat)
            shape_list.append(s_feat)

    X_raw = np.hstack(raw_list).astype(np.float64)
    X_shape = np.hstack(shape_list).astype(np.float64)
    if not np.all(np.isfinite(X_raw)) or not np.all(np.isfinite(X_shape)):
        raise ValueError("Non-finite feature values detected in UCI #447 extraction")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        raw_sha256=np.array(digest),
        X_raw=X_raw,
        X_shape=X_shape,
        cooler=cooler,
        valve=valve,
        pump=pump,
        accum=accum,
        stable=stable,
        total_samples=np.array(total_samples),
        nan_count=np.array(nan_count),
    )

    dups = _count_exact_duplicates(X_raw)
    return HydraulicDataset(
        X_raw=X_raw,
        X_shape=X_shape,
        cooler=cooler,
        valve=valve,
        pump=pump,
        accum=accum,
        stable=stable,
        cycle_codes=cycle_codes,
        raw_sha256=digest,
        raw_size_bytes=size_bytes,
        total_samples=total_samples,
        nan_count=nan_count,
        exact_duplicates=dups,
    )


def _count_exact_duplicates(X: np.ndarray) -> int:
    seen: set[bytes] = set()
    dups = 0
    for i in range(X.shape[0]):
        h = hashlib.blake2b(X[i].tobytes(), digest_size=16).digest()
        if h in seen:
            dups += 1
        else:
            seen.add(h)
    return dups


def _fault_count_row(cooler: int, valve: int, pump: int, accum: int) -> int:
    return (
        int(cooler != 100)
        + int(valve != 100)
        + int(pump != 0)
        + int(accum != 130)
    )


def build_medallion_warehouse(
    ds: HydraulicDataset, db_path: Path = WAREHOUSE_PATH
) -> dict[str, Any]:
    """Create Bronze/Silver/Gold SQLite warehouse and run 8 SQL assertions."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE bronze_cycles (
                cycle_idx INTEGER PRIMARY KEY,
                cycle_code TEXT UNIQUE NOT NULL,
                cooler_state INTEGER NOT NULL,
                valve_state INTEGER NOT NULL,
                pump_leak_state INTEGER NOT NULL,
                accum_pressure INTEGER NOT NULL,
                stable_flag INTEGER NOT NULL,
                fault_count INTEGER NOT NULL,
                row_hash TEXT NOT NULL,
                ts1_mean REAL NOT NULL,
                ps1_mean REAL NOT NULL,
                fs1_mean REAL NOT NULL,
                eps1_mean REAL NOT NULL,
                ce_mean REAL NOT NULL,
                se_mean REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE silver_regime_audit (
                cooler_state INTEGER PRIMARY KEY,
                idx_start INTEGER NOT NULL,
                idx_end INTEGER NOT NULL,
                n_cycles INTEGER NOT NULL,
                n_stable INTEGER NOT NULL,
                n_unstable INTEGER NOT NULL,
                n_valve_optimal INTEGER NOT NULL,
                n_pump_healthy INTEGER NOT NULL,
                n_accum_130 INTEGER NOT NULL,
                n_compound_ge2 INTEGER NOT NULL,
                ts1_mean_c REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE gold_pdm_features (
                cycle_code TEXT PRIMARY KEY,
                cooler_state INTEGER NOT NULL,
                stable_flag INTEGER NOT NULL,
                fault_count INTEGER NOT NULL,
                valve_state INTEGER NOT NULL,
                pump_leak_state INTEGER NOT NULL,
                accum_pressure INTEGER NOT NULL,
                t1_l2_norm REAL NOT NULL,
                t23_shape_l2_norm REAL NOT NULL
            )
            """
        )

        # Indices of sensor means inside X_raw (offset 0 per sensor)
        ts1_mu = ALL_SENSORS.index("TS1") * 8
        ps1_mu = ALL_SENSORS.index("PS1") * 8
        fs1_mu = ALL_SENSORS.index("FS1") * 8
        eps1_mu = ALL_SENSORS.index("EPS1") * 8
        ce_mu = ALL_SENSORS.index("CE") * 8
        se_mu = ALL_SENSORS.index("SE") * 8

        t1_norm = np.linalg.norm(ds.X_raw[:, IDX_T1], axis=1)
        t23_norm = np.linalg.norm(ds.X_shape[:, IDX_T23], axis=1)

        bronze_rows = []
        gold_rows = []
        for i in range(EXPECTED_CYCLES):
            c = int(ds.cooler[i])
            v = int(ds.valve[i])
            p = int(ds.pump[i])
            a = int(ds.accum[i])
            s = int(ds.stable[i])
            fc = _fault_count_row(c, v, p, a)
            rh = hashlib.blake2b(ds.X_raw[i].tobytes(), digest_size=16).hexdigest()
            code = ds.cycle_codes[i]
            bronze_rows.append(
                (
                    i + 1,
                    code,
                    c,
                    v,
                    p,
                    a,
                    s,
                    fc,
                    rh,
                    float(ds.X_raw[i, ts1_mu]),
                    float(ds.X_raw[i, ps1_mu]),
                    float(ds.X_raw[i, fs1_mu]),
                    float(ds.X_raw[i, eps1_mu]),
                    float(ds.X_raw[i, ce_mu]),
                    float(ds.X_raw[i, se_mu]),
                )
            )
            gold_rows.append(
                (code, c, s, fc, v, p, a, float(t1_norm[i]), float(t23_norm[i]))
            )

        cur.executemany(
            "INSERT INTO bronze_cycles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            bronze_rows,
        )
        cur.executemany(
            "INSERT INTO gold_pdm_features VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            gold_rows,
        )

        regimes: list[dict[str, Any]] = []
        for c in COOLER_CODES:
            idxs = np.where(ds.cooler == c)[0]
            m = ds.cooler == c
            fc_arr = np.array(
                [
                    _fault_count_row(int(ds.cooler[k]), int(ds.valve[k]), int(ds.pump[k]), int(ds.accum[k]))
                    for k in idxs
                ]
            )
            row = (
                int(c),
                int(idxs[0]),
                int(idxs[-1]),
                int(np.sum(m)),
                int(np.sum(ds.stable[m] == 0)),
                int(np.sum(ds.stable[m] == 1)),
                int(np.sum(ds.valve[m] == 100)),
                int(np.sum(ds.pump[m] == 0)),
                int(np.sum(ds.accum[m] == 130)),
                int(np.sum(fc_arr >= 2)),
                float(np.mean(ds.X_raw[m, ts1_mu])),
            )
            cur.execute(
                "INSERT INTO silver_regime_audit VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            regimes.append(
                {
                    "cooler_state": int(c),
                    "idx_start": int(idxs[0]),
                    "idx_end": int(idxs[-1]),
                    "n_cycles": int(np.sum(m)),
                    "n_stable": int(np.sum(ds.stable[m] == 0)),
                    "n_unstable": int(np.sum(ds.stable[m] == 1)),
                    "valve_counts": {str(k): int(np.sum(ds.valve[m] == k)) for k in VALVE_CODES},
                    "pump_counts": {str(k): int(np.sum(ds.pump[m] == k)) for k in PUMP_CODES},
                    "accum_counts": {str(k): int(np.sum(ds.accum[m] == k)) for k in ACCUM_CODES},
                    "n_compound_ge2": int(np.sum(fc_arr >= 2)),
                    "ts1_mean_c": round(float(np.mean(ds.X_raw[m, ts1_mu])), 2),
                }
            )

        conn.commit()
        assertions = run_sql_assertions(conn, ds)
    finally:
        conn.close()

    return {
        "warehouse_path": db_path.name,
        "raw_sha256": ds.raw_sha256,
        "raw_size_bytes": ds.raw_size_bytes,
        "n_cycles": EXPECTED_CYCLES,
        "total_samples": ds.total_samples,
        "n_sensors": len(ALL_SENSORS),
        "tier_counts": {
            "1Hz": len(TIER1_1HZ),
            "10Hz": len(TIER2_10HZ),
            "100Hz": len(TIER3_100HZ),
        },
        "n_raw_features": int(ds.X_raw.shape[1]),
        "n_shape_features": int(ds.X_shape.shape[1]),
        "nan_count": ds.nan_count,
        "exact_duplicates": ds.exact_duplicates,
        "regimes": regimes,
        "sql_assertions": assertions,
    }


def run_sql_assertions(conn: sqlite3.Connection, ds: HydraulicDataset) -> list[dict[str, Any]]:
    """Run 8 mandatory SQLite data-quality assertions on UCI #447."""
    cur = conn.cursor()
    checks: list[tuple[str, Any, Any, bool, str]] = []

    val = cur.execute("SELECT COUNT(*) FROM bronze_cycles").fetchone()[0]
    checks.append(("bronze_total_2205", val, EXPECTED_CYCLES, val == EXPECTED_CYCLES, "Exact UCI #447 cycle count"))

    ok_samples = ds.nan_count == 0 and ds.total_samples == EXPECTED_TOTAL_SAMPLES
    checks.append(("zero_nulls_and_96m_samples", ds.total_samples, EXPECTED_TOTAL_SAMPLES, ok_samples, "Zero NaNs across 96,314,400 samples"))

    cooler_seq = [r[0] for r in cur.execute("SELECT cooler_state FROM bronze_cycles ORDER BY cycle_idx ASC").fetchall()]
    transitions = sum(1 for i in range(1, len(cooler_seq)) if cooler_seq[i] != cooler_seq[i - 1])
    checks.append(("three_contiguous_cooler_blocks", transitions, 2, transitions == 2, "Exactly 2 cooler transitions (3 contiguous blocks)"))

    dims = cur.execute(
        "SELECT COUNT(DISTINCT cooler_state), COUNT(DISTINCT valve_state), "
        "COUNT(DISTINCT pump_leak_state), COUNT(DISTINCT accum_pressure) FROM bronze_cycles"
    ).fetchone()
    checks.append(("four_fault_subsystems_populated", list(dims), [3, 4, 3, 4], list(dims) == [3, 4, 3, 4], "All 4 hydraulic fault subsystems populated"))

    st0 = cur.execute("SELECT COUNT(*) FROM bronze_cycles WHERE stable_flag = 0").fetchone()[0]
    st1 = cur.execute("SELECT COUNT(*) FROM bronze_cycles WHERE stable_flag = 1").fetchone()[0]
    checks.append(("stable_and_unstable_counts", [st0, st1], [1449, 756], (st0 == 1449 and st1 == 756), "Stable (1449) and transient unstable (756) cycles"))

    n_tot = cur.execute("SELECT COUNT(*) FROM bronze_cycles").fetchone()[0]
    n_uniq = cur.execute("SELECT COUNT(DISTINCT row_hash) FROM bronze_cycles").fetchone()[0]
    dups = n_tot - n_uniq
    checks.append(("zero_exact_cycle_duplicates", dups, 0, dups == 0, "Zero exact duplicate cycle feature vectors"))

    comp_blocks = cur.execute(
        "SELECT COUNT(*) FROM silver_regime_audit WHERE n_compound_ge2 > 0"
    ).fetchone()[0]
    checks.append(("compound_faults_present", comp_blocks, 3, comp_blocks == 3, "Compound (>=2 simultaneous) faults in all 3 cooler blocks"))

    acc_c3 = cur.execute("SELECT n_accum_130 FROM silver_regime_audit WHERE cooler_state = 3").fetchone()[0]
    acc_c20 = cur.execute("SELECT n_accum_130 FROM silver_regime_audit WHERE cooler_state = 20").fetchone()[0]
    acc_c100 = cur.execute("SELECT n_accum_130 FROM silver_regime_audit WHERE cooler_state = 100").fetchone()[0]
    ok_prior = acc_c3 == 333 and acc_c20 == 133 and acc_c100 == 133
    checks.append(("accum_prior_shift_across_blocks", [acc_c3, acc_c20, acc_c100], [333, 133, 133], ok_prior, "Accumulator 130 bar prior shift in Hot-Oil block"))

    results = [
        {"name": n, "observed": o, "expected": e, "passed": bool(p), "note": note}
        for n, o, e, p, note in checks
    ]
    if not all(r["passed"] for r in results):
        failed = [r["name"] for r in results if not r["passed"]]
        raise AssertionError(f"Warehouse SQL assertions failed: {failed}")
    return results


def export_sample_files(
    ds: HydraulicDataset,
    sample_csv: Path = SAMPLE_CSV_PATH,
    sample_json: Path = SAMPLE_CYCLE_PATH,
    preferred_cycle_code: str | None = None,
) -> None:
    """Export 60 balanced cycles CSV and 1 real rescue cycle JSON for offline CLI/API."""
    sample_csv.parent.mkdir(parents=True, exist_ok=True)
    picked: list[int] = []
    # 20 cycles per cooler block, evenly spaced across valve states
    for c in COOLER_CODES:
        idxs = np.where(ds.cooler == c)[0]
        step = max(1, len(idxs) // 20)
        picked.extend(int(i) for i in idxs[::step][:20])

    with sample_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cycle_code",
                "cooler_state",
                "valve_state",
                "pump_leak_state",
                "accum_pressure",
                "stable_flag",
                *RAW_FEATURE_NAMES[:16],
                *SHAPE_FEATURE_NAMES[:8],
            ]
        )
        for i in picked:
            w.writerow(
                [
                    ds.cycle_codes[i],
                    int(ds.cooler[i]),
                    int(ds.valve[i]),
                    int(ds.pump[i]),
                    int(ds.accum[i]),
                    int(ds.stable[i]),
                    *[round(float(v), 6) for v in ds.X_raw[i, :16]],
                    *[round(float(v), 6) for v in ds.X_shape[i, :8]],
                ]
            )

    if preferred_cycle_code and preferred_cycle_code in ds.cycle_codes:
        idx = ds.cycle_codes.index(preferred_cycle_code)
    else:
        c3_v = np.where((ds.cooler == 3) & (ds.valve == 73))[0]
        idx = int(c3_v[0]) if len(c3_v) else 0

    payload = {
        "cycle_code": ds.cycle_codes[idx],
        "cooler_state": int(ds.cooler[idx]),
        "stable_flag": int(ds.stable[idx]),
        "true_valve_reference": int(ds.valve[idx]),
        "true_pump_reference": int(ds.pump[idx]),
        "true_accum_reference": int(ds.accum[idx]),
        "t23_shape_features": [round(float(v), 6) for v in ds.X_shape[idx, IDX_T23]],
        "t1_raw_features": [round(float(v), 6) for v in ds.X_raw[idx, IDX_T1]],
    }
    sample_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
