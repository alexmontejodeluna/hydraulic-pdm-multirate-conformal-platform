"""Configuration constants for UCI #447 Hydraulic Condition Monitoring platform."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_ZIP_PATH = DATA_RAW_DIR / "uci447_hydraulic.zip"
FEATURES_CACHE_PATH = DATA_RAW_DIR / "uci447_features_cache.npz"
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"
DOCS_DIR = PROJECT_ROOT / "docs"
EXAMPLES_DIR = PROJECT_ROOT / "examples"

WAREHOUSE_PATH = RESULTS_DIR / "warehouse.sqlite"
LEDGER_PATH = RESULTS_DIR / "audit_ledger.sqlite"
METRICS_PATH = RESULTS_DIR / "metrics.json"
SERVING_MODEL_PATH = RESULTS_DIR / "serving_model.json"
BENCHMARK_CSV_PATH = RESULTS_DIR / "hydraulic_benchmark.csv"
DOSSIER_PATH = RESULTS_DIR / "hydraulic_pdm_dossier.md"
STUDIO_HTML_PATH = DOCS_DIR / "index.html"
SAMPLE_CSV_PATH = EXAMPLES_DIR / "sample_uci447_slice.csv"
SAMPLE_CYCLE_PATH = EXAMPLES_DIR / "sample_cycle.json"

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/447/"
    "condition+monitoring+of+hydraulic+systems.zip"
)
UCI_DOI = "10.24432/C5CW21"
UCI_LICENSE = "CC BY 4.0"
UCI_CITATION = (
    "Helwig, N., Pignanelli, E., & Schütze, A. (2015). Condition monitoring of a complex "
    "hydraulic system using multivariate statistics. IEEE I2MTC, pp. 210-215. "
    "ZeMA gGmbH / UCI ML Repository #447."
)
EXPECTED_RAW_SHA256 = (
    "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
)
EXPECTED_ZIP_BYTES = 76601704
EXPECTED_CYCLES = 2205
EXPECTED_TOTAL_SAMPLES = 96314400  # 2205 * (8*60 + 2*600 + 7*6000)
RANDOM_SEED = 2026

# Multi-rate sensor tiers
TIER1_1HZ = ["TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]      # 8 sensors x 60 pts
TIER2_10HZ = ["FS1", "FS2"]                                             # 2 sensors x 600 pts
TIER3_100HZ = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1"]       # 7 sensors x 6000 pts
ALL_SENSORS = TIER1_1HZ + TIER2_10HZ + TIER3_100HZ                      # 17 sensors

FEATURES_PER_SENSOR = 8
RAW_STAT_NAMES = ["mean", "std", "q10", "q50", "q90", "slope", "mid_minus_early", "d1"]
SHAPE_STAT_NAMES = ["iqr_norm", "med_bias_norm", "early_norm", "mid_norm", "late_norm", "d1_norm", "std", "slope"]

RAW_FEATURE_NAMES = [f"{s}_raw_{st}" for s in ALL_SENSORS for st in RAW_STAT_NAMES]
SHAPE_FEATURE_NAMES = [f"{s}_shp_{st}" for s in ALL_SENSORS for st in SHAPE_STAT_NAMES]

SENSOR_TIER_MAP = {
    **{s: "1Hz" for s in TIER1_1HZ},
    **{s: "10Hz" for s in TIER2_10HZ},
    **{s: "100Hz" for s in TIER3_100HZ},
}

# Column indices into the 136-feature sensor order (ALL_SENSORS)
def sensor_cols(sensors: list[str]) -> list[int]:
    cols: list[int] = []
    for s in sensors:
        idx = ALL_SENSORS.index(s)
        cols.extend(range(idx * FEATURES_PER_SENSOR, (idx + 1) * FEATURES_PER_SENSOR))
    return cols

IDX_T1 = sensor_cols(TIER1_1HZ)                       # 64
IDX_T12 = sensor_cols(TIER1_1HZ + TIER2_10HZ)         # 80
IDX_T23 = sensor_cols(TIER2_10HZ + TIER3_100HZ)       # 72
IDX_ALL = list(range(len(ALL_SENSORS) * FEATURES_PER_SENSOR))  # 136

# Target label definitions (sorted raw codes -> class indices)
COOLER_CODES = [3, 20, 100]
COOLER_LABELS = ["3% (Hot-Oil Failure)", "20% (Reduced)", "100% (Full Efficiency)"]

VALVE_CODES = [73, 80, 90, 100]
VALVE_LABELS = ["73% (Close Failure)", "80% (Severe Lag)", "90% (Small Lag)", "100% (Optimal)"]

PUMP_CODES = [0, 1, 2]
PUMP_LABELS = ["0 (No Leakage)", "1 (Weak Leak)", "2 (Severe Leak)"]

ACCUM_CODES = [90, 100, 115, 130]
ACCUM_LABELS = ["90 bar (Close Failure)", "100 bar (Severe)", "115 bar (Reduced)", "130 bar (Optimal)"]

# Conformal & ACI defaults
CONFORMAL_ALPHA = 0.05
ACI_GAMMA = 0.02
ACI_WINDOW = 150
RECALIBRATION_SET_SIZE_THRESHOLD = 2.0

# Strictly illustrative ISO 17359 industrial PdM cost parameters (EUR per cycle event)
ILLUSTRATIVE_MISSED_FAULT_EUR = 1800.0
ILLUSTRATIVE_HITL_INSPECTION_EUR = 140.0

DISCLAIMER_TEXT = (
    "DISCLAIMER: Educational and research benchmark only. NOT certified for industrial "
    "safety, pressurized hydraulic vessels, or ISO 17359 / ISO 13849 compliance. "
    "All EUR maintenance cost figures are strictly illustrative scenarios."
)
