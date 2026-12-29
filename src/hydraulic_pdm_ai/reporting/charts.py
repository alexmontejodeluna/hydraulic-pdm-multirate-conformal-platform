"""Generate 3 publication-grade 4-panel 180 dpi PNG figures from metrics.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydraulic_pdm_ai.config import ASSETS_DIR, PUMP_CODES, VALVE_CODES

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    }
)

P = {
    "navy": "#0F172A",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#64748B",
}


def _find_conf(metrics: dict[str, Any], key: str) -> dict[str, Any]:
    for c in metrics["benchmark"]["conformal"]:
        if c["scheme_key"] == key:
            return c
    raise KeyError(key)


def generate_all_charts(metrics: dict[str, Any], out_dir: Path = ASSETS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _chart_multirate_thermal_paradox(metrics, out_dir / "hydraulic_multirate_thermal_paradox.png"),
        _chart_conformal_and_pdm_cost(metrics, out_dir / "hydraulic_conformal_and_pdm_cost.png"),
        _chart_sensors_and_cases(metrics, out_dir / "hydraulic_sensors_and_cases.png"),
    ]


def _chart_multirate_thermal_paradox(metrics: dict[str, Any], path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), dpi=180)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.87, bottom=0.10, wspace=0.22, hspace=0.39)
    fig.suptitle(
        "UCI #447 Hydraulic PdM (2,205 ciclos · 17 sensores · 96.3M muestras): Paradoja Multivelocidad y Deriva Térmica",
        fontsize=12.2,
        fontweight="bold",
        color=P["navy"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "ZeMA gGmbH / Helwig et al. (2015) · DOI 10.24432/C5CW21 · CC BY 4.0 · Alejandro Montejo de Luna · Uso educativo (no ISO 13849)",
        ha="center",
        fontsize=8.2,
        color=P["slate"],
    )

    f_keys = ["T1_1Hz_raw", "T1_T2_10Hz_raw", "ALL_100Hz_raw", "T2_T3_raw_noTemp", "T2_T3_shape_noDC", "ALL_shape_noDC"]
    f_lbls = ["T1 1Hz\nraw", "T1+T2\n10Hz", "ALL 100Hz\nraw", "T2+T3 raw\nsin Temp", "T2+T3\nshape", "ALL\nshape"]
    x = np.arange(len(f_keys))
    w = 0.21

    for ax, t_key, title, ylim_top in [
        (axes[0, 0], "valve", "A. Válvula (4 estados): DC-stripped shape gana en Hot-Oil y Unstable", 114),
        (axes[0, 1], "pump_leak", "B. Fuga Bomba (3 estados): T1 1Hz barato vence a ALL 100Hz en Cold-Oil", 118),
        (axes[1, 0], "accumulator", "C. Acumulador (4 presiones): colapso severo en cambio térmico + prior", 108),
    ]:
        by_k = {r["feature_key"]: r for r in metrics["benchmark"]["matrix"][t_key]}
        r_vals = [by_k[k]["random_acc"] * 100.0 for k in f_keys]
        h_vals = [by_k[k]["hot_oil_acc"] * 100.0 for k in f_keys]
        c_vals = [by_k[k]["cold_oil_acc"] * 100.0 for k in f_keys]
        u_vals = [by_k[k]["unstable_acc"] * 100.0 for k in f_keys]

        ax.bar(x - 1.5 * w, r_vals, width=w, color=P["navy"], label="Random 80/20")
        ax.bar(x - 0.5 * w, h_vals, width=w, color=P["crimson"], label="Hot-Oil (C=3)")
        ax.bar(x + 0.5 * w, c_vals, width=w, color=P["blue"], label="Cold-Oil (C=100)")
        ax.bar(x + 1.5 * w, u_vals, width=w, color=P["teal"], label="Unstable (flag=1)")
        ax.set_xticks(x)
        ax.set_xticklabels(f_lbls, fontsize=7.4)
        ax.set_ylim(0, ylim_top)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.legend(loc="upper center", fontsize=6.9, ncol=4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: Cooler blocks thermal structure & Accumulator 130 bar prior shift
    ax = axes[1, 1]
    regimes = metrics["warehouse"]["regimes"]
    xr = np.arange(len(regimes))
    rlbls = [f"Cooler={r['cooler_state']}%\n(TS1 {r['ts1_mean_c']:.1f}°C)" for r in regimes]
    v_opt = [r["valve_counts"]["100"] for r in regimes]
    a_130 = [r["accum_counts"]["130"] for r in regimes]
    p_ok = [r["pump_counts"]["0"] for r in regimes]
    comp = [r["n_compound_ge2"] for r in regimes]
    ww = 0.2
    ax.bar(xr - 1.5 * ww, v_opt, width=ww, color=P["teal"], label="Válvula óptima (100)")
    ax.bar(xr - 0.5 * ww, p_ok, width=ww, color=P["blue"], label="Bomba sana (0)")
    ax.bar(xr + 0.5 * ww, a_130, width=ww, color=P["amber"], label="Acum. óptimo (130 bar)")
    ax.bar(xr + 1.5 * ww, comp, width=ww, color=P["crimson"], label="Fallos compuestos (≥2)")
    for i, val in enumerate(a_130):
        ax.text(xr[i] + 0.5 * ww, val + 14, str(val), ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=P["amber"])
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls, fontsize=8.0)
    ax.set_ylim(0, 860)
    ax.set_ylabel("N.º ciclos reales")
    ax.set_title("D. 3 bloques térmicos contiguos (2 transiciones) y shift acumulador")
    ax.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _chart_conformal_and_pdm_cost(metrics: dict[str, Any], path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), dpi=180)
    fig.subplots_adjust(left=0.072, right=0.975, top=0.87, bottom=0.11, wspace=0.22, hspace=0.41)
    fig.suptitle(
        "Inferencia Conformal 95% (LAC / Mondrian / Online ACI) y Triaje ISO 17359 (Costes Ilustrativos)",
        fontsize=12.4,
        fontweight="bold",
        color=P["navy"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "Online ACI causal 1-paso (Gibbs & Candès 2021) · Tarifas ILUSTRATIVAS: €1,800 fallo / €140 inspección HITL · Alejandro Montejo de Luna",
        ha="center",
        fontsize=8.2,
        color=P["slate"],
    )

    pairs = [
        ("Valve Hot\nALL 100Hz", "valve_hot_all100_static", "valve_hot_all100_aci"),
        ("Valve Hot\nT2+T3 shape", "valve_hot_shape_static", "valve_hot_shape_aci"),
        ("Valve Unst.\nT2+T3 shape", "valve_unst_shape_static", "valve_unst_shape_aci"),
        ("Accum Hot\nT2+T3 shape", "accum_hot_shape_static", "accum_hot_shape_aci"),
        ("Pump Cold\nT1 1Hz", "pump_cold_t1_static", "pump_cold_t1_aci"),
        ("Pump Cold\nALL 100Hz", "pump_cold_all100_static", "pump_cold_all100_aci"),
    ]
    xp = np.arange(len(pairs))
    w = 0.34

    # Panel A: Coverage Static LAC vs Online ACI
    ax = axes[0, 0]
    st_cov = [_find_conf(metrics, s)["coverage"] * 100.0 for _, s, _ in pairs]
    ac_cov = [_find_conf(metrics, a)["coverage"] * 100.0 for _, _, a in pairs]
    ax.axhline(95.0, color=P["navy"], linestyle=":", linewidth=1.6, label="Objetivo 95.0%")
    b1 = ax.bar(xp - w / 2, st_cov, width=w, color=P["crimson"], label="LAC fijo")
    b2 = ax.bar(xp + w / 2, ac_cov, width=w, color=P["teal"], label="Online ACI")
    for bar, v in zip(b1, st_cov):
        if 89.0 <= v < 95.5:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 3.0, f"{v:.0f}%", ha="center", va="top", fontsize=6.4, fontweight="bold", color="white")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5, color=P["crimson"])
    for bar, v in zip(b2, ac_cov):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=P["teal"])
    ax.set_xticks(xp)
    ax.set_xticklabels([l for l, _, _ in pairs], fontsize=7.1)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Cobertura (%)")
    ax.set_title("A. Cobertura 95%: LAC fijo vs Online ACI bajo shift")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Mean Set Size vs RECALIBRATION_ALERT
    ax = axes[0, 1]
    thr = metrics["benchmark"]["aci_params"]["recalibration_set_size_threshold"]
    st_sz = [_find_conf(metrics, s)["mean_set_size"] for _, s, _ in pairs]
    ac_sz = [_find_conf(metrics, a)["mean_set_size"] for _, _, a in pairs]
    ax.axhline(thr, color=P["crimson"], linestyle="--", linewidth=1.5, label=f"RECALIBRATION_ALERT (>{thr:.1f})")
    ax.bar(xp - w / 2, st_sz, width=w, color=P["slate"], label="LAC fijo")
    ax.bar(xp + w / 2, ac_sz, width=w, color=P["amber"], label="Online ACI")
    ax.set_xticks(xp)
    ax.set_xticklabels([l for l, _, _ in pairs], fontsize=7.1)
    ax.set_ylim(0, 4.4)
    ax.set_ylabel("Tamaño medio |C(x)| (clases)")
    ax.set_title("B. Explosión de incertidumbre y alerta de recalibración")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: Illustrative ISO 17359 Cost (Valve Hot-Oil)
    ax = axes[1, 0]
    hp = metrics["economics"]["hot_oil_policies"]
    xh = np.arange(len(hp))
    costs_k = [p["cost_eur_per_1k"] / 1000.0 for p in hp]
    cols = [P["crimson"], P["purple"], P["blue"], P["amber"], "#0EA5E9", P["teal"]]
    lbls_h = ["T1 1Hz\n(punto)", "ALL 100\n(punto)", "Shape\n(punto)", "ALL 100\n+ ACI", "Shape\n+ LAC", "Shape\n+ ACI"]
    bars = ax.bar(xh, costs_k, width=0.64, color=cols)
    mx = max(costs_k)
    for bar, val in zip(bars, costs_k):
        ax.text(bar.get_x() + bar.get_width() / 2, val + mx * 0.02, f"€{val:.0f}k", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=P["navy"])
    ax.set_xticks(xh)
    ax.set_xticklabels(lbls_h, fontsize=7.4)
    ax.set_ylim(0, mx * 1.24)
    ax.set_ylabel("Miles de € / 1.000 ciclos (ILUSTR.)")
    ax.set_title("C. Coste ilustrativo Valve Hot-Oil (€1,800 / €140)")

    # Panel D: Routing breakdown (Valve Hot-Oil & Unstable Conformal HITL)
    ax = axes[1, 1]
    sel = [hp[3], hp[4], hp[5], metrics["economics"]["unstable_policies"][3], metrics["economics"]["unstable_policies"][4]]
    slbls = ["Hot\nALL+ACI", "Hot\nShp+LAC", "Hot\nShp+ACI", "Unst.\nShp+Mond", "Unst.\nShp+ACI"]
    xs = np.arange(len(sel))
    auto_ok = np.array([(p["auto_accept_rate"] - p["singleton_error_rate"]) * 100.0 for p in sel])
    hitl = np.array([p["hitl_inspection_rate"] * 100.0 for p in sel])
    serr = np.array([p["singleton_error_rate"] * 100.0 for p in sel])
    ax.bar(xs, auto_ok, width=0.56, color=P["teal"], label="Auto-acepta correcto")
    ax.bar(xs, hitl, bottom=auto_ok, width=0.56, color=P["amber"], label="Inspección HITL (|C|>1)")
    ax.bar(xs, serr, bottom=auto_ok + hitl, width=0.56, color=P["crimson"], label="Error auto-aceptado (€1,800)")
    for i in range(len(sel)):
        if auto_ok[i] >= 8:
            ax.text(xs[i], auto_ok[i] / 2, f"{auto_ok[i]:.0f}%", ha="center", va="center", color="white", fontsize=7.4, fontweight="bold")
        if hitl[i] >= 8:
            ax.text(xs[i], auto_ok[i] + hitl[i] / 2, f"{hitl[i]:.0f}%", ha="center", va="center", color=P["navy"], fontsize=7.4, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=7.5)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Porcentaje de ciclos (%)")
    ax.set_title("D. Desglose de enrutamiento conformal HITL")
    ax.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _chart_sensors_and_cases(metrics: dict[str, Any], path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), dpi=180)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.87, bottom=0.10, wspace=0.25, hspace=0.39)
    fig.suptitle(
        "Importancia de los 17 Sensores (1/10/100 Hz) y 2 Casos Reales de Rescate (Hot-Oil Valve & Cold-Oil Pump)",
        fontsize=12.1,
        fontweight="bold",
        color=P["navy"],
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        "Permutación agrupada (8 rasgos × 17 sensores) · Color por frecuencia de muestreo · Alejandro Montejo de Luna",
        ha="center",
        fontsize=8.2,
        color=P["slate"],
    )

    tier_col = {"1Hz": P["amber"], "10Hz": P["teal"], "100Hz": P["blue"]}

    # Panel A: Valve sensor importance (DC-stripped shape)
    ax = axes[0, 0]
    v_imp = list(reversed(metrics["explain"]["valve_sensor_importance"]))
    ax.barh(np.arange(len(v_imp)), [r["accuracy_drop_pp"] for r in v_imp], color=[tier_col[r["tier"]] for r in v_imp], height=0.72)
    ax.set_yticks(np.arange(len(v_imp)))
    ax.set_yticklabels([f"{r['sensor_id']} ({r['tier']})" for r in v_imp], fontsize=7.0)
    ax.set_xlabel("Caída accuracy al permutar 8 rasgos (pp)")
    ax.set_title("A. Válvula Hot-Oil: importancia por sensor (shape)")

    # Panel B: Pump sensor importance (raw -> thermal drift sensors)
    ax = axes[0, 1]
    p_imp = list(reversed(metrics["explain"]["pump_sensor_importance"]))
    ax.barh(np.arange(len(p_imp)), [r["accuracy_drop_pp"] for r in p_imp], color=[tier_col[r["tier"]] for r in p_imp], height=0.72)
    ax.set_yticks(np.arange(len(p_imp)))
    ax.set_yticklabels([f"{r['sensor_id']} ({r['tier']})" for r in p_imp], fontsize=7.0)
    ax.set_xlabel("Caída accuracy al permutar 8 rasgos (pp)")
    ax.set_title("B. Bomba Cold-Oil: sensores 100Hz dañan bajo shift")

    # Panel C: Case 1 - Hot-Oil Valve Rescue
    ax = axes[1, 0]
    vc = metrics["explain"]["hot_oil_valve_rescue"]
    xv = np.arange(len(VALVE_CODES))
    w = 0.25
    ax.bar(xv - w, [vc["probs_t1_1hz"][str(c)] * 100.0 for c in VALVE_CODES], width=w, color=P["amber"], label=f"T1 1Hz ({vc['pred_t1_1hz']})")
    ax.bar(xv, [vc["probs_all100_raw"][str(c)] * 100.0 for c in VALVE_CODES], width=w, color=P["crimson"], label=f"ALL 100Hz ({vc['pred_all100_raw']})")
    ax.bar(xv + w, [vc["probs_t23_shape"][str(c)] * 100.0 for c in VALVE_CODES], width=w, color=P["teal"], label=f"T2+T3 shape ({vc['pred_t23_shape']})")
    ax.set_xticks(xv)
    ax.set_xticklabels([f"V={c}%" for c in VALVE_CODES])
    ax.set_ylim(0, 128)
    ax.set_ylabel("Probabilidad predicha (%)")
    ax.set_title(f"C. Rescate real {vc['cycle_code']} (C=3 · Real: V={vc['true_valve']}%)")
    ax.legend(loc="upper center", fontsize=6.8, ncol=3, frameon=True, facecolor="white", framealpha=0.94)
    ax.text(0.98, 0.78, f"ACI set: {vc['aci_set']}\nCubierto: {'SÍ' if vc['aci_covers_true'] else 'NO'}", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=P["teal"], lw=0.9))

    # Panel D: Case 2 - Cold-Oil Pump Leak Trap
    ax = axes[1, 1]
    pc = metrics["explain"]["cold_oil_pump_trap"]
    xp = np.arange(len(PUMP_CODES))
    w = 0.32
    ax.bar(xp - w / 2, [pc["probs_all100_raw"][str(c)] * 100.0 for c in PUMP_CODES], width=w, color=P["crimson"], label=f"ALL 100Hz raw (pred={pc['pred_all100_raw']})")
    ax.bar(xp + w / 2, [pc["probs_t1_1hz"][str(c)] * 100.0 for c in PUMP_CODES], width=w, color=P["teal"], label=f"T1 1Hz raw (pred={pc['pred_t1_1hz']})")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"Pump={c}" for c in PUMP_CODES])
    ax.set_ylim(0, 122)
    ax.set_ylabel("Probabilidad predicha (%)")
    ax.set_title(f"D. Trampa real {pc['cycle_code']} (C=100 · Real: Pump={pc['true_pump']})")
    ax.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.94)
    ax.text(0.03, 0.78, f"ACI set: {pc['aci_set']}\nCubierto: {'SÍ' if pc['aci_covers_true'] else 'NO'}", transform=ax.transAxes, ha="left", va="top", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=P["teal"], lw=0.9))

    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
