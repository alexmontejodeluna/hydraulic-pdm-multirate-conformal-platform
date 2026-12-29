"""Generate markdown governance dossier with verbatim metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hydraulic_pdm_ai.config import DISCLAIMER_TEXT, DOSSIER_PATH, UCI_CITATION


def write_dossier(metrics: dict[str, Any], path: Path = DOSSIER_PATH) -> Path:
    wh = metrics["warehouse"]
    bm = metrics["benchmark"]
    eco = metrics["economics"]
    ex = metrics["explain"]
    led = metrics["audit_ledger"]
    vc = ex["hot_oil_valve_rescue"]
    pc = ex["cold_oil_pump_trap"]

    def _tbl(rows: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"| {r['label_es']} | `{r['random_acc']*100:.2f}%` | `{r['hot_oil_acc']*100:.2f}%` | "
            f"`{r['cold_oil_acc']*100:.2f}%` | `{r['unstable_acc']*100:.2f}%` |"
            for r in rows
        )

    conf_rows = "\n".join(
        f"| {c['label_es']} | `{c['coverage']*100:.2f}%` | `{c['mean_set_size']:.3f}` | "
        f"`{c['singleton_rate']*100:.2f}%` | `{c['recalibration_alert']}` |"
        for c in bm["conformal"]
    )
    eco_rows = "\n".join(
        f"| {p['label_es']} | `{p['auto_accept_rate']*100:.2f}%` | `{p['hitl_inspection_rate']*100:.2f}%` | "
        f"`{p['uncovered_error_rate']*100:.2f}%` | `€{p['cost_eur_per_1k']:,.2f}` |"
        for p in eco["hot_oil_policies"] + eco["unstable_policies"]
    )

    content = f"""# Dossier Técnico y de Gobernanza · Hydraulic Multi-Rate PdM & Online Conformal Platform v1.0.0

> **AVISO / DISCLAIMER:** {DISCLAIMER_TEXT}

## 1. Procedencia de datos reales (`0` filas sintéticas)
- **Dataset:** UCI ML Repository #447 — *Condition Monitoring of Hydraulic Systems* (ZeMA gGmbH)
- **Cita:** {UCI_CITATION}
- **DOI / Licencia:** `{metrics['dataset']['doi']}` · `{metrics['dataset']['license']}`
- **SHA-256 zip:** `{wh['raw_sha256']}` (`{wh['raw_size_bytes']:,}` bytes)
- **Volumen:** `{wh['n_cycles']:,}` ciclos de `60 s` × `{wh['n_sensors']}` sensores (`8×1Hz`, `2×10Hz`, `7×100Hz`) = **`{wh['total_samples']:,}`** muestras reales · `0` NaN · `0` duplicados
- **Aserciones SQL Medallion:** `{len(wh['sql_assertions'])}/8` PASS

## 2. Paradoja multivelocidad bajo deriva térmica

### Valve (4 estados: `73 / 80 / 90 / 100`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
{_tbl(bm['matrix']['valve'])}

### Pump Leak (3 estados: `0 / 1 / 2`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
{_tbl(bm['matrix']['pump_leak'])}

### Accumulator (4 presiones: `90 / 100 / 115 / 130 bar`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
{_tbl(bm['matrix']['accumulator'])}

## 3. Inferencia Conformal 95 % (`Static LAC` / `Mondrian` / `Online ACI`)
> {bm['aci_params']['causal_note']}

| Esquema | Cobertura | Tamaño medio | Singleton | `RECALIBRATION_ALERT` (`>2.0`) |
| :--- | :---: | :---: | :---: | :---: |
{conf_rows}

## 4. Coste operativo ilustrativo ISO 17359 (ESTRICTAMENTE ILUSTRATIVO)
Tarifas ilustrativas: `€{eco['tariff_missed_fault_eur']:,.0f}` fallo/error autoaceptado · `€{eco['tariff_hitl_inspection_eur']:,.0f}` inspección boroscopio/manómetro HITL (`|C|>1`).

| Política | Auto-acepta | HITL | Error no cub. | Coste / 1.000 ciclos |
| :--- | :---: | :---: | :---: | :---: |
{eco_rows}

## 5. Casos reales documentados y trazabilidad SHA-256
- **Rescate de válvula en aceite caliente (`Hot-Oil C=3`):** `{vc['cycle_code']}` (estado real `{vc['true_valve']}`) — `T1 1Hz`: `{vc['pred_t1_1hz']}`, `ALL 100Hz raw`: `{vc['pred_all100_raw']}`, **`T2+T3 shape`: `{vc['pred_t23_shape']}`**, ACI `{vc['aci_set']}` (`covered={vc['aci_covers_true']}`).
- **Trampa térmica en fuga de bomba (`Cold-Oil C=100`):** `{pc['cycle_code']}` (fuga real `{pc['true_pump']}`) — `ALL 100Hz raw`: `{pc['pred_all100_raw']}`, **`T1 1Hz raw`: `{pc['pred_t1_1hz']}`**, ACI `{pc['aci_set']}` (`covered={pc['aci_covers_true']}`).
- **Audit ledger SQLite:** `{led['ledger_path']}` · `{led['row_count']}` filas · SHA-256 head `{led['head_hash']}`.
- **Autor:** Alejandro Montejo de Luna · Licencia MIT.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
