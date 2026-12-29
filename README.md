# Hydraulic Multi-Rate PdM & Online Conformal Platform (`v1.0.0`)

[![Tests](https://github.com/alexmontejodeluna/hydraulic-pdm-multirate-conformal-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/hydraulic-pdm-multirate-conformal-platform/actions/workflows/tests.yml)
[![Interactive Studio](https://img.shields.io/badge/Live_Studio-GitHub_Pages-0d9488)](https://alexmontejodeluna.github.io/hydraulic-pdm-multirate-conformal-platform/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Data: UCI #447](https://img.shields.io/badge/Data-UCI_%23447_(CC_BY_4.0)-1e293b)](https://doi.org/10.24432/C5CW21)

**Author:** Alejandro Montejo de Luna · **Real data:** `2,205` physical 60 s cycles × `17` multi-rate sensors (`8×1 Hz`, `2×10 Hz`, `7×100 Hz`) = **`96,314,400` real samples** (`0` synthetic rows, `0` NaNs).

> **DISCLAIMER:** Educational and research benchmark only. **NOT certified** for industrial safety, pressurized hydraulic vessels, or ISO 17359 / ISO 13849 compliance. All EUR maintenance cost figures (`€1,800` missed fault / `€140` HITL inspection) are **strictly illustrative** scenarios.

---

## Live Interactive Studio (Zero-CDN, Offline-First)
- **GitHub Pages (7-tab Spanish Studio):** https://alexmontejodeluna.github.io/hydraulic-pdm-multirate-conformal-platform/
- **Governance Dossier:** [results/hydraulic_pdm_dossier.md](results/hydraulic_pdm_dossier.md)
- **Teaching Guide (16 h):** [docs/guia_docente_16h.md](docs/guia_docente_16h.md) · **Rubric:** [docs/rubrica_hidraulica_pdm.md](docs/rubrica_hidraulica_pdm.md) · **Architecture:** [docs/arquitectura_hidraulica_aci.md](docs/arquitectura_hidraulica_aci.md)

---

## Key Verified Findings (`results/metrics.json`)

![Multi-rate paradox and thermal shift](assets/hydraulic_multirate_thermal_paradox.png)

### 1. The Multi-Rate Paradox Under Thermal-Block Shift
UCI #447 contains **only 2 cooler transitions** (3 contiguous thermal blocks: `C=3%` Hot-Oil `TS1=55.0°C`, `C=20%` `45.5°C`, `C=100%` Cold-Oil `36.0°C`), plus an accumulator `130 bar` prior shift (`333` vs `133` cycles).

- **Pump Leak Cold-Oil Paradox (`Cooler=100`):** Cheap **1 Hz** sensors (`T1_1Hz_raw`, Softmax) hit **`93.25%`** accuracy, beating **ALL 17 sensors (100 Hz)** **`58.84%`** by **`+34.41 pp`** (despite `99.55%` random-split accuracy — a **`−40.71 pp`** drop!). Even `T1_1Hz_raw (OvR HistGBT)` falls to `62.08%` in Cold-Oil.
- **Proportional Valve Rescue (`T2+T3 shape`, DC-stripped):** Removing additive thermal DC offset from flow/pressure waveforms lifts `Valve` from `53.42%` (`T1 1Hz`) and `63.11%` (`ALL 100 Hz raw`) to **`73.22%`** in Hot-Oil (**`+19.80 pp` / `+10.11 pp`**) and **`77.25%`** in Unstable transients (**`+63.89 pp`** over `T1 1Hz`!). `T2_T3_shape_noDC (OvR HistGBT)` achieves **`98.41%` Random**, **`74.73%` Hot-Oil**, **`100.00%` Cold-Oil**, and **`99.87%` Unstable**.
- **Cooler sanity check (`T1_1Hz_raw`):** **`100.00%`** accuracy / **`100.00%`** Macro-F1.

| Target / Feature Set | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Valve** · `T1 1 Hz raw (64)` | `59.64%` | `53.42%` | `16.87%` | `13.36%` |
| **Valve** · `ALL 100 Hz raw (136)` | `76.42%` | `63.11%` | `32.39%` | `71.83%` |
| **Valve** · `T2+T3 shape sin DC (72)` | `88.89%` | **`73.22%`** | `38.73%` | **`77.25%`** |
| **Valve** · `T2+T3 shape (OvR HistGBT)` | **`98.41%`** | **`74.73%`** | **`100.00%`** | **`99.87%`** |
| **Pump** · `T1 1 Hz raw (64)` | `98.86%` | `77.32%` | **`93.25%`** | `99.87%` |
| **Pump** · `ALL 100 Hz raw (136)` | **`99.55%`** | `73.77%` | `58.84%` | `100.00%` |
| **Accum** · `T2+T3 shape sin DC (72)` | `82.35%` | `32.38%` | `33.33%` | `72.22%` |
| **Accum** · `T2+T3 shape (OvR HistGBT)` | `79.64%` | `44.54%` | `46.96%` | **`84.52%`** |

---

![Conformal 95% and illustrative ISO 17359 cost](assets/hydraulic_conformal_and_pdm_cost.png)

### 2. Conformal 95% (`LAC` / `Mondrian` / `Online ACI`)
> Online ACI updates `alpha_t` causally 1-step-ahead (`gamma=0.02`, `window=150`). Real plants with delayed teardown inspections experience wider transient coverage dips.

| Conformal Scheme | Coverage | Mean `|C|` | Singleton | `RECALIBRATION_ALERT` (`>2.0`) |
| :--- | :---: | :---: | :---: | :---: |
| Valve Hot-Oil · `ALL 100Hz` + Static LAC | `64.21%` | `1.000` | `100.00%` | `False` |
| Valve Hot-Oil · `ALL 100Hz` + **Online ACI** | **`95.77%`** | `2.519` | `43.17%` | **`True`** |
| Valve Hot-Oil · `T2+T3 shape` + Static LAC | `74.59%` | `1.000` | `100.00%` | `False` |
| Valve Hot-Oil · `T2+T3 shape` + **Online ACI** | **`95.22%`** | `2.243` | `47.81%` | **`True`** |
| Valve Unstable · `T2+T3 shape` + Mondrian | `78.84%` | `1.313` | `69.18%` | `False` |
| Valve Unstable · `T2+T3 shape` + **Online ACI** | **`95.50%`** | `1.606` | `61.11%` | `False` |
| Accum Hot-Oil · `T2+T3 shape` + Static LAC | **`30.74%`** | `1.000` | `100.00%` | `False` |
| Accum Hot-Oil · `T2+T3 shape` + **Online ACI** | **`96.45%`** | `3.631` | `3.01%` | **`True`** |
| Pump Cold-Oil · `T1 1Hz` + **Online ACI** | **`96.49%`** | **`1.116`** | **`89.61%`** | `False` |
| Pump Cold-Oil · `ALL 100Hz` + Static LAC | `64.78%` | `1.000` | `100.00%` | `False` |

### 3. Illustrative ISO 17359 Maintenance Cost *(STRICTLY ILLUSTRATIVE)*
Assuming **`€1,800`** per wrong auto-accepted valve state and **`€140`** per HITL borescope/pressure-gauge inspection (`|C|>1`):
- **Valve Hot-Oil:** `€826,229.51` (`T1 1Hz` point) / `€644,262.30` (`ALL 100Hz` point) → **`€112,404.37/1k`** (`T2+T3 shape + Online ACI`, **`−82.55%`** vs `ALL 100Hz` point; illustrative only!).
- **Valve Unstable:** `€466,666.67` (`ALL 100Hz` point) → **`€128,253.97/1k`** (`T2+T3 shape + Online ACI`, **`−72.52%`** vs `ALL 100Hz` point; illustrative only!).

---

![17-sensor importance and real rescue cases](assets/hydraulic_sensors_and_cases.png)

### 4. Sensor Importance & 2 Real Rescue Case Studies
- **Top Valve Hot-Oil sensors (DC-stripped shape):** `PS2` (`−25.911 pp`), `FS1` (`−21.403 pp`), `PS1` (`−12.568 pp`).
- **Top Pump Cold-Oil sensors (raw):** `SE` (`−22.582 pp`), `FS1` (`−20.063 pp`), `PS3` (`−13.765 pp`); drifted sensors hurting generalization: `VS1` (`+1.305 pp`), `PS2` (`+0.540 pp`), `TS4` (`+0.315 pp`).
- **Real Hot-Oil Valve Rescue (`HYD-0397`, `C=3`, true `V=80%`):** `T1 1Hz` → `73`, `ALL 100Hz raw` → `73`, **`T2+T3 shape` → `80`**, ACI `[73, 80, 90]` (`covered=True`).
- **Real Cold-Oil Pump Trap (`HYD-1827`, `C=100`, true `Pump=2`):** `ALL 100Hz raw` → `1`, **`T1 1Hz raw` → `2`**, ACI `[2]` (`covered=True`).
- **Audit ledger:** `results/audit_ledger.sqlite` · **`64`** SHA-256 hash-chained rows · Head `5b71ceb0fa1a5b9ae6f6da56d02a47de8211653d9f4447c84d4dbb3d14be86ce`.

---

## Quickstart (Offline CI & Local API)
```bash
python -m pip install -e ".[dev]"
hydro-ops verify-saved
python -m pytest -v
hydro-ops score examples/sample_cycle.json
hydro-ops serve --host 127.0.0.1 --port 8000
```
- **Dataset DOI:** `10.24432/C5CW21` · **SHA-256:** `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2` · **Data License:** `CC BY 4.0`
- **Code License:** MIT © 2026 **Alejandro Montejo de Luna**
