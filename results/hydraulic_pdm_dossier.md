# Dossier Técnico y de Gobernanza · Hydraulic Multi-Rate PdM & Online Conformal Platform v1.0.0

> **AVISO / DISCLAIMER:** DISCLAIMER: Educational and research benchmark only. NOT certified for industrial safety, pressurized hydraulic vessels, or ISO 17359 / ISO 13849 compliance. All EUR maintenance cost figures are strictly illustrative scenarios.

## 1. Procedencia de datos reales (`0` filas sintéticas)
- **Dataset:** UCI ML Repository #447 — *Condition Monitoring of Hydraulic Systems* (ZeMA gGmbH)
- **Cita:** Helwig, N., Pignanelli, E., & Schütze, A. (2015). Condition monitoring of a complex hydraulic system using multivariate statistics. IEEE I2MTC, pp. 210-215. ZeMA gGmbH / UCI ML Repository #447.
- **DOI / Licencia:** `10.24432/C5CW21` · `CC BY 4.0`
- **SHA-256 zip:** `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2` (`76,601,704` bytes)
- **Volumen:** `2,205` ciclos de `60 s` × `17` sensores (`8×1Hz`, `2×10Hz`, `7×100Hz`) = **`96,314,400`** muestras reales · `0` NaN · `0` duplicados
- **Aserciones SQL Medallion:** `8/8` PASS

## 2. Paradoja multivelocidad bajo deriva térmica

### Valve (4 estados: `73 / 80 / 90 / 100`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
| T1 1 Hz raw (64) | `59.64%` | `53.42%` | `16.87%` | `13.36%` |
| T1+T2 10 Hz raw (80) | `66.89%` | `58.20%` | `16.33%` | `23.54%` |
| Todos 100 Hz raw (136) | `76.42%` | `63.11%` | `32.39%` | `71.83%` |
| T2+T3 raw sin Temp (72) | `86.85%` | `65.98%` | `19.16%` | `69.31%` |
| T2+T3 shape sin DC (72) | `88.89%` | `73.22%` | `38.73%` | `77.25%` |
| Todos shape sin DC (136) | `86.85%` | `72.95%` | `35.90%` | `67.99%` |
| T2_T3_shape_noDC (OvR HistGBT) | `98.41%` | `74.73%` | `100.00%` | `99.87%` |

### Pump Leak (3 estados: `0 / 1 / 2`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
| T1 1 Hz raw (64) | `98.86%` | `77.32%` | `93.25%` | `99.87%` |
| T1+T2 10 Hz raw (80) | `99.32%` | `77.73%` | `83.81%` | `99.87%` |
| Todos 100 Hz raw (136) | `99.55%` | `73.77%` | `58.84%` | `100.00%` |
| T2+T3 raw sin Temp (72) | `98.41%` | `73.50%` | `27.67%` | `100.00%` |
| T2+T3 shape sin DC (72) | `82.95%` | `59.29%` | `61.67%` | `96.69%` |
| Todos shape sin DC (136) | `86.82%` | `61.75%` | `29.42%` | `89.15%` |
| T1_1Hz_raw (OvR HistGBT) | `99.32%` | `83.20%` | `62.08%` | `99.34%` |

### Accumulator (4 presiones: `90 / 100 / 115 / 130 bar`)
| Conjunto / Modelo | Random 80/20 | Hot-Oil (`C=3`) | Cold-Oil (`C=100`) | Unstable (`flag=1`) |
| :--- | :---: | :---: | :---: | :---: |
| T1 1 Hz raw (64) | `64.03%` | `12.30%` | `29.96%` | `62.04%` |
| T1+T2 10 Hz raw (80) | `71.04%` | `16.26%` | `24.02%` | `69.71%` |
| Todos 100 Hz raw (136) | `74.66%` | `11.48%` | `42.11%` | `51.59%` |
| T2+T3 raw sin Temp (72) | `81.67%` | `45.77%` | `38.19%` | `58.47%` |
| T2+T3 shape sin DC (72) | `82.35%` | `32.38%` | `33.33%` | `72.22%` |
| Todos shape sin DC (136) | `85.75%` | `20.36%` | `44.67%` | `74.60%` |
| T2_T3_shape_noDC (OvR HistGBT) | `79.64%` | `44.54%` | `46.96%` | `84.52%` |

## 3. Inferencia Conformal 95 % (`Static LAC` / `Mondrian` / `Online ACI`)
> Online ACI updates alpha_t after observing y_t in strict causal order (1-step-ahead). In real hydraulic plants with delayed teardown inspections, transient coverage dips remain wider until labels arrive.

| Esquema | Cobertura | Tamaño medio | Singleton | `RECALIBRATION_ALERT` (`>2.0`) |
| :--- | :---: | :---: | :---: | :---: |
| Valve Hot-Oil · ALL 100Hz + LAC fijo | `64.21%` | `1.000` | `100.00%` | `False` |
| Valve Hot-Oil · ALL 100Hz + Online ACI | `95.77%` | `2.519` | `43.17%` | `True` |
| Valve Hot-Oil · T2+T3 shape + LAC fijo | `74.59%` | `1.000` | `100.00%` | `False` |
| Valve Hot-Oil · T2+T3 shape + Online ACI | `95.22%` | `2.243` | `47.81%` | `True` |
| Valve Unstable · T2+T3 shape + LAC fijo | `83.99%` | `1.171` | `82.94%` | `False` |
| Valve Unstable · T2+T3 shape + Mondrian | `78.84%` | `1.313` | `69.18%` | `False` |
| Valve Unstable · T2+T3 shape + Online ACI | `95.50%` | `1.606` | `61.11%` | `False` |
| Accum Hot-Oil · T2+T3 shape + LAC fijo | `30.74%` | `1.000` | `100.00%` | `False` |
| Accum Hot-Oil · T2+T3 shape + Online ACI | `96.45%` | `3.631` | `3.01%` | `True` |
| Pump Cold-Oil · T1 1Hz + LAC fijo | `93.25%` | `1.000` | `100.00%` | `False` |
| Pump Cold-Oil · T1 1Hz + Online ACI | `96.49%` | `1.116` | `89.61%` | `False` |
| Pump Cold-Oil · ALL 100Hz + LAC fijo | `64.78%` | `1.000` | `100.00%` | `False` |
| Pump Cold-Oil · ALL 100Hz + Online ACI | `94.87%` | `1.516` | `48.45%` | `False` |

## 4. Coste operativo ilustrativo ISO 17359 (ESTRICTAMENTE ILUSTRATIVO)
Tarifas ilustrativas: `€1,800` fallo/error autoaceptado · `€140` inspección boroscopio/manómetro HITL (`|C|>1`).

| Política | Auto-acepta | HITL | Error no cub. | Coste / 1.000 ciclos |
| :--- | :---: | :---: | :---: | :---: |
| Hot-Oil · T1 1Hz (punto) | `100.00%` | `0.00%` | `45.90%` | `€826,229.51` |
| Hot-Oil · ALL 100Hz (punto) | `100.00%` | `0.00%` | `35.79%` | `€644,262.30` |
| Hot-Oil · T2+T3 shape (punto) | `100.00%` | `0.00%` | `25.41%` | `€457,377.05` |
| Hot-Oil · ALL 100Hz + ACI | `43.17%` | `56.83%` | `4.23%` | `€126,284.15` |
| Hot-Oil · T2+T3 shape + LAC | `100.00%` | `0.00%` | `25.41%` | `€457,377.05` |
| Hot-Oil · T2+T3 shape + ACI | `47.81%` | `52.19%` | `4.78%` | `€112,404.37` |
| Unstable · ALL 100Hz (punto) | `100.00%` | `0.00%` | `25.93%` | `€466,666.67` |
| Unstable · T2+T3 shape (punto) | `100.00%` | `0.00%` | `22.22%` | `€400,000.00` |
| Unstable · T2+T3 shape + LAC | `82.94%` | `17.06%` | `16.01%` | `€304,841.27` |
| Unstable · T2+T3 shape + Mondrian | `69.18%` | `30.82%` | `21.16%` | `€393,148.15` |
| Unstable · T2+T3 shape + ACI | `61.11%` | `38.89%` | `4.50%` | `€128,253.97` |

## 5. Casos reales documentados y trazabilidad SHA-256
- **Rescate de válvula en aceite caliente (`Hot-Oil C=3`):** `HYD-0397` (estado real `80`) — `T1 1Hz`: `73`, `ALL 100Hz raw`: `73`, **`T2+T3 shape`: `80`**, ACI `[73, 80, 90]` (`covered=True`).
- **Trampa térmica en fuga de bomba (`Cold-Oil C=100`):** `HYD-1827` (fuga real `2`) — `ALL 100Hz raw`: `1`, **`T1 1Hz raw`: `2`**, ACI `[2]` (`covered=True`).
- **Audit ledger SQLite:** `audit_ledger.sqlite` · `64` filas · SHA-256 head `5b71ceb0fa1a5b9ae6f6da56d02a47de8211653d9f4447c84d4dbb3d14be86ce`.
- **Autor:** Alejandro Montejo de Luna · Licencia MIT.
