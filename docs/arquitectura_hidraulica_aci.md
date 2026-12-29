# Arquitectura Técnica · Hydraulic Multi-Rate PdM & Online Conformal Platform

**Autor:** Alejandro Montejo de Luna

```text
UCI #447 ZeMA (76,6 MB, SHA-256 verificado, 96.314.400 muestras, 0 sintéticas)
   │
   ├── 1 Hz  (8 sensores × 60 pts):   TS1..4, VS1, CE, CP, SE
   ├── 10 Hz (2 sensores × 600 pts):  FS1, FS2
   └── 100 Hz (7 sensores × 6.000):   PS1..6, EPS1
   │
   ▼
[Feature Extractor + Caché SHA-256]
   ├── 136 rasgos raw (mu, std, q10, q50, q90, slope, mid-early, d1)
   └── 136 rasgos DC-stripped shape (invariantes al offset térmico DC)
   │
   ▼
[Medallion SQLite: results/warehouse.sqlite]
   ├── bronze_cycles (2.205 ciclos + fault_count + row_hash)
   ├── silver_regime_audit (3 bloques térmicos contiguos, 2 transiciones)
   └── gold_pdm_features + 8 Aserciones SQL automáticas (PASS)
   │
   ▼
[Modelado NumPy puro + Conformal 95%]
   ├── SignedLogStandardScaler + MulticlassSoftmax (Nesterov L2) + OvRHistGBT
   ├── Regímenes: Random 80/20 | Hot-Oil (C=3) | Cold-Oil (C=100) | Unstable (flag=1)
   └── StaticConformalLAC | MondrianConformalLAC | OnlineACIConformal (α=0.05, γ=0.02, W=150)
   │
   ▼
[Gobernanza, API y Studio]
   ├── results/audit_ledger.sqlite (SHA-256 ≥50 filas)
   ├── assets/*.png (3 figuras × 4 paneles, 180 dpi)
   ├── docs/index.html (Studio interactivo offline 7 pestañas, sin CDN)
   └── FastAPI (15 endpoints incl. POST /predict/cycle) + CLI `hydro-ops`
```
