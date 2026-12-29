# Guía Docente 16 h · Mantenimiento Predictivo Hidráulico Multivelocidad y Conformal Online (UCI #447)

**Autor:** Alejandro Montejo de Luna · **Nivel:** FP Superior en IA y Big Data (módulos 5071/5072/5074/5075), Ingeniería Industrial / Data Science y formación ejecutiva Industria 4.0.

> **Aviso de seguridad:** Benchmark estrictamente educativo e investigador sobre datos públicos ZeMA (`CC BY 4.0`). **NO certificado** para seguridad industrial, recipientes a presión ni cumplimiento ISO 17359 / ISO 13849.

## Objetivos de aprendizaje
1. Procesar series industriales multivelocidad reales (`96.314.400` muestras a `1/10/100 Hz`) y auditarlas con un warehouse Medallion SQLite (`8/8` aserciones SQL).
2. Detectar la **paradoja multivelocidad**: por qué los sensores baratos de `1 Hz` superan a los `17` sensores (`100 Hz`) en fuga de bomba bajo aceite frío (`Cooler=100`).
3. Diseñar rasgos **DC-stripped invariantes al offset térmico** (`T2+T3 shape`) para rescatar el diagnóstico de válvula proporcional en aceite caliente (`Cooler=3`) y régimen inestable (`stable_flag=1`).
4. Aplicar **Conformal 95 % (`LAC` / `Mondrian` / `Online ACI`)** con alertas `RECALIBRATION_ALERT` (`|C|>2.0`) y evaluar costes **estrictamente ilustrativos** ISO 17359 (`€1.800` / `€140`).

## Secuencia didáctica (4 bloques × 4 h = 16 h)
| Bloque | Horas | Contenidos prácticos | Entregable |
| :--- | :---: | :--- | :--- |
| **B1. Ingesta 96,3 M y SQLite** | 4 h | Verificación SHA-256 UCI #447, caché de rasgos, detección de los 3 bloques térmicos contiguos (`2` transiciones) y `8/8` aserciones SQL. | Warehouse verificado. |
| **B2. Paradoja multivelocidad** | 4 h | Ablación `T1 1Hz`, `T1+T2 10Hz`, `ALL 100Hz` y `T2+T3 shape` sobre válvula, bomba y acumulador bajo `Hot-Oil`, `Cold-Oil` e `Unstable`. | Tabla comparativa y análisis físico. |
| **B3. Conformal 95 % y ACI** | 4 h | Comparación `LAC fijo`, `Mondrian` y `Online ACI` causal 1-paso (`α=0.05`, `γ=0.02`, `W=150`); discusión de retrasos reales de inspección. | Gráfica de cobertura y tamaño `|C|`. |
| **B4. Coste HITL, API y defensa** | 4 h | Simulador ISO 17359 ilustrativo, FastAPI (`/predict/cycle`), ledger SHA-256 y defensa oral de los 2 casos reales (`Hot-Oil Valve` & `Cold-Oil Pump`). | Defensa oral de 8 min. |
