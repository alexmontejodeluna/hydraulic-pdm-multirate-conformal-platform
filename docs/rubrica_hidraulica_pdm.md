# Rúbrica de Evaluación · PdM Hidráulico Multivelocidad y Online ACI

**Autor:** Alejandro Montejo de Luna · **Escala:** 0–10 puntos.

| Dimensión (peso) | Excelente (9–10) | Notable (7–8) | Insuficiente (<5) |
| :--- | :--- | :--- | :--- |
| **1. Ingeniería de datos multivelocidad y SQL (25 %)** | Verifica SHA-256, integra `1/10/100 Hz`, identifica las `2` transiciones de `Cooler` y el shift de prior en acumulador `130 bar`, pasando `8/8` aserciones. | Extrae rasgos de todos los sensores pero omite el análisis de prior shift o bloques contiguos. | Mezcla ciclos en un split aleatorio único sin auditar fuga temporal. |
| **2. Paradoja física y ablación (30 %)** | Explica por qué `T1 1Hz` vence a `ALL 100Hz` en bomba `Cold-Oil` y por qué `T2+T3 shape` rescata válvula `Hot-Oil/Unstable`. | Ejecuta ablación sin interpretar la influencia del offset térmico DC. | Asume que añadir más sensores a `100 Hz` siempre mejora el modelo. |
| **3. Inferencia Conformal / Online ACI (25 %)** | Contrasta `LAC`, `Mondrian` y `ACI` causal, alerta `RECALIBRATION_ALERT` (`|C|>2.0`) y señala la limitación de feedback retardado en planta. | Reporta cobertura global sin analizar tamaño de conjunto ni fallos compuestos. | Confunde confianza softmax con garantía conformal bajo shift. |
| **4. Ética, seguridad y trazabilidad (20 %)** | Declara explícitamente uso educativo (no ISO 13849) y tarifas ilustrativas; verifica ledger SHA-256 y los 2 casos reales. | Aviso genérico sin verificación de integridad criptográfica. | Presenta costes ilustrativos como ahorros contractuales garantizados. |
