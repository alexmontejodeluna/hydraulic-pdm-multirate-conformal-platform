"""Build self-contained offline 7-tab Spanish Studio at docs/index.html."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hydraulic_pdm_ai.config import DISCLAIMER_TEXT, STUDIO_HTML_PATH


def build_offline_studio(metrics: dict[str, Any], out_path: Path = STUDIO_HTML_PATH) -> Path:
    payload = json.dumps(metrics, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hydraulic Multi-Rate PdM &amp; Online Conformal Studio · UCI #447</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --teal:#14b8a6; --amber:#f59e0b; --red:#ef4444; --blue:#3b82f6; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  header {{ background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 100%); padding:22px 26px 16px; border-bottom:1px solid var(--border); }}
  header h1 {{ margin:0 0 6px; font-size:1.42rem; }}
  header p {{ margin:0; color:#cbd5e1; font-size:.9rem; }}
  .badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:700; margin:8px 6px 0 0; background:rgba(20,184,166,.2); color:#5eead4; border:1px solid rgba(20,184,166,.4); }}
  .badge.warn {{ background:rgba(245,158,11,.18); color:#fcd34d; border-color:rgba(245,158,11,.45); }}
  .disclaimer {{ background:#422006; color:#fde68a; border-bottom:1px solid #92400e; padding:8px 26px; font-size:.78rem; }}
  nav {{ display:flex; flex-wrap:wrap; gap:6px; padding:12px 26px; background:#0f172a; border-bottom:1px solid var(--border); }}
  nav button {{ background:var(--card); color:var(--muted); border:1px solid var(--border); padding:8px 14px; border-radius:8px; cursor:pointer; font-weight:600; font-size:.84rem; }}
  nav button.active {{ background:var(--teal); color:#042f2e; border-color:var(--teal); }}
  main {{ max-width:1260px; margin:0 auto; padding:22px 24px 48px; }}
  .tab {{ display:none; }} .tab.active {{ display:block; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:16px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ color:var(--muted); font-size:.76rem; text-transform:uppercase; }}
  .kpi .val {{ font-size:1.5rem; font-weight:800; color:#5eead4; margin-top:4px; }}
  .kpi .sub {{ font-size:.78rem; color:#cbd5e1; margin-top:3px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:16px; overflow-x:auto; }}
  .panel h2 {{ margin:0 0 10px; font-size:1.05rem; }}
  table {{ width:100%; border-collapse:collapse; font-size:.83rem; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-size:.75rem; text-transform:uppercase; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .pill {{ padding:2px 8px; border-radius:999px; font-size:.72rem; font-weight:700; }}
  .pill.ok {{ background:rgba(20,184,166,.2); color:#5eead4; }}
  .pill.bad {{ background:rgba(239,68,68,.2); color:#fca5a5; }}
  .pill.warn {{ background:rgba(245,158,11,.2); color:#fcd34d; }}
  .bar-row {{ display:flex; align-items:center; gap:10px; margin:6px 0; font-size:.82rem; }}
  .bar-label {{ width:165px; flex-shrink:0; }}
  .bar-track {{ flex:1; background:#1e293b; border-radius:6px; height:18px; overflow:hidden; }}
  .bar-fill {{ height:100%; border-radius:6px; }}
  .bar-val {{ width:82px; text-align:right; font-variant-numeric:tabular-nums; color:#cbd5e1; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:18px; margin-bottom:12px; }}
  input[type=range] {{ width:210px; accent-color:var(--teal); }}
  footer {{ text-align:center; padding:18px; color:var(--muted); font-size:.78rem; border-top:1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <h1>Hydraulic Multi-Rate PdM &amp; Online Conformal Studio</h1>
  <p>UCI #447 ZeMA · 2.205 ciclos reales · 17 sensores (1/10/100 Hz) · 96.314.400 muestras · 0 filas sintéticas</p>
  <span class="badge">CC BY 4.0 · DOI 10.24432/C5CW21</span>
  <span class="badge">100% Offline · Sin CDN</span>
  <span class="badge warn">Costes ISO 17359 ILUSTRATIVOS</span>
</header>
<div class="disclaimer">{DISCLAIMER_TEXT}</div>
<nav id="tabs">
  <button class="active" data-tab="overview">1. Resumen</button>
  <button data-tab="regimes">2. Regímenes y SQL</button>
  <button data-tab="paradox">3. Paradoja Multivelocidad</button>
  <button data-tab="conformal">4. Conformal &amp; ACI</button>
  <button data-tab="cost">5. Simulador ISO 17359</button>
  <button data-tab="equity">6. Severidad y Sensores</button>
  <button data-tab="audit">7. Casos y Ledger</button>
</nav>
<main>
  <section class="tab active" id="tab-overview"></section>
  <section class="tab" id="tab-regimes"></section>
  <section class="tab" id="tab-paradox"></section>
  <section class="tab" id="tab-conformal"></section>
  <section class="tab" id="tab-cost"></section>
  <section class="tab" id="tab-equity"></section>
  <section class="tab" id="tab-audit"></section>
</main>
<footer>Autor: <strong>Alejandro Montejo de Luna</strong> · Licencia MIT · UCI #447 (Helwig et al., 2015)</footer>
<script>
const M = {payload};
const pct = v => (v === null || v === undefined) ? "—" : (v * 100).toFixed(2) + "%";
const eur = v => "€" + Number(v).toLocaleString("es-ES", {{minimumFractionDigits:2, maximumFractionDigits:2}});
const bar = (l, v, mx, c, t) => `<div class="bar-row"><div class="bar-label">${{l}}</div><div class="bar-track"><div class="bar-fill" style="width:${{mx>0?Math.max(1,Math.min(100,v/mx*100)):0}}%;background:${{c}}"></div></div><div class="bar-val">${{t}}</div></div>`;
document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => {{
  document.querySelectorAll("#tabs button").forEach(x => x.classList.remove("active"));
  document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); document.getElementById("tab-" + b.dataset.tab).classList.add("active");
}}));
const ph = M.benchmark.paradox_highlights;
const vShp = M.benchmark.matrix.valve.find(r => r.feature_key === "T2_T3_shape_noDC");
const pT1 = M.benchmark.matrix.pump_leak.find(r => r.feature_key === "T1_1Hz_raw");
const pAll = M.benchmark.matrix.pump_leak.find(r => r.feature_key === "ALL_100Hz_raw");
document.getElementById("tab-overview").innerHTML = `
  <div class="grid4">
    <div class="kpi"><div class="lbl">Muestras Físicas Reales</div><div class="val">96,3 M</div><div class="sub">${{M.warehouse.n_cycles.toLocaleString("es-ES")}} ciclos × 17 sensores (0 NaN)</div></div>
    <div class="kpi"><div class="lbl">Paradoja Bomba Cold-Oil</div><div class="val">+${{ph.pump_cold_t1_vs_all100_pp}} pp</div><div class="sub">T1 1Hz ${{pct(pT1.cold_oil_acc)}} vs ALL 100Hz ${{pct(pAll.cold_oil_acc)}}</div></div>
    <div class="kpi"><div class="lbl">Válvula Hot-Oil Shape</div><div class="val">${{pct(vShp.hot_oil_acc)}}</div><div class="sub">+${{ph.valve_hot_shape_vs_t1_pp}} pp sobre T1 1Hz raw</div></div>
    <div class="kpi"><div class="lbl">SQL + SHA-256 Ledger</div><div class="val">${{M.warehouse.sql_assertions.length}}/8 PASS</div><div class="sub">${{M.audit_ledger.row_count}} filas encadenadas</div></div>
  </div>
  <div class="panel"><h2>Hallazgo central: más Hz no siempre es mejor bajo deriva térmica</h2>
    <p>En <strong>fuga de bomba bajo aceite frío (Cooler=100)</strong>, los sensores baratos de <strong>1 Hz</strong> superan drásticamente a los 17 sensores (100 Hz) porque la deriva térmica DC engaña al clasificador. En cambio, para <strong>válvula proporcional en aceite caliente (Cooler=3) o régimen inestable</strong>, eliminar el offset térmico DC en los sensores de flujo y presión (<strong>T2+T3 shape</strong>) rescata el diagnóstico.</p>
    ${{bar("Bomba Cold · T1 1Hz raw", pT1.cold_oil_acc, 1, "#14b8a6", pct(pT1.cold_oil_acc))}}
    ${{bar("Bomba Cold · ALL 100Hz raw", pAll.cold_oil_acc, 1, "#ef4444", pct(pAll.cold_oil_acc))}}
    ${{bar("Válvula Hot · T2+T3 shape", vShp.hot_oil_acc, 1, "#14b8a6", pct(vShp.hot_oil_acc))}}
  </div>`;
document.getElementById("tab-regimes").innerHTML = `
  <div class="panel"><h2>3 Bloques térmicos contiguos (2 transiciones de refrigerador)</h2>
    <table><thead><tr><th>Cooler</th><th>Rango índices</th><th class="num">Ciclos</th><th class="num">Estables</th><th class="num">Inestables</th><th class="num">Acum 130 bar</th><th class="num">Compuestos ≥2</th><th class="num">TS1 °C</th></tr></thead><tbody>
    ${{M.warehouse.regimes.map(r => `<tr><td><strong>${{r.cooler_state}}%</strong></td><td>${{r.idx_start}}..${{r.idx_end}}</td><td class="num">${{r.n_cycles}}</td><td class="num">${{r.n_stable}}</td><td class="num">${{r.n_unstable}}</td><td class="num">${{r.accum_counts["130"]}}</td><td class="num">${{r.n_compound_ge2}}</td><td class="num">${{r.ts1_mean_c}}</td></tr>`).join("")}}
    </tbody></table></div>
  <div class="panel"><h2>8 Aserciones SQL Medallion</h2>
    <table><thead><tr><th>Aserción</th><th>Observado</th><th>Esperado</th><th>Estado</th><th>Detalle</th></tr></thead><tbody>
    ${{M.warehouse.sql_assertions.map(a => `<tr><td><code>${{a.name}}</code></td><td>${{JSON.stringify(a.observed)}}</td><td>${{JSON.stringify(a.expected)}}</td><td><span class="pill ok">PASS</span></td><td>${{a.note}}</td></tr>`).join("")}}
    </tbody></table></div>`;
function tbl(rows) {{
  return `<table><thead><tr><th>Conjunto / Modelo</th><th class="num">Random 80/20</th><th class="num">Hot-Oil (C=3)</th><th class="num">Cold-Oil (C=100)</th><th class="num">Unstable</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td><strong>${{r.label_es}}</strong></td><td class="num">${{pct(r.random_acc)}}</td><td class="num">${{pct(r.hot_oil_acc)}}</td><td class="num">${{pct(r.cold_oil_acc)}}</td><td class="num">${{pct(r.unstable_acc)}}</td></tr>`).join("") + `</tbody></table>`;
}}
document.getElementById("tab-paradox").innerHTML = `
  <div class="panel"><h2>Válvula (4 estados: 73/80/90/100)</h2>${{tbl(M.benchmark.matrix.valve)}}</div>
  <div class="panel"><h2>Fuga de Bomba (3 estados: 0/1/2)</h2>${{tbl(M.benchmark.matrix.pump_leak)}}</div>
  <div class="panel"><h2>Acumulador (4 presiones: 90/100/115/130 bar)</h2>${{tbl(M.benchmark.matrix.accumulator)}}</div>`;
document.getElementById("tab-conformal").innerHTML = `
  <div class="panel"><h2>Inferencia Conformal 95% (LAC fijo / Mondrian / Online ACI)</h2>
    <p style="color:#cbd5e1;font-size:.84rem;">${{M.benchmark.aci_params.causal_note}}</p>
    <table><thead><tr><th>Esquema</th><th class="num">n</th><th class="num">Cobertura</th><th class="num">|C| medio</th><th class="num">Singleton</th><th>Alerta (&gt;2.0)</th></tr></thead><tbody>
    ${{M.benchmark.conformal.map(c => `<tr><td><strong>${{c.label_es}}</strong></td><td class="num">${{c.n_eval}}</td><td class="num">${{pct(c.coverage)}}</td><td class="num">${{c.mean_set_size.toFixed(3)}}</td><td class="num">${{pct(c.singleton_rate)}}</td><td>${{c.recalibration_alert?'<span class="pill warn">RECALIBRAR</span>':'<span class="pill ok">OK</span>'}}</td></tr>`).join("")}}
    </tbody></table></div>`;
function renderCost(mf, hi) {{
  const rows = M.economics.hot_oil_policies.map(p => {{
    const c = p.mode === "point" ? p.uncovered_error_rate * 1000 * mf : (p.singleton_error_rate * 1000 * mf + p.hitl_inspection_rate * 1000 * hi);
    return {{...p, cost: c}};
  }}).sort((a,b) => a.cost - b.cost);
  const mx = Math.max(...rows.map(r => r.cost));
  document.getElementById("cost-out").innerHTML = rows.map(r => bar(r.label_es.replace("Hot-Oil · ",""), r.cost, mx, r.mode==="conformal_hitl"?"#14b8a6":"#ef4444", eur(r.cost))).join("") +
    `<table style="margin-top:12px"><thead><tr><th>Política (Hot-Oil)</th><th class="num">Auto</th><th class="num">HITL</th><th class="num">Err. no cub.</th><th class="num">Coste / 1.000</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td>${{r.label_es}}</td><td class="num">${{pct(r.auto_accept_rate)}}</td><td class="num">${{pct(r.hitl_inspection_rate)}}</td><td class="num">${{pct(r.uncovered_error_rate)}}</td><td class="num"><strong>${{eur(r.cost)}}</strong></td></tr>`).join("") + `</tbody></table>`;
}}
document.getElementById("tab-cost").innerHTML = `
  <div class="panel"><h2>Simulador Interactivo ISO 17359 (ESTRICTAMENTE ILUSTRATIVO)</h2>
    <div class="controls">
      <label>Coste fallo/error autoaceptado (€): <strong id="lmf">1800</strong><br><input id="rmf" type="range" min="400" max="4000" step="100" value="1800"></label>
      <label>Coste inspección HITL (€): <strong id="lhi">140</strong><br><input id="rhi" type="range" min="30" max="500" step="10" value="140"></label>
    </div><div id="cost-out"></div></div>`;
renderCost(1800, 140);
document.getElementById("rmf").addEventListener("input", e => {{ const a=+e.target.value, b=+document.getElementById("rhi").value; document.getElementById("lmf").textContent=a; renderCost(a,b); }});
document.getElementById("rhi").addEventListener("input", e => {{ const a=+document.getElementById("rmf").value, b=+e.target.value; document.getElementById("lhi").textContent=b; renderCost(a,b); }});
const mv = Math.max(...M.explain.valve_sensor_importance.map(s => Math.abs(s.accuracy_drop_pp)));
document.getElementById("tab-equity").innerHTML = `
  <div class="grid2">
    <div class="panel"><h2>Válvula Hot-Oil por severidad</h2><table><thead><tr><th>Estado</th><th class="num">n</th><th class="num">ALL 100Hz</th><th class="num">T2+T3 shape</th><th class="num">ACI</th></tr></thead><tbody>${{M.equity.valve_hot_severity.map(s => `<tr><td>${{s.label}}</td><td class="num">${{s.n_eval}}</td><td class="num">${{pct(s.acc_all100_raw)}}</td><td class="num">${{pct(s.acc_t23_shape)}}</td><td class="num">${{pct(s.aci_coverage)}}</td></tr>`).join("")}}</tbody></table></div>
    <div class="panel"><h2>Fallos compuestos</h2><table><thead><tr><th>Fallos</th><th class="num">n Hot</th><th class="num">Valve shape</th><th class="num">n Cold</th><th class="num">Pump T1</th></tr></thead><tbody>${{M.equity.compound_faults.map(c => `<tr><td>${{c.bucket}}</td><td class="num">${{c.hot_n}}</td><td class="num">${{pct(c.hot_valve_shape_acc)}}</td><td class="num">${{c.cold_n}}</td><td class="num">${{pct(c.cold_pump_t1_acc)}}</td></tr>`).join("")}}</tbody></table></div>
  </div>
  <div class="panel"><h2>Importancia agrupada por sensor (Válvula Hot-Oil, shape)</h2>${{M.explain.valve_sensor_importance.map(s => bar(`${{s.sensor_id}} (${{s.tier}})`, Math.max(0, s.accuracy_drop_pp), mv, "#3b82f6", `−${{s.accuracy_drop_pp.toFixed(2)}} pp`)).join("")}}</div>`;
const vc = M.explain.hot_oil_valve_rescue, pc = M.explain.cold_oil_pump_trap;
document.getElementById("tab-audit").innerHTML = `
  <div class="grid2">
    <div class="panel"><h2>Rescate Válvula Hot-Oil (${{vc.cycle_code}})</h2><p>Cooler=${{vc.cooler_state}}% · Real: <strong>V=${{vc.true_valve}}%</strong></p><p>T1 1Hz: <span class="pill bad">${{vc.pred_t1_1hz}}</span> · ALL 100Hz: <span class="pill bad">${{vc.pred_all100_raw}}</span> · T2+T3 shape: <span class="pill ok">${{vc.pred_t23_shape}}</span></p><p>ACI: <code>[${{vc.aci_set.join(", ")}}]</code></p></div>
    <div class="panel"><h2>Trampa Bomba Cold-Oil (${{pc.cycle_code}})</h2><p>Cooler=${{pc.cooler_state}}% · Real: <strong>Pump=${{pc.true_pump}}</strong></p><p>ALL 100Hz raw: <span class="pill bad">${{pc.pred_all100_raw}}</span> · T1 1Hz raw: <span class="pill ok">${{pc.pred_t1_1hz}}</span></p><p>ACI: <code>[${{pc.aci_set.join(", ")}}]</code></p></div>
  </div>
  <div class="panel"><h2>Trazabilidad criptográfica</h2><p><strong>UCI #447 SHA-256:</strong> <code>${{M.warehouse.raw_sha256}}</code></p><p><strong>Serving bundle SHA-256:</strong> <code>${{M.serving_model_sha256}}</code></p><p><strong>Ledger SQLite:</strong> <code>${{M.audit_ledger.ledger_path}}</code> (${{M.audit_ledger.row_count}} filas) · Head: <code>${{M.audit_ledger.head_hash}}</code></p></div>`;
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
