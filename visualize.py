"""
visualize.py — Groq Edition
============================
Generates a self-contained HTML dashboard from pipeline output.

Run after pipeline.py:
    python visualize.py

Output: visualizations/dashboard.html
"""

import json
from pathlib import Path

REPORT_FILE = Path("reports/summary_report.json")
COST_FILE   = Path("reports/cost_tracking.json")
CONTAM_FILE = Path("reports/contamination_flags.json")
OUTPUT_HTML = Path("visualizations/dashboard.html")

METRICS = ["accuracy", "relevance", "completeness", "conciseness", "actionability"]

def load_json(path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}

def avg(stats):
    vals = [v for v in stats.values() if v is not None]
    return round(sum(vals)/len(vals), 3) if vals else 0.0

def score_color(v):
    if v is None: return "#aaa"
    if v >= 4.5:  return "#2d6a4f"
    if v >= 3.5:  return "#74c69d"
    if v >= 2.5:  return "#d4a017"
    return "#e05252"

def score_cell(v):
    if v is None:
        return "<td style='text-align:center;color:#aaa'>—</td>"
    color = score_color(v)
    pct   = int(v / 5 * 100)
    return (
        f"<td style='text-align:center;position:relative;padding:7px 14px;'>"
        f"<div style='position:absolute;top:0;left:0;height:100%;width:{pct}%;"
        f"background:{color}22;border-radius:4px;'></div>"
        f"<span style='position:relative;font-weight:700;color:{color}'>{v:.2f}</span>"
        f"</td>"
    )

def winner_badge(a, b):
    if a is None or b is None: return "<td>—</td>"
    if b > a: return "<td><span class='badge badge-70b'>Llama 70b</span></td>"
    if a > b: return "<td><span class='badge badge-8b'>Llama 8b</span></td>"
    return "<td><span class='badge badge-tie'>Tie</span></td>"

def model_card(key, model_id, stats, overall_avg):
    color = "var(--c8b)" if key == "llama8b" else "var(--c70b)"
    bars  = ""
    for m in METRICS:
        v = stats.get(m) or 0
        bars += (
            f'<div class="bar-row">'
            f'<div class="bar-label"><span>{m.capitalize()}</span><span>{v:.2f}/5</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{v/5*100:.0f}%;background:{color}"></div></div>'
            f'</div>'
        )
    label = "Llama 3.1 8B" if key == "llama8b" else "Llama 3.3 70B"
    return (
        f'<div class="card {key}">'
        f'<div class="card-label">{label}</div>'
        f'<div class="card-score" style="color:{color}">{overall_avg:.2f}</div>'
        f'<div class="card-model">{model_id}</div>'
        f'<div class="metric-bars">{bars}</div>'
        f'</div>'
    )

def build(report, cost, contam_raw):
    overall  = report.get("overall", {})
    per_cat  = report.get("per_category", {})
    per_q    = report.get("per_question", {})
    cs       = report.get("contamination_summary", {})

    s8  = overall.get("llama8b",  {})
    s70 = overall.get("llama70b", {})
    avg8  = avg(s8)
    avg70 = avg(s70)

    data_8b  = [s8.get(m) or 0  for m in METRICS]
    data_70b = [s70.get(m) or 0 for m in METRICS]
    labels   = [m.capitalize()  for m in METRICS]

    cat_names  = list(per_cat.keys())
    cat_8b     = [avg(per_cat[c]["llama8b"])  for c in cat_names]
    cat_70b    = [avg(per_cat[c]["llama70b"]) for c in cat_names]
    cat_labels = [c.replace("_", " ")         for c in cat_names]

    breakdown  = cost.get("breakdown", {})
    total_tok  = sum(v.get("total_tokens", 0) for v in breakdown.values())

    # Metric table rows
    metric_rows = ""
    for m in METRICS:
        a = s8.get(m); b = s70.get(m)
        metric_rows += f"<tr><td><strong>{m.capitalize()}</strong></td>{score_cell(a)}{score_cell(b)}{winner_badge(a,b)}</tr>"

    # Category rows
    cat_rows = ""
    for cat in sorted(per_cat.keys()):
        d = per_cat[cat]
        a = avg(d["llama8b"]); b = avg(d["llama70b"]); n = d.get("n",0)
        cat_rows += (f"<tr><td>{cat.replace('_',' ')}<br><small style='color:#888'>n={n}</small></td>"
                     f"{score_cell(a)}{score_cell(b)}{winner_badge(a,b)}</tr>")

    # Per-question rows
    pq_rows = ""
    for qid, data in sorted(per_q.items()):
        cats    = ", ".join(c.replace("_"," ") for c in data.get("categories",[]))
        q_short = data["question"][:80] + ("…" if len(data["question"])>80 else "")
        risk    = data.get("contamination_risk","unknown")
        icon    = "🔴" if risk=="high" else "🟡" if risk=="medium" else "🟢"

        def row_avg(d):
            vals = [v.get("score") for v in d.values() if isinstance(v,dict) and v.get("score")]
            return round(sum(vals)/len(vals),2) if vals else None

        pq_rows += (f"<tr>"
                    f"<td style='font-size:0.78rem;color:#888'>{qid}</td>"
                    f"<td style='font-size:0.8rem'>{q_short}</td>"
                    f"<td style='font-size:0.75rem;color:#666'>{cats}</td>"
                    f"{score_cell(row_avg(data.get('llama8b',{})))}"
                    f"{score_cell(row_avg(data.get('llama70b',{})))}"
                    f"<td style='text-align:center'>{icon}</td></tr>")

    # Contamination rows
    contam_rows = ""
    for qid, data in sorted(contam_raw.items()):
        r   = data.get("result", {})
        risk = r.get("contamination_risk","?")
        icon = "🔴" if risk=="high" else "🟡" if risk=="medium" else "🟢"
        q_short = data.get("question","")[:70]+"…"
        contam_rows += (f"<tr>"
                        f"<td style='font-size:0.78rem;color:#888'>{qid}</td>"
                        f"<td style='font-size:0.8rem'>{q_short}</td>"
                        f"<td style='text-align:center'>{icon} {risk}</td>"
                        f"<td style='text-align:center'>{r.get('confidence',0):.2f}</td>"
                        f"<td style='font-size:0.78rem;color:#555'>{r.get('rationale','—')}</td></tr>")

    # Cost rows
    cost_rows = ""
    for k, v in breakdown.items():
        cost_rows += (f"<tr><td><code>{k}</code></td>"
                      f"<td style='text-align:right'>{v.get('input_tokens',0):,}</td>"
                      f"<td style='text-align:right'>{v.get('output_tokens',0):,}</td>"
                      f"<td style='text-align:right'>{v.get('total_tokens',0):,}</td>"
                      f"<td style='text-align:right'>$0.00 (free)</td></tr>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>AI-AgriBench Results — Groq Edition</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono&display=swap');
  :root {{
    --green:#2d6a4f; --lime:#74c69d; --gold:#d4a017;
    --c8b:#3a7bd5; --c70b:#e8773a;
    --bg:#f4f1ea; --surface:#fff; --text:#1a1a1a; --muted:#666; --border:#e0dcd2;
  }}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'IBM Plex Sans',sans-serif;background:var(--bg);color:var(--text)}}
  header{{background:var(--green);padding:2rem 3rem 1.5rem;color:white}}
  header h1{{font-family:'Playfair Display',serif;font-size:2rem;margin-bottom:.3rem}}
  header p{{opacity:.75;font-size:.88rem}}
  .legend{{display:flex;gap:2rem;margin-top:1rem;padding-top:1rem;border-top:1px solid rgba(255,255,255,.2)}}
  .legend-item{{display:flex;align-items:center;gap:.5rem;font-size:.85rem;color:white}}
  .swatch{{width:12px;height:12px;border-radius:3px}}
  main{{max-width:1240px;margin:2rem auto;padding:0 2rem 4rem}}
  section{{margin-bottom:3rem}}
  h2{{font-family:'Playfair Display',serif;font-size:1.35rem;color:var(--green);margin-bottom:1.25rem;padding-bottom:.4rem;border-bottom:2px solid var(--lime)}}
  .cards{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;margin-bottom:1.5rem}}
  .card{{background:var(--surface);border-radius:10px;padding:1.5rem;box-shadow:0 2px 8px rgba(0,0,0,.07);border-left:5px solid var(--green)}}
  .card.llama8b{{border-left-color:var(--c8b)}} .card.llama70b{{border-left-color:var(--c70b)}}
  .card-label{{font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:.5rem}}
  .card-score{{font-family:'Playfair Display',serif;font-size:3.2rem;line-height:1}}
  .card-model{{font-family:'IBM Plex Mono',monospace;font-size:.72rem;color:var(--muted);margin-top:.3rem}}
  .metric-bars{{margin-top:1.2rem}}
  .bar-row{{margin:.45rem 0}}
  .bar-label{{display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:3px}}
  .bar-track{{background:#eee;border-radius:20px;height:7px}}
  .bar-fill{{height:7px;border-radius:20px}}
  .charts-row{{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}}
  .chart-box{{background:var(--surface);border-radius:10px;padding:1.5rem;box-shadow:0 2px 8px rgba(0,0,0,.07)}}
  .chart-box h3{{font-size:.85rem;color:var(--muted);margin-bottom:1rem;text-transform:uppercase;letter-spacing:.06em}}
  table{{width:100%;border-collapse:collapse;background:var(--surface);border-radius:10px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.07);font-size:.85rem}}
  thead{{background:var(--green);color:white}}
  thead th{{padding:.7rem 1rem;text-align:left;font-weight:600;font-size:.82rem}}
  tbody tr:nth-child(even){{background:#faf8f4}} tbody tr:hover{{background:#eef7f2}}
  tbody td{{padding:.6rem 1rem;vertical-align:middle;border-bottom:1px solid var(--border)}}
  .badge{{display:inline-block;padding:2px 10px;border-radius:20px;font-weight:600;font-size:.75rem}}
  .badge-8b{{background:#dce9fb;color:var(--c8b)}}
  .badge-70b{{background:#fceade;color:var(--c70b)}}
  .badge-tie{{background:#e8e8e8;color:#555}}
  .pills{{display:flex;gap:1rem;flex-wrap:wrap;margin-bottom:1.5rem}}
  .pill{{background:var(--surface);border-radius:8px;padding:.75rem 1.25rem;box-shadow:0 2px 6px rgba(0,0,0,.07)}}
  .pill-val{{font-family:'Playfair Display',serif;font-size:1.6rem;color:var(--green)}}
  .pill-label{{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.07em}}
  footer{{text-align:center;color:var(--muted);font-size:.78rem;padding-top:2rem}}
</style>
</head>
<body>
<header>
  <h1>🌾 AI-AgriBench Results — Groq Edition</h1>
  <p>Generated: {report.get("generated_at","—")} &nbsp;·&nbsp; {report.get("num_questions",0)} questions &nbsp;·&nbsp; 2 models &nbsp;·&nbsp; 100% free via Groq</p>
  <div class="legend">
    <div class="legend-item"><div class="swatch" style="background:var(--c8b)"></div> Llama 3.1 8B Instant — fast</div>
    <div class="legend-item"><div class="swatch" style="background:var(--c70b)"></div> Llama 3.3 70B Versatile — stronger</div>
  </div>
</header>
<main>
<section style="margin-top:2rem">
  <div class="pills">
    <div class="pill"><div class="pill-val">{report.get("num_questions",0)}</div><div class="pill-label">Questions</div></div>
    <div class="pill"><div class="pill-val">{avg8:.2f}</div><div class="pill-label">8B Avg Score</div></div>
    <div class="pill"><div class="pill-val">{avg70:.2f}</div><div class="pill-label">70B Avg Score</div></div>
    <div class="pill"><div class="pill-val">{len(per_cat)}</div><div class="pill-label">Categories</div></div>
    <div class="pill"><div class="pill-val">{total_tok:,}</div><div class="pill-label">Total Tokens</div></div>
    <div class="pill"><div class="pill-val">$0.00</div><div class="pill-label">API Cost (free!)</div></div>
  </div>
</section>
<section>
  <h2>Overall Performance</h2>
  <div class="cards">
    {model_card("llama8b",  "llama-3.1-8b-instant",    s8,  avg8)}
    {model_card("llama70b", "llama-3.3-70b-versatile", s70, avg70)}
  </div>
</section>
<section>
  <h2>Visual Comparison</h2>
  <div class="charts-row">
    <div class="chart-box"><h3>Metric Radar</h3><canvas id="radar" style="max-height:300px"></canvas></div>
    <div class="chart-box"><h3>Per-Category Average</h3><canvas id="bar" style="max-height:300px"></canvas></div>
  </div>
</section>
<section>
  <h2>Metric Breakdown</h2>
  <table><thead><tr><th>Metric</th><th style="text-align:center">Llama 8B</th><th style="text-align:center">Llama 70B</th><th>Winner</th></tr></thead>
  <tbody>{metric_rows}</tbody></table>
</section>
<section>
  <h2>Per-Category Breakdown</h2>
  <table><thead><tr><th>Category</th><th style="text-align:center">8B Avg</th><th style="text-align:center">70B Avg</th><th>Winner</th></tr></thead>
  <tbody>{cat_rows}</tbody></table>
</section>
<section>
  <h2>Per-Question Scores</h2>
  <table><thead><tr><th>ID</th><th>Question</th><th>Categories</th><th style="text-align:center">8B</th><th style="text-align:center">70B</th><th style="text-align:center">Contam.</th></tr></thead>
  <tbody>{pq_rows}</tbody></table>
</section>
<section>
  <h2>Contamination Detection</h2>
  <p style="margin-bottom:1rem;font-size:.85rem;color:var(--muted)">🟢 low &nbsp; 🟡 medium &nbsp; 🔴 high</p>
  <table><thead><tr><th>ID</th><th>Question</th><th style="text-align:center">Risk</th><th style="text-align:center">Confidence</th><th>Rationale</th></tr></thead>
  <tbody>{contam_rows}</tbody></table>
</section>
<section>
  <h2>Token Usage</h2>
  <p style="margin-bottom:1rem;font-size:.85rem;color:var(--muted)">All calls made on Groq free tier — $0.00 actual cost.</p>
  <table><thead><tr><th>Stage</th><th style="text-align:right">Input Tokens</th><th style="text-align:right">Output Tokens</th><th style="text-align:right">Total Tokens</th><th style="text-align:right">Cost</th></tr></thead>
  <tbody>{cost_rows}
    <tr style="background:#eef7f2;font-weight:700"><td>TOTAL</td>
    <td style="text-align:right">{sum(v.get('input_tokens',0) for v in breakdown.values()):,}</td>
    <td style="text-align:right">{sum(v.get('output_tokens',0) for v in breakdown.values()):,}</td>
    <td style="text-align:right">{total_tok:,}</td>
    <td style="text-align:right">$0.00</td></tr>
  </tbody></table>
</section>
<footer>AI-AgriBench Evaluation Pipeline &mdash; Sahil Tushar Hate &mdash; April 2026</footer>
</main>
<script>
new Chart(document.getElementById('radar').getContext('2d'),{{
  type:'radar',
  data:{{
    labels:{json.dumps(labels)},
    datasets:[
      {{label:'Llama 8B', data:{json.dumps(data_8b)}, borderColor:'rgba(58,123,213,.9)', backgroundColor:'rgba(58,123,213,.12)', pointBackgroundColor:'rgba(58,123,213,1)', borderWidth:2}},
      {{label:'Llama 70B',data:{json.dumps(data_70b)},borderColor:'rgba(232,119,58,.9)', backgroundColor:'rgba(232,119,58,.12)',pointBackgroundColor:'rgba(232,119,58,1)', borderWidth:2}},
    ]
  }},
  options:{{scales:{{r:{{min:0,max:5,ticks:{{stepSize:1}}}}}},plugins:{{legend:{{position:'top'}}}}}}
}});
new Chart(document.getElementById('bar').getContext('2d'),{{
  type:'bar',
  data:{{
    labels:{json.dumps(cat_labels)},
    datasets:[
      {{label:'8B', data:{json.dumps(cat_8b)}, backgroundColor:'rgba(58,123,213,.7)'}},
      {{label:'70B',data:{json.dumps(cat_70b)},backgroundColor:'rgba(232,119,58,.7)'}},
    ]
  }},
  options:{{indexAxis:'y',scales:{{x:{{min:0,max:5}}}},plugins:{{legend:{{position:'top'}}}}}}
}});
</script>
</body></html>"""

def main():
    report     = load_json(REPORT_FILE)
    cost       = load_json(COST_FILE)
    contam_raw = load_json(CONTAM_FILE)
    if not report:
        raise SystemExit(f"No report found at {REPORT_FILE}. Run pipeline.py first.")
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_HTML, "w") as f:
        f.write(build(report, cost, contam_raw))
    print(f"✓ Dashboard saved → {OUTPUT_HTML}")

if __name__ == "__main__":
    main()
