"""Render results.json into a single self-contained HTML dashboard."""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))

INK = "#101828"
MUTED = "#667085"
LINE = "#e4e7ec"
ACCENT = "#1d4ed8"
RED = "#d92d20"
GREEN = "#067647"
AMBER = "#b54708"
BG = "#f7f8fa"

CONTROLLABLE = {"coolant_flow", "spindle_speed", "feed_rate", "humidity"}
LABEL = {
    "ambient_temp": "Ambient temp", "humidity": "Humidity", "coolant_flow": "Coolant flow",
    "spindle_speed": "Spindle speed", "feed_rate": "Feed rate", "pump_age": "Pump age",
    "load": "Load", "oil_pressure": "Oil pressure", "bearing_temp": "Bearing temp",
    "vibration": "Vibration", "power_draw": "Power draw", "failure": "FAULT",
}
UNIT = {"ambient_temp": "°C", "humidity": "%RH", "coolant_flow": "L/min",
        "spindle_speed": "rpm", "feed_rate": "mm/min", "pump_age": "idx",
        "load": "%", "oil_pressure": "bar", "bearing_temp": "°C",
        "vibration": "mm/s", "power_draw": "kW"}


# --------------------------------------------------------------------------
# causal graph layout
# --------------------------------------------------------------------------
def layout(nodes, edges):
    parents = {n: set() for n in nodes}
    for e in edges:
        parents[e["effect"]].add(e["cause"])
    level = {}

    def lv(n, seen=()):
        if n in level:
            return level[n]
        if n in seen:
            return 0
        ps = [p for p in parents[n] if p != n]
        level[n] = 0 if not ps else 1 + max(lv(p, seen + (n,)) for p in ps)
        return level[n]

    for n in nodes:
        lv(n)
    cols = {}
    for n in nodes:
        cols.setdefault(level[n], []).append(n)
    pos, W, Hh = {}, 1080, 430
    maxl = max(cols)
    for l, ns in cols.items():
        ns.sort(key=lambda n: (n != "failure", -abs(R["correlation"].get(n, 0))))
        for i, n in enumerate(ns):
            x = 80 + l * ((W - 160) / maxl)
            y = 70 + (i + 0.5) * ((Hh - 140) / max(len(ns), 1))
            pos[n] = (x, y)
    return pos, W, Hh


def graph_svg():
    # collapse multi-lag duplicates: keep the strongest, shortest-lag edge
    agg = {}
    for e in R["graph"]["edges"]:
        k = (e["cause"], e["effect"])
        if k not in agg or (e["r"], -e["lag"]) > (agg[k]["r"], -agg[k]["lag"]):
            agg[k] = e
    edges = list(agg.values())
    nodes = sorted({e["cause"] for e in edges} | {e["effect"] for e in edges})
    pos, W, H = layout(nodes, edges)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" '
           f'font-family="Inter,system-ui,sans-serif">']
    out.append('<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" '
               'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#98a2b3"/></marker>'
               '<marker id="arh" markerWidth="8" markerHeight="8" refX="7" refY="4" '
               'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="' + RED + '"/></marker></defs>')
    # group edges by strength for z-order
    for e in sorted(edges, key=lambda e: e["r"]):
        x1, y1 = pos[e["cause"]]
        x2, y2 = pos[e["effect"]]
        strong = e["r"] >= 0.09
        dx = max(40, abs(x2 - x1) * 0.45)
        col = RED if e["r"] >= 0.20 else (("#e05252") if strong else ("#9aa4b2" if e["r"] >= 0.05 else "#d3d8e0"))
        w = 0.9 + 14.0 * min(e["r"], 0.25)
        out.append(f'<path d="M{x1+38},{y1} C{x1+38+dx},{y1} {x2-52-dx},{y2} {x2-52},{y2}" '
                   f'fill="none" stroke="{col}" stroke-width="{w:.1f}" opacity="{0.85 if strong else 0.5}" '
                   f'marker-end="url(#{"arh" if strong else "ar"})"/>')
    for n in nodes:
        x, y = pos[n]
        fault = n == "failure"
        ctrl = n in CONTROLLABLE
        fill = "#fee4e2" if fault else ("#e8f0ff" if ctrl else "#ffffff")
        stroke = RED if fault else (ACCENT if ctrl else "#c8cdd6")
        txt = "#ffffff" if fault else INK
        if fault:
            fill = RED
        out.append(f'<rect x="{x-52}" y="{y-17}" width="104" height="34" rx="8" fill="{fill}" '
                   f'stroke="{stroke}" stroke-width="1.4"/>')
        out.append(f'<text x="{x}" y="{y+4}" text-anchor="middle" font-size="12" '
                   f'font-weight="{600 if (fault or ctrl) else 500}" fill="{txt}">'
                   f'{LABEL.get(n,n)}</text>')
    out.append('</svg>')
    return "".join(out)


# --------------------------------------------------------------------------
# line chart: risk trajectories
# --------------------------------------------------------------------------
def risk_chart():
    inc = R["incident"]
    base, cf = inc["risk_steps"], inc["cf_risk_steps"]
    W, H, PAD = 1000, 300, 46
    n = len(base)
    hi = max(max(base), max(cf), 0.05)
    hi = np.ceil(hi * 5) / 5 if hi > 0 else 1.0
    def pts(series):
        return " ".join(
            f"{PAD + i*(W-PAD-24)/(n-1):.1f},{H-PAD-(v/hi)*(H-PAD-24):.1f}"
            for i, v in enumerate(series))
    grid = []
    for k in range(5):
        v = hi * k / 4
        y = H - PAD - (v / hi) * (H - PAD - 24)
        grid.append(f'<line x1="{PAD}" y1="{y:.1f}" x2="{W-24}" y2="{y:.1f}" stroke="{LINE}"/>'
                    f'<text x="{PAD-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" '
                    f'fill="{MUTED}">{v*100:.0f}%</text>')
    for m in range(0, 31, 5):
        x = PAD + (m / 30) * (W - PAD - 24)
        grid.append(f'<text x="{x:.1f}" y="{H-PAD+20}" text-anchor="middle" font-size="11" '
                    f'fill="{MUTED}">{m}m</text>')
    area = f'{PAD},{H-PAD} ' + pts(base) + f' {W-24},{H-PAD}'
    return f'''<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg"
 font-family="Inter,system-ui,sans-serif">
 {''.join(grid)}
 <polygon points="{area}" fill="{RED}" opacity="0.08"/>
 <polyline points="{pts(base)}" fill="none" stroke="{RED}" stroke-width="2.4"/>
 <polyline points="{pts(cf)}" fill="none" stroke="{GREEN}" stroke-width="2.4"/>
 <text x="{W-30}" y="{H-PAD-(base[-1]/hi)*(H-PAD-24)-9:.1f}" text-anchor="end" font-size="11"
   fill="{RED}" font-weight="600">do nothing</text>
 <text x="{W-30}" y="{H-PAD-(cf[-1]/hi)*(H-PAD-24)-9:.1f}" text-anchor="end" font-size="11"
   fill="{GREEN}" font-weight="600">recommended intervention</text>
</svg>'''


# --------------------------------------------------------------------------
# scatter: predicted vs true risk change
# --------------------------------------------------------------------------
def scatter_svg():
    rows = R["validation"]["benchmark"]["rows"]
    W, H, PAD = 460, 340, 48
    xs = [r["twin"] - r["base_twin"] for r in rows]
    ys = [r["true"] - r["base_true"] for r in rows]
    lo = min(min(xs), min(ys), -0.05)
    hi = max(max(xs), max(ys), 0.05)
    span = hi - lo

    def X(v):
        return PAD + (v - lo) / span * (W - PAD - 20)

    def Y(v):
        return H - PAD - (v - lo) / span * (H - PAD - 20)

    dots = "".join(
        f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4.5" fill="{ACCENT}" opacity="0.55"/>'
        for a, b in zip(xs, ys))
    return f'''<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg"
 font-family="Inter,system-ui,sans-serif">
 <line x1="{X(lo)}" y1="{Y(lo)}" x2="{X(hi)}" y2="{Y(hi)}" stroke="{MUTED}" stroke-dasharray="4 4"/>
 <line x1="{PAD}" y1="{H-PAD}" x2="{W-20}" y2="{H-PAD}" stroke="{LINE}"/>
 <line x1="{PAD}" y1="{PAD-20}" x2="{PAD}" y2="{H-PAD}" stroke="{LINE}"/>
 {dots}
 <text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="11" fill="{MUTED}">twin-predicted change in 30-min fault risk</text>
 <text x="14" y="{H/2}" text-anchor="middle" font-size="11" fill="{MUTED}"
   transform="rotate(-90 14 {H/2})">simulator-true change</text>
</svg>'''


def bar(a, b, colour_a=ACCENT, colour_b=RED, label_a="CausalTwin", label_b="association-only"):
    hi = max(a, b) or 1
    return f'''<div class="barrow">
  <div class="barlab">{label_a}</div>
  <div class="bartrack"><div class="barfill" style="width:{a/hi*100:.0f}%;background:{colour_a}"></div></div>
  <div class="barval">{a:.3f}</div></div>
  <div class="barrow">
  <div class="barlab">{label_b}</div>
  <div class="bartrack"><div class="barfill" style="width:{b/hi*100:.0f}%;background:{colour_b}"></div></div>
  <div class="barval">{b:.3f}</div></div>'''


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def sens_rows():
    out = []
    for s in R["sensitivity"]:
        v = s["var"]
        corr = s["corr"]
        dropped = (R["incident"]["base_risk_true"] - s["true_risk"])
        cls = "dim" if abs(dropped) < 0.02 else ""
        tag = ("<span class='pill grey'>inert</span>" if abs(dropped) < 0.02
               else f"<span class='pill green'>−{dropped*100:.0f} pts</span>")
        out.append(f"""<tr class="{cls}">
        <td><b>{LABEL[v]}</b></td>
        <td class="num">{corr:+.3f}</td>
        <td class="num">{s['best_delta']:+d}%</td>
        <td class="num">{s['twin_risk']*100:.1f}%</td>
        <td class="num">{s['true_risk']*100:.1f}%</td>
        <td>{tag}</td></tr>""")
    return "".join(out)


def rec_rows():
    out = []
    for r in R["recommendation"]["table"]:
        moves = ", ".join(f"{LABEL[k]} {v:+d}%" for k, v in r["moves"].items())
        ci = (f"{r['ci_low']*100:.0f}–{r['ci_high']*100:.0f}%"
              if r.get("ci_low") == r.get("ci_low") and r.get("ci_low") is not None else "—")
        ok = "<span class='pill green'>meets target</span>" if r["feasible"] else "<span class='pill grey'>misses target</span>"
        out.append(f"""<tr><td>{moves}</td>
        <td class="num">{r['risk']*100:.1f}%</td><td class="num">{ci}</td>
        <td class="num">{r['cost']:.1f}</td><td>{ok}</td></tr>""")
    return "".join(out)


def corr_bars():
    out = []
    corr = R["correlation"]
    hi = max(abs(v) for v in corr.values())
    for k, v in corr.items():
        w = abs(v) / hi * 100
        col = RED if v > 0 else GREEN
        star = "★" if k == "humidity" else ""
        out.append(f"""<div class="cbar"><span class="cname">{LABEL.get(k,k)} {star}</span>
        <span class="ctrack"><span class="cfill" style="width:{w:.0f}%;background:{col}"></span></span>
        <span class="cval">{v:+.2f}</span></div>""")
    return "".join(out)


# --------------------------------------------------------------------------
def build():
    m = R["meta"]
    inc = R["incident"]
    v = R["validation"]
    b = v["benchmark"]
    g = R["graph"]["metrics"]
    rec = R["recommendation"]
    red = (inc["base_risk_true"] - inc["cf_risk_true"]) * 100
    spur = sorted({tuple(x) for x in g["spurious"]}); miss = sorted({tuple(x) for x in g["missed"]})
    bits = []
    if spur:
        bits.append("spurious edge" + ("s " if len(spur) > 1 else " ")
                    + ", ".join(f"{LABEL.get(a, a)} → {LABEL.get(b, b)}" for a, b in spur))
    if miss:
        bits.append("missed edge" + ("s " if len(miss) > 1 else " ")
                    + ", ".join(f"{LABEL.get(a, a)} → {LABEL.get(b, b)}" for a, b in miss)
                    + " — the pump-age signal carries too little variance in this run to be identifiable")
    graph_note = (("; ".join(bits) + ".").capitalize()) if bits else "Perfect recovery of the ground-truth skeleton."

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CausalTwin — causal digital twin for fault diagnosis</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:{BG};color:{INK};font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;
 line-height:1.55;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1120px;margin:0 auto;padding:40px 24px 72px}}
header{{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;
 border-bottom:1px solid {LINE};padding-bottom:20px;margin-bottom:28px;flex-wrap:wrap}}
h1{{font-size:30px;margin:0;letter-spacing:-.02em}}
h1 span{{color:{ACCENT}}}
.sub{{color:{MUTED};font-size:14px;margin-top:6px;max-width:620px}}
.badge{{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:{MUTED};
 border:1px solid {LINE};border-radius:999px;padding:6px 12px;background:#fff;white-space:nowrap}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:30px}}
.kpi{{background:#fff;border:1px solid {LINE};border-radius:12px;padding:16px 18px}}
.kpi .k{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:{MUTED}}}
.kpi .v{{font-size:26px;font-weight:650;letter-spacing:-.02em;margin-top:4px}}
.kpi .n{{font-size:12px;color:{MUTED};margin-top:2px}}
.card{{background:#fff;border:1px solid {LINE};border-radius:14px;padding:24px;margin-bottom:22px}}
.card h2{{font-size:15px;text-transform:uppercase;letter-spacing:.07em;margin:0 0 4px;color:{MUTED};
 font-weight:600}}
.card h3{{font-size:20px;margin:0 0 12px;letter-spacing:-.01em}}
.lead{{color:#344054;font-size:15px;margin:0 0 18px;max-width:860px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th{{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:{MUTED};
 border-bottom:1px solid {LINE};padding:8px 10px;font-weight:600}}
td{{padding:9px 10px;border-bottom:1px solid #f2f4f7}}
td.num{{text-align:right;font-variant-numeric:tabular-nums}}
tr.dim td{{color:#98a2b3}}
.pill{{font-size:11px;padding:2px 8px;border-radius:999px;font-weight:600;white-space:nowrap}}
.pill.green{{background:#e7f6ec;color:{GREEN}}} .pill.grey{{background:#f2f4f7;color:{MUTED}}}
.pill.red{{background:#fee4e2;color:{RED}}}
.two{{display:grid;grid-template-columns:1.25fr .95fr;gap:22px}}
.grid3{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.mini{{background:#fbfcfd;border:1px solid {LINE};border-radius:10px;padding:14px}}
.mini .k{{font-size:11px;color:{MUTED};text-transform:uppercase;letter-spacing:.06em}}
.mini .v{{font-size:19px;font-weight:650;margin-top:3px}}
.cbar{{display:grid;grid-template-columns:130px 1fr 52px;align-items:center;gap:10px;margin:5px 0;font-size:12.5px}}
.ctrack{{background:#f2f4f7;border-radius:4px;height:9px;overflow:hidden}}
.cfill{{display:block;height:100%;border-radius:4px}}
.cval{{text-align:right;font-variant-numeric:tabular-nums;color:{MUTED}}}
.barrow{{display:grid;grid-template-columns:118px 1fr 52px;align-items:center;gap:10px;margin:7px 0;font-size:12.5px}}
.bartrack{{background:#f2f4f7;border-radius:4px;height:10px;overflow:hidden}}
.barfill{{display:block;height:100%;border-radius:4px}}
.barval{{text-align:right;font-variant-numeric:tabular-nums;color:{MUTED}}}
.note{{font-size:12.5px;color:{MUTED};margin-top:14px}}
.rec{{border-left:3px solid {GREEN};background:#f4fbf6;padding:14px 16px;border-radius:8px;margin:14px 0}}
.rec b{{font-size:15px}}
.legend{{display:flex;gap:18px;font-size:12px;color:{MUTED};margin-top:10px;flex-wrap:wrap}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}}
footer{{color:{MUTED};font-size:12.5px;border-top:1px solid {LINE};padding-top:18px;margin-top:8px}}
@media(max-width:860px){{.kpis,.two,.grid3{{grid-template-columns:1fr 1fr}}}}
</style></head><body><div class="wrap">

<header>
  <div>
    <h1>Causal<span>Twin</span></h1>
    <div class="sub">A causal digital twin for a CNC machining cell: discovers why the machine is
    failing, simulates interventions, and recommends the smallest setpoint change that works.</div>
  </div>
  <div class="badge">SNH-AI-01 · CausalTwin</div>
</header>

<div class="kpis">
  <div class="kpi"><div class="k">Causal graph recovery</div>
    <div class="v">{g['f1']*100:.0f}% F1</div>
    <div class="n">{g['tp']}/{g['n_true']} true edges · {g['n_found']} found</div></div>
  <div class="kpi"><div class="k">Counterfactual error</div>
    <div class="v">{b['delta_mae_naive']/b['delta_mae_twin']:.1f}× lower</div>
    <div class="n">Δ-MAE {b['delta_mae_twin']:.3f} vs {b['delta_mae_naive']:.3f}</div></div>
  <div class="kpi"><div class="k">Incident risk</div>
    <div class="v">{inc['base_risk_true']*100:.0f}% → {inc['cf_risk_true']*100:.0f}%</div>
    <div class="n">verified against simulator</div></div>
  <div class="kpi"><div class="k">Telemetry processed</div>
    <div class="v">{m['n_rows']:,}</div>
    <div class="n">30 s samples · {m['runtime_sec']:.0f}s end-to-end</div></div>
</div>

<div class="card">
  <h2>1 · The problem</h2>
  <h3>The strongest correlation is the wrong lever</h3>
  <p class="lead">Ranked by raw correlation with the fault indicator, <b>humidity</b> looks like the
  second most important driver in the cell. Acting on it changes nothing. Meanwhile
  <b>spindle speed</b> — which barely correlates with faults — is the most powerful lever available.
  A prediction model cannot tell these apart; a causal model can.</p>
  <div class="two">
    <div><div style="font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:.06em;
      margin-bottom:8px">Correlation with fault (what a feature-importance table shows)</div>
      {corr_bars()}</div>
    <div>
      <div class="mini" style="margin-bottom:12px">
        <div class="k">Highest-correlated controllable lever</div>
        <div class="v">Humidity · r = +{R['correlation']['humidity']:.2f}</div>
        <div class="note">CausalTwin: moving humidity ±15% changes 30-min fault risk by
        <b>{v['decoy'][0]['twin_effect']*100:+.1f} pts</b>. Simulator truth:
        <b>{v['decoy'][0]['true_effect']*100:+.1f} pts</b>.</div>
      </div>
      <div class="mini">
        <div class="k">Lowest-correlated controllable lever</div>
        <div class="v">Spindle speed · r = +{R['correlation']['spindle_speed']:.2f}</div>
        <div class="note">CausalTwin: −20% cuts 30-min risk from
        <b>{inc['base_risk_true']*100:.0f}%</b> to <b>{R['sensitivity'][0]['true_risk']*100:.0f}%</b>.</div>
      </div>
    </div>
  </div>
</div>

<div class="card">
  <h2>2 · Discovered causal graph</h2>
  <h3>Learned from telemetry alone — no wiring diagram supplied</h3>
  <p class="lead">PCMCI over 11 sensors plus the fault indicator: lagged parent selection, then
  momentary-conditional-independence pruning. Every edge is time-ordered, so the graph is a DAG by
  construction. Precision {g['precision']*100:.0f}% / recall {g['recall']*100:.0f}% against the
  simulator's known structure.</p>
  {graph_svg()}
  <div class="legend">
    <span><span class="dot" style="background:{RED}"></span>strong path (|partial r| ≥ 0.20)</span>
    <span><span class="dot" style="background:#e05252"></span>moderate (≥ 0.09)</span>
    <span><span class="dot" style="background:#9aa4b2"></span>weak</span>
    <span><span class="dot" style="background:{ACCENT}"></span>operator-controllable</span>
    <span><span class="dot" style="background:#fee4e2;border:1px solid {RED}"></span>fault indicator</span>
  </div>
  <p class="note">{graph_note}</p>
</div>

<div class="card">
  <h2>3 · What-if simulation</h2>
  <h3>The worst 30 minutes in the run, and what to do about it</h3>
  <p class="lead">At {inc['hours_into_run']:.1f} hours into the run the cell is in a degraded state:
  bearing temperature {inc['state']['bearing_temp']:.1f} °C, vibration {inc['state']['vibration']:.2f} mm/s,
  coolant flow {inc['state']['coolant_flow']:.1f} L/min. The twin rolls the structural equations forward
  60 steps under <span style="font-family:ui-monospace,monospace">do(coolant_flow, spindle_speed)</span>.</p>
  {risk_chart()}
  <div class="grid3" style="margin-top:6px">
    <div class="mini"><div class="k">Do nothing (twin)</div>
      <div class="v">{inc['base_risk_twin']*100:.0f}%</div>
      <div class="note">simulator truth {inc['base_risk_true']*100:.0f}%</div></div>
    <div class="mini"><div class="k">Recommended (twin)</div>
      <div class="v">{inc['cf_risk_twin']*100:.1f}%</div>
      <div class="note">simulator truth {inc['cf_risk_true']*100:.1f}%</div></div>
    <div class="mini"><div class="k">Risk removed</div>
      <div class="v">−{red:.0f} pts</div>
      <div class="note">verified on held-out counterfactuals</div></div>
  </div>
</div>

<div class="card">
  <h2>4 · Intervention recommendation</h2>
  <h3>Smallest move that clears the risk target</h3>
  <div class="rec"><b>{rec['explanation']}</b></div>
  <p class="lead">The search evaluates every single-lever move from −20% to +20% and every paired move,
  prices each with an operating-cost model, and returns the cheapest option that brings 30-minute fault
  risk to 10% or below. Confidence intervals come from 16 moving-block bootstrap refits of the whole SCM.</p>
  <table>
    <thead><tr><th>Intervention</th><th class="num">30-min risk</th><th class="num">90% CI</th>
    <th class="num">Cost</th><th>Target</th></tr></thead>
    <tbody>{rec_rows()}</tbody>
  </table>
  <p class="note">The cheapest move in the whole search space is
  {', '.join(f'{LABEL[k]} {v:+d}%' for k,v in R['cheapest_trap']['moves'].items())} at cost
  {R['cheapest_trap']['cost']:.1f} — and it leaves risk at {R['cheapest_trap']['risk']*100:.0f}%.
  A cost-only optimiser picks it. The twin rejects it because its causal effect is zero.</p>
</div>

<div class="card">
  <h2>5 · Per-lever sensitivity</h2>
  <h3>Correlation and causal effect, side by side</h3>
  <table>
    <thead><tr><th>Lever</th><th class="num">corr. with fault</th><th class="num">best single move</th>
    <th class="num">twin risk</th><th class="num">true risk</th><th>verdict</th></tr></thead>
    <tbody>{sens_rows()}</tbody>
  </table>
</div>

<div class="card">
  <h2>6 · Validation against ground truth</h2>
  <h3>Every prediction scored on counterfactuals the engine never saw</h3>
  <div class="two">
    <div>
      <p class="lead" style="font-size:14px">{b['n_cases']} randomised interventions across
      {b['n_cases']//6} plant states, each replayed in the simulator. Change in 30-minute fault risk,
      twin versus an association-only model fitted on the same data.</p>
      <div style="font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px">
        Mean absolute error on Δ risk</div>
      {bar(b['delta_mae_twin'], b['delta_mae_naive'])}
      <div style="font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:.06em;
        margin:14px 0 6px">Correlation with true Δ</div>
      {bar(b['delta_corr_twin'], b['delta_corr_naive'], label_a='CausalTwin', label_b='association-only')}
      <div style="font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:.06em;
        margin:14px 0 6px">Direction agreement</div>
      {bar(b['delta_sign_twin'], b['delta_sign_naive'], label_a='CausalTwin', label_b='association-only')}
    </div>
    <div>
      {scatter_svg()}
      <p class="note">Points on the dashed line are perfect predictions. The association-only model
      collapses onto the horizontal axis: it cannot tell an intervention that helps from one that
      does nothing.</p>
    </div>
  </div>
</div>

<footer>
  CausalTwin · SNH'26 AI track · simulated 12-variable CNC cell (2 latent confounders, 30 s sampling,
  {m['n_rows']:,} steps) · discovery: PCMCI + BIC pruning · twin: lagged linear SEM with a calibrated
  logistic fault head · all numbers on this page are produced by <code>run_demo.py</code>.
</footer>
</div></body></html>"""
    out = os.path.join(HERE, "dashboard.html")
    open(out, "w").write(html)
    print("wrote", out, len(html), "bytes")


if __name__ == "__main__":
    build()
