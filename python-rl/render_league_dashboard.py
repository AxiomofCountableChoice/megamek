#!/usr/bin/env python3
"""
Auto-generated Interactive Proof-of-Work Dashboard Renderer for the 3-Role Nash Self-Play League.

Reads `league_state.json` and `league_history.jsonl` (plus an optional held-out live MegaMek
gauntlet / A/B benchmark JSON) and emits a single self-contained, theme-aware HTML dashboard
featuring:
  1. Anchored Deterministic Bradley–Terry Elo with Shaded 95% Fisher-Information CI Bands
     overlaid against Discounted Online Elo.
  2. EWMA Half-Life Bias–Variance Diagnostics (`pfsp_lag_mae` bias vs. `pfsp_weight_tv` variance)
     + Exploiter Graduation Timeline & Post-Graduation `Main` Recovery.
  3. Dual PayoffMatrix Heatmap Toggle (Stationary Deterministic Tournament vs. Discounted Online)
     + Regret Matching+ Empirical Nash Support & `NashExploitability`.
  4. Zero-Overhead Tactical Behavior Telemetry (`cover_rate`, `woods_rate`, `focus_fire_rate`,
     `mean_tmm`, `hold_fire_rate`, `wpn_per_fire`).
  5. Optional Live MegaMek Princess Gauntlet & Controlled A/B Head-to-Head Summary Tab.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_league_artifacts(
    league_dir: Path,
    gauntlet_json: Optional[Path] = None,
) -> Dict[str, Any]:
    state_path = league_dir / "league_state.json"
    hist_path = league_dir / "league_history.jsonl"

    state: Dict[str, Any] = {}
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    eval_events: List[Dict[str, Any]] = []
    grad_events: List[Dict[str, Any]] = []
    exp_events: List[Dict[str, Any]] = []
    if hist_path.is_file():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("event")
            if kind == "eval_checkpoint":
                # If a standalone tournament refines the same main_update, supersede the partial chunk row.
                if eval_events and eval_events[-1].get("main_update") == ev.get("main_update"):
                    eval_events[-1] = ev
                else:
                    eval_events.append(ev)
            elif kind == "exploiter_graduation":
                grad_events.append(ev)
                exp_events.append(ev)
            elif kind == "exploiter_rejected":
                exp_events.append(ev)

    gauntlet: Optional[Dict[str, Any]] = None
    if gauntlet_json is not None and gauntlet_json.is_file():
        gauntlet = json.loads(gauntlet_json.read_text(encoding="utf-8"))

    return {
        "state": state,
        "eval_events": eval_events,
        "grad_events": grad_events,
        "exp_events": exp_events,
        "gauntlet": gauntlet,
    }


def build_dashboard_html(
    payload: Dict[str, Any],
    title: str = "BattleTech Classic RL — 3-Role Nash Self-Play League Dashboard",
) -> str:
    safe_title = html.escape(title)
    # Escape `</` inside embedded JSON so script tag can never prematurely terminate.
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .tab-btn[aria-selected="true"] {{
      background: var(--primary);
      color: var(--primary-foreground);
      border-color: var(--primary);
    }}
    .tab-btn[aria-selected="false"] {{
      background: var(--card);
      color: var(--muted-foreground);
      border-color: var(--border);
    }}
    .pill-toggle[aria-pressed="true"] {{
      background: var(--primary);
      color: var(--primary-foreground);
      border-color: var(--primary);
    }}
    .pill-toggle[aria-pressed="false"] {{
      background: var(--secondary);
      color: var(--secondary-foreground);
      border-color: var(--border);
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-4 sm:p-6">
  <div class="max-w-7xl mx-auto space-y-5">
    <!-- Header -->
    <header class="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-4 border-b border-[var(--border)]">
      <div class="space-y-1 min-w-0">
        <div class="text-xs font-mono uppercase tracking-wider text-[var(--muted-foreground)]">
          Pure 1-Pass Macro-IMPALA &middot; Prefix Radon&ndash;Nikodym Entropy &middot; Anchored Bradley&ndash;Terry GLM
        </div>
        <h1 class="text-xl sm:text-2xl font-semibold tracking-tight text-[var(--foreground)]">{safe_title}</h1>
        <p id="subtitle" class="text-xs text-[var(--muted-foreground)]"></p>
      </div>
      <nav id="tabs" class="flex items-center gap-2 overflow-x-auto whitespace-nowrap pb-1">
        <button class="tab-btn px-3 py-1.5 rounded-md border text-xs font-medium transition" data-tab="elo" aria-selected="true">1. Bradley&ndash;Terry Elo &amp; Exploitability</button>
        <button class="tab-btn px-3 py-1.5 rounded-md border text-xs font-medium transition" data-tab="tactics" aria-selected="false">2. Tactical Telemetry &amp; &lambda; Diagnostics</button>
        <button class="tab-btn px-3 py-1.5 rounded-md border text-xs font-medium transition" data-tab="payoff" aria-selected="false">3. Dual PayoffMatrix &amp; Nash Support</button>
        <button id="tab-gauntlet-btn" class="tab-btn px-3 py-1.5 rounded-md border text-xs font-medium transition hidden" data-tab="gauntlet" aria-selected="false">4. Live MegaMek &amp; A/B Proof</button>
      </nav>
    </header>

    <!-- KPI Strip -->
    <section id="kpi-strip" class="grid grid-cols-2 lg:grid-cols-5 gap-3"></section>

    <!-- Panel 1: Bradley-Terry Elo & Exploitability -->
    <section id="panel-elo" class="space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="text-sm font-semibold text-[var(--foreground)]">Anchored Bradley&ndash;Terry Elo (Shaded 95% Fisher CI)</h2>
              <p class="text-xs text-[var(--muted-foreground)]">Full mirrored CRN tournaments only (temp = 0.0), anchored at primary Rust Princess = 1200 (SE = 0)</p>
            </div>
            <div class="flex items-center gap-2 text-xs">
              <button id="toggle-online-elo" class="pill-toggle px-2.5 py-1 rounded border text-xs" aria-pressed="false">Show Online Rollout Elo (temp=1.0)</button>
            </div>
          </div>
          <div id="chart-elo" class="w-full overflow-x-auto"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Deterministic Exploitability &amp; Graduations</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Worst-case deficit max<sub>j</sub>(0.5 &minus; P<sub>main,j</sub>) &le; 0 means &ge;50% vs. every opponent</p>
          </div>
          <div id="chart-expl" class="w-full overflow-x-auto"></div>
          <div id="grad-list" class="space-y-1.5 pt-2 border-t border-[var(--border)] text-xs"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Held-Out Rust Bot Win Rates Over Training</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Deterministic (temp = 0.0) eval vs. PrincessVaried, 4v4 DEFAULT, and 5v5 HARD_TACTICAL</p>
          </div>
        </div>
        <div id="chart-wr" class="w-full overflow-x-auto"></div>
      </div>

      <div id="meta-risk-card" class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0 hidden">
        <div>
          <h2 class="text-sm font-semibold text-[var(--foreground)]">Outer-Loop 1D CARA Risk Meta-Trajectory (Exploiter-Only)</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Non-stationary 1D RBF GP-UCB adapting draw contempt &eta; &in; [&minus;1.0, +3.5] (breach threshold p* = &sigma;(&minus;&eta;)) strictly on pure zero-sum Gamescape fitness</p>
        </div>
        <div id="meta-risk-table" class="w-full overflow-x-auto"></div>
      </div>
    </section>

    <!-- Panel 2: Tactical Telemetry & EWMA Bias-Variance -->
    <section id="panel-tactics" class="space-y-4 hidden">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Emergent Tactical Behavior (Cover &amp; Focus Fire)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Conditioned on reachable cover hexes and &ge;2 legal primary targets (zero extra forward passes)</p>
          </div>
          <div id="chart-tactics" class="w-full overflow-x-auto"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">EWMA Discount (&lambda;) Bias&ndash;Variance Compass</h2>
            <p class="text-xs text-[var(--muted-foreground)]"><code>pfsp_lag_mae</code> measures stale bias vs. deterministic truth; <code>pfsp_weight_tv</code> measures sampling churn</p>
          </div>
          <div id="chart-lambda" class="w-full overflow-x-auto"></div>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Evasion (Mean TMM) &amp; Firepower Discipline</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Mean Target Movement Modifier, weapons/firing turn, and voluntary hold-fire rate</p>
          </div>
          <div id="chart-fire" class="w-full overflow-x-auto"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Off-Policy V-Trace Health (p10(&rho;)) &amp; Fisher SE Shrinkage</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Verifying tight 1-step async lag (&tau;&le;1) and Bradley&ndash;Terry SE stability</p>
          </div>
          <div id="chart-vtrace" class="w-full overflow-x-auto"></div>
        </div>
      </div>
    </section>

    <!-- Panel 3: Dual PayoffMatrix & Nash Support -->
    <section id="panel-payoff" class="space-y-4 hidden">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-4 min-w-0">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Pairwise Win-Probability Matrix P(row beats col)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Toggle between stationary deterministic tournament counts (<code>eval_payoff</code>) and online EWMA PFSP counts (<code>payoff</code>)</p>
          </div>
          <div class="flex items-center gap-2 text-xs">
            <button id="btn-mat-det" class="pill-toggle px-3 py-1 rounded border text-xs" aria-pressed="true">Deterministic Tournament</button>
            <button id="btn-mat-onl" class="pill-toggle px-3 py-1 rounded border text-xs" aria-pressed="false">Online Discounted (&lambda;)</button>
          </div>
        </div>
        <div id="heatmap-wrap" class="w-full overflow-x-auto"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 min-w-0">
        <div>
          <h2 class="text-sm font-semibold text-[var(--foreground)]">League Pool Roster: Fixed-Effects Elo &plusmn; 95% CI &amp; Empirical Nash Support</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Sorted by deterministic Bradley&ndash;Terry Elo; Nash weights solved via Regret Matching+</p>
        </div>
        <div id="roster-table" class="w-full overflow-x-auto"></div>
      </div>
    </section>

    <!-- Panel 4: Live MegaMek & A/B Proof (Optional) -->
    <section id="panel-gauntlet" class="space-y-4 hidden">
      <div id="gauntlet-content" class="space-y-4"></div>
    </section>
  </div>

  <script>
    const DATA = {data_json};
    const state = DATA.state || {{}};
    const evals = DATA.eval_events || [];
    const fullTournEvals = evals.filter(e =>
      e.is_full_tournament === true
      || (e.is_full_tournament === undefined && (e.chunk_main_update === 0 || (e.eval_4v4_def !== undefined && e.eval_4v4_def >= 0)))
    );
    const detSeriesEvals = fullTournEvals.length ? fullTournEvals : evals;
    const grads = DATA.grad_events || [];
    const expEvents = DATA.exp_events || grads;
    const gauntlet = DATA.gauntlet || null;

    let showOnlineElo = false;
    let matrixMode = "det";

    function cssVar(name, fallback) {{
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    }}

    function fmtPct(v, digits = 1) {{
      if (v === null || v === undefined || Number.isNaN(v) || v < 0) return "—";
      return (v * 100).toFixed(digits) + "%";
    }}

    function fmtNum(v, digits = 1) {{
      if (v === null || v === undefined || Number.isNaN(v)) return "—";
      return Number(v).toFixed(digits);
    }}

    function esc(s) {{
      return String(s).replace(/[&<>"']/g, c => ({{ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }}[c]));
    }}

    function initHeaderAndKPIs() {{
      const last = evals.length ? evals[evals.length - 1] : null;
      const lastDet = detSeriesEvals.length ? detSeriesEvals[detSeriesEvals.length - 1] : last;
      const decay = state.online_payoff_decay ?? (state.payoff && state.payoff.online_decay) ?? 0.98;
      const anchor = state.anchor_name || "rust_princess_varied_bot";
      const poolN = (state.members || []).length;
      const steps = last ? Number(last.env_steps || 0).toLocaleString() : "0";
      const mainUpd = last ? Number(last.main_update || 0) : 0;

      document.getElementById("subtitle").textContent =
        `Anchor: ${{anchor}} = 1200.0 | EWMA λ = ${{decay}} | Main updates: ${{mainUpd}} | Total env steps: ${{steps}} | Pool members: ${{poolN}} | Exploiter graduations: ${{grads.length}}`;

      const detElo = lastDet ? (lastDet.det_main_elo ?? lastDet.main_elo) : (state.eval_payoff && state.eval_payoff.elos && state.eval_payoff.elos.main);
      const detSe = lastDet ? (lastDet.det_main_elo_se ?? 0) : 0;
      const detExpl = lastDet ? (lastDet.det_nash_exploitability ?? lastDet.nash_exploitability ?? 0) : 0;
      const hardOpp = lastDet ? (lastDet.det_hardest_opponent || lastDet.hardest_opponent || "none") : "none";
      const lagMae = last ? (last.pfsp_lag_mae ?? 0) : 0;
      const weightTv = last ? (last.pfsp_weight_tv ?? 0) : 0;
      const gsNuc = lastDet ? (lastDet.gamescape_nuclear_norm ?? null) : null;
      const gsRank = lastDet ? (lastDet.gamescape_eff_rank ?? null) : null;
      const cov = last ? last.cover_rate : null;
      const foc = last ? last.focus_fire_rate : null;
      const tmm = last ? last.mean_tmm : null;
      const wr5 = last && last.eval_5v5_hard >= 0 ? last.eval_5v5_hard : (last ? last.eval_win_rate : null);
      const wrLabel = last && last.eval_5v5_hard >= 0 ? "5v5 HARD Rust WR" : "Deterministic Rust WR";

      const kpis = [
        {{
          label: "Deterministic BT Elo",
          value: detElo !== undefined ? `${{fmtNum(detElo, 1)}}` : "—",
          sub: detSe > 0 ? `95% Fisher CI ±${{fmtNum(1.96 * detSe, 1)}}` : `Anchored at ${{anchor}} = 1200`,
        }},
        {{
          label: "Det. Exploitability",
          value: `${{detExpl >= 0 ? "+" : ""}}${{fmtNum(detExpl, 3)}}`,
          sub: `Hardest opp: ${{hardOpp}}`,
        }},
        {{
          label: wrLabel,
          value: fmtPct(wr5, 1),
          sub: last && last.eval_4v4_def >= 0 ? `4v4 DEF: ${{fmtPct(last.eval_4v4_def, 1)}}` : `Hold-fire: ${{fmtPct(last ? last.hold_fire_rate : null, 2)}}`,
        }},
        {{
          label: "Cover / Focus / TMM",
          value: `${{fmtPct(cov, 0)}} / ${{fmtPct(foc, 0)}}`,
          sub: `Mean TMM: ${{fmtNum(tmm, 2)}} · Wpn/Fire: ${{fmtNum(last ? last.wpn_per_fire : null, 2)}}`,
        }},
        {{
          label: gsNuc !== null ? "Gamescape ||A||* & λ" : "EWMA λ Diagnostics",
          value: gsNuc !== null ? `||A||* ${{fmtNum(gsNuc, 2)}} (r=${{fmtNum(gsRank, 1)}})` : `MAE ${{fmtNum(lagMae, 3)}}`,
          sub: gsNuc !== null ? `MAE ${{fmtNum(lagMae, 3)}} · TV ${{fmtNum(weightTv, 3)}} · Grads: ${{grads.length}}` : `PFSP TV: ${{fmtNum(weightTv, 3)}} · Graduations: ${{grads.length}}`,
        }},
      ];

      document.getElementById("kpi-strip").innerHTML = kpis.map(k => `
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-1 min-w-0">
          <div class="text-xs text-[var(--muted-foreground)] truncate">${{esc(k.label)}}</div>
          <div class="text-lg sm:text-xl font-semibold font-mono tabular-nums text-[var(--foreground)] truncate">${{esc(k.value)}}</div>
          <div class="text-xs text-[var(--muted-foreground)] truncate">${{esc(k.sub)}}</div>
        </div>
      `).join("");

      if (gauntlet) {{
        document.getElementById("tab-gauntlet-btn").classList.remove("hidden");
      }}
    }}

    function renderLineChart(containerId, seriesList, opts = {{}}) {{
      const el = document.getElementById(containerId);
      if (!el) return;
      const validPts = seriesList.flatMap(s => s.points.filter(p => p.y !== null && p.y !== undefined && !Number.isNaN(p.y)));
      if (!validPts.length) {{
        el.innerHTML = `<div class="text-xs text-[var(--muted-foreground)] py-8 text-center">No checkpoint telemetry recorded yet.</div>`;
        return;
      }}

      const W = opts.width || 680;
      const H = opts.height || 260;
      const padL = 54, padR = 20, padT = 22, padB = 34;
      const innerW = W - padL - padR;
      const innerH = H - padT - padB;

      const xs = validPts.map(p => p.x);
      let xMin = Math.min(...xs), xMax = Math.max(...xs);
      if (xMax === xMin) {{ xMin -= 1; xMax += 1; }}

      const allYs = [];
      for (const s of seriesList) {{
        for (const p of s.points) {{
          if (p.y === null || p.y === undefined || Number.isNaN(p.y)) continue;
          allYs.push(p.y);
          if (p.lo !== undefined && !Number.isNaN(p.lo)) allYs.push(p.lo);
          if (p.hi !== undefined && !Number.isNaN(p.hi)) allYs.push(p.hi);
        }}
      }}
      if (opts.refLines) {{
        for (const rl of opts.refLines) allYs.push(rl.y);
      }}
      let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allYs);
      let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allYs);
      if (yMax - yMin < 1e-6) {{ yMin -= 1; yMax += 1; }}
      else if (opts.yMin === undefined || opts.yMax === undefined) {{
        const margin = (yMax - yMin) * 0.12;
        if (opts.yMin === undefined) yMin -= margin;
        if (opts.yMax === undefined) yMax += margin;
      }}

      const sx = x => padL + ((x - xMin) / (xMax - xMin)) * innerW;
      const sy = y => padT + (1 - (y - yMin) / (yMax - yMin)) * innerH;
      const fmtY = opts.fmtY || (v => v.toFixed(1));

      const gridColor = cssVar("--border", "#334155");
      const textColor = cssVar("--muted-foreground", "#94a3b8");
      const fgColor = cssVar("--foreground", "#e2e8f0");

      let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" class="w-full h-auto" role="img">`;

      // Horizontal gridlines
      const nTicks = 4;
      for (let i = 0; i <= nTicks; i++) {{
        const yv = yMin + (i / nTicks) * (yMax - yMin);
        const py = sy(yv);
        svg += `<line x1="${{padL}}" y1="${{py}}" x2="${{W - padR}}" y2="${{py}}" stroke="${{gridColor}}" stroke-dasharray="3 3" stroke-width="1" opacity="0.6" />`;
        svg += `<text x="${{padL - 8}}" y="${{py + 4}}" text-anchor="end" font-size="12" fill="${{textColor}}">${{esc(fmtY(yv))}}</text>`;
      }}

      // Reference lines
      if (opts.refLines) {{
        for (const rl of opts.refLines) {{
          const py = sy(rl.y);
          svg += `<line x1="${{padL}}" y1="${{py}}" x2="${{W - padR}}" y2="${{py}}" stroke="${{rl.color || textColor}}" stroke-dasharray="5 4" stroke-width="1.2" opacity="0.85" />`;
          svg += `<text x="${{W - padR - 4}}" y="${{py - 5}}" text-anchor="end" font-size="12" fill="${{rl.color || textColor}}">${{esc(rl.label)}}</text>`;
        }}
      }}

      // Graduation vertical markers
      if (opts.gradMarkers && grads.length) {{
        const warnC = cssVar("--warning", "#f59e0b");
        for (const g of grads) {{
          const gx = Number(g.main_update || 0);
          if (gx < xMin || gx > xMax) continue;
          const px = sx(gx);
          svg += `<line x1="${{px}}" y1="${{padT}}" x2="${{px}}" y2="${{H - padB}}" stroke="${{warnC}}" stroke-dasharray="2 3" stroke-width="1.3" opacity="0.75" />`;
          svg += `<title>${{esc(g.snapshot_name)}} (upd ${{gx}}, ${{g.trigger}}, rollWR=${{fmtPct(g.rolling_wr)}})</title>`;
        }}
      }}

      // Shaded CI bands first
      for (const s of seriesList) {{
        const pts = s.points.filter(p => p.lo !== undefined && p.hi !== undefined && !Number.isNaN(p.lo) && !Number.isNaN(p.hi));
        if (pts.length >= 2) {{
          const upper = pts.map(p => `${{sx(p.x).toFixed(1)}},${{sy(p.hi).toFixed(1)}}`).join(" ");
          const lower = [...pts].reverse().map(p => `${{sx(p.x).toFixed(1)}},${{sy(p.lo).toFixed(1)}}`).join(" ");
          svg += `<polygon points="${{upper}} ${{lower}}" fill="${{s.color}}" opacity="0.16" />`;
        }}
      }}

      // Lines and points
      for (const s of seriesList) {{
        const pts = s.points.filter(p => p.y !== null && p.y !== undefined && !Number.isNaN(p.y));
        if (!pts.length) continue;
        if (pts.length >= 2) {{
          const d = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(" ");
          svg += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="${{s.strokeWidth || 2.2}}" ${{s.dashed ? 'stroke-dasharray="5 4"' : ""}} />`;
        }}
        for (const p of pts) {{
          const tip = p.tip || `${{s.label}} @ upd ${{p.x}}: ${{fmtY(p.y)}}`;
          svg += `<circle cx="${{sx(p.x).toFixed(1)}}" cy="${{sy(p.y).toFixed(1)}}" r="${{s.radius || 3.4}}" fill="${{s.color}}"><title>${{esc(tip)}}</title></circle>`;
        }}
      }}

      // X axis labels
      const xTicks = Math.min(5, Math.max(2, new Set(xs).size));
      for (let i = 0; i < xTicks; i++) {{
        const xv = xMin + (i / Math.max(1, xTicks - 1)) * (xMax - xMin);
        const px = sx(xv);
        svg += `<text x="${{px}}" y="${{H - 10}}" text-anchor="middle" font-size="12" fill="${{textColor}}">u${{Math.round(xv)}}</text>`;
      }}

      // Legend
      let lx = padL;
      for (const s of seriesList) {{
        svg += `<rect x="${{lx}}" y="4" width="10" height="10" rx="2" fill="${{s.color}}" />`;
        svg += `<text x="${{lx + 14}}" y="13" font-size="12" fill="${{fgColor}}">${{esc(s.label)}}</text>`;
        lx += Math.max(115, s.label.length * 7.2 + 26);
      }}

      svg += `</svg>`;
      el.innerHTML = svg;
    }}

    function renderCharts() {{
      const c1 = cssVar("--chart-1", "#3b82f6");
      const c2 = cssVar("--chart-2", "#10b981");
      const c3 = cssVar("--chart-3", "#f59e0b");
      const c4 = cssVar("--chart-4", "#8b5cf6");
      const c5 = cssVar("--chart-5", "#ef4444");

      // 1. Bradley-Terry Elo chart (strictly full deterministic tournaments; optional stochastic rollout overlay)
      const eloSeries = [
        {{
          label: "Deterministic BT Elo (Full Tournaments, 95% CI)",
          color: c1,
          points: detSeriesEvals.map(e => {{
            const y = e.det_main_elo ?? e.main_elo;
            const se = e.det_main_elo_se ?? 0;
            return {{
              x: Number(e.main_update || 0),
              y,
              lo: y - 1.96 * se,
              hi: y + 1.96 * se,
              tip: `u${{e.main_update}}: Det BT Elo = ${{fmtNum(y, 1)}} ± ${{fmtNum(1.96 * se, 1)}} (95% CI)`,
            }};
          }}),
        }},
      ];
      if (showOnlineElo) {{
        eloSeries.push({{
          label: "Online Rollout Elo (temp=1.0, PFSP)",
          color: c3,
          dashed: true,
          strokeWidth: 1.8,
          radius: 2.6,
          points: evals.map(e => {{
            const y = e.online_main_elo ?? e.main_elo;
            const se = e.online_main_elo_se ?? 0;
            return {{
              x: Number(e.main_update || 0),
              y,
              tip: `u${{e.main_update}}: Online Rollout Elo (temp=1.0) = ${{fmtNum(y, 1)}} ± ${{fmtNum(1.96 * se, 1)}}`,
            }};
          }}),
        }});
      }}
      renderLineChart("chart-elo", eloSeries, {{
        height: 270,
        gradMarkers: true,
        refLines: [{{ y: 1200, label: "Anchor = 1200", color: cssVar("--muted-foreground", "#94a3b8") }}],
        fmtY: v => Math.round(v).toString(),
      }});

      // 2. Deterministic Exploitability (full tournaments only)
      renderLineChart("chart-expl", [
        {{
          label: "Det. Exploitability",
          color: c5,
          points: detSeriesEvals.map(e => ({{
            x: Number(e.main_update || 0),
            y: e.det_nash_exploitability ?? e.nash_exploitability,
            tip: `u${{e.main_update}}: DetExpl=${{fmtNum(e.det_nash_exploitability ?? e.nash_exploitability, 3)}} (${{e.det_hardest_opponent || e.hardest_opponent || "none"}})`,
          }})),
        }},
      ], {{
        width: 420,
        height: 200,
        gradMarkers: true,
        refLines: [{{ y: 0.0, label: "Zero Deficit (≥50% all)", color: c2 }}],
        fmtY: v => (v >= 0 ? "+" : "") + v.toFixed(2),
      }});

      // Graduations list
      const gradEl = document.getElementById("grad-list");
      if (!grads.length) {{
        gradEl.innerHTML = `<div class="text-[var(--muted-foreground)]">No Exploiter graduations recorded yet.</div>`;
      }} else {{
        gradEl.innerHTML = `<div class="font-medium text-[var(--foreground)]">Exploiter Graduations (${{grads.length}})</div>` +
          grads.slice(-6).map(g => `
            <div class="flex items-center justify-between gap-2 text-[var(--muted-foreground)]">
              <span class="font-mono text-[var(--foreground)] truncate">${{esc(g.snapshot_name)}}</span>
              <span class="shrink-0">u${{g.main_update}} &middot; ${{esc(g.trigger)}} &middot; WR ${{fmtPct(g.rolling_wr, 0)}}${{g.risk_label ? ` &middot; &eta;=${{fmtNum(g.risk_eta, 1)}}` : ""}}</span>
            </div>
          `).join("");
      }}

      // Outer-Loop 1D CARA Risk Meta-Trajectory table (if meta-samplers or risk_eta events present)
      const metaCard = document.getElementById("meta-risk-card");
      const metaTbl = document.getElementById("meta-risk-table");
      const riskRows = expEvents.filter(e => e.risk_eta !== undefined);
      const hasMeta = (state.meta_samplers && Object.keys(state.meta_samplers).length > 0) || riskRows.length > 0;
      if (metaCard && metaTbl && hasMeta) {{
        metaCard.classList.remove("hidden");
        const activeLines = Object.entries(state.roles || {{}})
          .filter(([r, info]) => r !== "main" && info && info.active_risk_util)
          .map(([r, info]) => {{
            const u = info.active_risk_util;
            return `<span class="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[var(--secondary)] text-xs font-mono">${{esc(r)}} g${{info.gen_idx}}: ${{esc(u.label)}} (&eta;=${{fmtNum(u.eta, 2)}}, p*=${{fmtPct(u.breach_threshold, 1)}}, ${{esc(u.source)}})</span>`;
          }}).join(" ");
        let h = activeLines ? `<div class="flex flex-wrap gap-2 mb-2">${{activeLines}}</div>` : "";
        if (!riskRows.length) {{
          h += `<div class="text-xs text-[var(--muted-foreground)]">Awaiting first Exploiter generation completion...</div>`;
        }} else {{
          h += `<table class="w-full text-xs border-collapse"><thead><tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
            <th class="py-1.5 pr-3">Role / Gen</th><th class="py-1.5 pr-3">Label (Src)</th><th class="py-1.5 pr-3">&eta; / Draw</th>
            <th class="py-1.5 pr-3">p*</th><th class="py-1.5 pr-3">rollWR</th><th class="py-1.5 pr-3">dCH+</th>
            <th class="py-1.5 pr-3">Fit</th><th class="py-1.5">Outcome</th></tr></thead><tbody>`;
          for (const e of riskRows) {{
            const rej = e.event === "exploiter_rejected";
            const badge = rej
              ? `<span class="px-1.5 py-0.5 rounded text-[10px] bg-red-500/20 text-red-400">REJECTED</span>`
              : `<span class="px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/20 text-emerald-400">${{esc(e.snapshot_name || "GRAD")}}</span>`;
            h += `<tr class="border-b border-[var(--border)]/50 font-mono">
              <td class="py-1.5 pr-3">${{esc(e.role)}} g${{e.generation}} (u${{e.main_update}})</td>
              <td class="py-1.5 pr-3">${{esc(e.risk_label || "")}} <span class="text-[var(--muted-foreground)]">(${{esc(e.risk_source || "")}})</span></td>
              <td class="py-1.5 pr-3">${{fmtNum(e.risk_eta, 2)}} / ${{fmtNum(e.risk_draw_payoff, 2)}}</td>
              <td class="py-1.5 pr-3">${{fmtPct(e.risk_breach_p, 1)}}</td>
              <td class="py-1.5 pr-3">${{fmtPct(e.rolling_wr, 1)}}</td>
              <td class="py-1.5 pr-3">${{fmtNum(e.pareto_hull_excess, 3)}}</td>
              <td class="py-1.5 pr-3">${{fmtNum(e.meta_fitness, 3)}}</td>
              <td class="py-1.5">${{badge}}</td></tr>`;
          }}
          h += `</tbody></table>`;
        }}
        metaTbl.innerHTML = h;
      }}

      // 3. Held-out Rust WR chart
      const wrSeries = [
        {{
          label: "Rust Eval WR (Mixed)",
          color: c1,
          points: evals.map(e => ({{ x: Number(e.main_update || 0), y: e.eval_win_rate }})),
        }},
      ];
      if (evals.some(e => e.eval_4v4_def >= 0)) {{
        wrSeries.push({{
          label: "4v4 DEFAULT",
          color: c2,
          points: evals.filter(e => e.eval_4v4_def >= 0).map(e => ({{ x: Number(e.main_update || 0), y: e.eval_4v4_def }})),
        }});
      }}
      if (evals.some(e => e.eval_5v5_hard >= 0)) {{
        wrSeries.push({{
          label: "5v5 HARD_TACTICAL",
          color: c4,
          points: evals.filter(e => e.eval_5v5_hard >= 0).map(e => ({{ x: Number(e.main_update || 0), y: e.eval_5v5_hard }})),
        }});
      }}
      renderLineChart("chart-wr", wrSeries, {{
        height: 220,
        yMin: 0.0,
        yMax: 1.0,
        gradMarkers: true,
        refLines: [{{ y: 0.9, label: "90% Target", color: c2 }}],
        fmtY: v => Math.round(v * 100) + "%",
      }});

      // 4. Tactical Behavior Telemetry (Cover, Woods, Focus Fire)
      renderLineChart("chart-tactics", [
        {{
          label: "Cover Rate (cond.)",
          color: c2,
          points: evals.filter(e => e.cover_rate !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.cover_rate }})),
        }},
        {{
          label: "Woods Rate (cond.)",
          color: c1,
          dashed: true,
          points: evals.filter(e => e.woods_rate !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.woods_rate }})),
        }},
        {{
          label: "Focus Fire Rate",
          color: c3,
          points: evals.filter(e => e.focus_fire_rate !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.focus_fire_rate }})),
        }},
      ], {{
        height: 240,
        yMin: 0.0,
        yMax: 1.0,
        gradMarkers: true,
        fmtY: v => Math.round(v * 100) + "%",
      }});

      // 5. EWMA Bias-Variance Compass
      renderLineChart("chart-lambda", [
        {{
          label: "PFSP Lag MAE (Bias)",
          color: c5,
          points: evals.filter(e => e.pfsp_lag_mae !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.pfsp_lag_mae }})),
        }},
        {{
          label: "PFSP Weight TV (Variance)",
          color: c4,
          points: evals.filter(e => e.pfsp_weight_tv !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.pfsp_weight_tv }})),
        }},
      ], {{
        height: 240,
        yMin: 0.0,
        gradMarkers: true,
        refLines: [{{ y: 0.12, label: "Lag Warning (0.12)", color: c5 }}],
        fmtY: v => v.toFixed(2),
      }});

      // 6. Mean TMM & Weapons/Fire
      renderLineChart("chart-fire", [
        {{
          label: "Mean TMM",
          color: c1,
          points: evals.filter(e => e.mean_tmm !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.mean_tmm }})),
        }},
        {{
          label: "Weapons / Fire Turn",
          color: c2,
          points: evals.filter(e => e.wpn_per_fire !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.wpn_per_fire }})),
        }},
      ], {{
        height: 220,
        yMin: 0.0,
        fmtY: v => v.toFixed(1),
      }});

      // 7. V-Trace p10(rho) & Hold-Fire
      renderLineChart("chart-vtrace", [
        {{
          label: "V-Trace p10(ρ)",
          color: c2,
          points: evals.filter(e => e.rho_p10 !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.rho_p10 }})),
        }},
        {{
          label: "Hold-Fire Rate",
          color: c5,
          points: evals.filter(e => e.hold_fire_rate !== undefined).map(e => ({{ x: Number(e.main_update || 0), y: e.hold_fire_rate }})),
        }},
      ], {{
        height: 220,
        yMin: 0.0,
        yMax: 1.05,
        refLines: [{{ y: 0.95, label: "Healthy p10(ρ) ≥ 0.95", color: c2 }}],
        fmtY: v => v.toFixed(2),
      }});
    }}

    function renderPayoffAndRoster() {{
      const pm = matrixMode === "det" ? (state.eval_payoff || state.payoff || {{}}) : (state.payoff || {{}});
      const recs = pm.records || {{}};
      const rawRecs = pm.raw_records || recs;
      const memberNames = (state.members || []).map(m => m.name);
      const allSet = new Set(["main", ...memberNames, ...Object.keys(recs)]);
      const names = ["main", ...[...allSet].filter(n => n !== "main" && n !== "main_exploiter" && n !== "league_exploiter")];

      const heatEl = document.getElementById("heatmap-wrap");
      if (names.length <= 1) {{
        heatEl.innerHTML = `<div class="text-xs text-[var(--muted-foreground)] py-6 text-center">No pairwise records yet.</div>`;
      }} else {{
        let htmlStr = `<table class="w-full border-collapse text-xs font-mono tabular-nums"><thead><tr><th class="p-2 text-left border-b border-[var(--border)] text-[var(--muted-foreground)]">Row \\ Col</th>`;
        for (const col of names) {{
          htmlStr += `<th class="p-2 text-center border-b border-[var(--border)] text-[var(--muted-foreground)] max-w-[110px] truncate" title="${{esc(col)}}">${{esc(col.replace("rust_", "").replace("_bot", ""))}}</th>`;
        }}
        htmlStr += `</tr></thead><tbody>`;
        for (const r of names) {{
          htmlStr += `<tr><td class="p-2 border-b border-[var(--border)] font-semibold text-[var(--foreground)] whitespace-nowrap">${{esc(r)}}</td>`;
          for (const c of names) {{
            if (r === c) {{
              htmlStr += `<td class="p-2 border-b border-[var(--border)] text-center text-[var(--muted-foreground)]">—</td>`;
              continue;
            }}
            const cell = recs[r] && recs[r][c];
            if (!cell) {{
              htmlStr += `<td class="p-2 border-b border-[var(--border)] text-center text-[var(--muted-foreground)] opacity-50">·</td>`;
              continue;
            }}
            const w = Number(cell[0] || 0), l = Number(cell[1] || 0), d = Number(cell[2] || 0);
            const n = w + l + d;
            const p = n > 1e-6 ? (w + 0.5 * d) / n : 0.5;
            const rc = rawRecs[r] && rawRecs[r][c];
            const nRaw = rc ? (Number(rc[0]) + Number(rc[1]) + Number(rc[2])) : Math.round(n);
            const alpha = Math.min(0.45, Math.abs(p - 0.5) * 0.9);
            const tint = p >= 0.5 ? `rgba(16, 185, 129, ${{alpha.toFixed(2)}})` : `rgba(239, 68, 68, ${{alpha.toFixed(2)}})`;
            htmlStr += `<td class="p-2 border-b border-[var(--border)] text-center" style="background:${{tint}}" title="${{esc(r)}} vs ${{esc(c)}}: ${{w.toFixed(1)}}W-${{l.toFixed(1)}}L-${{d.toFixed(1)}}D (raw N=${{nRaw}})">${{Math.round(p * 100)}}%<div class="text-xs text-[var(--muted-foreground)]">n=${{nRaw}}</div></td>`;
          }}
          htmlStr += `</tr>`;
        }}
        htmlStr += `</tbody></table>`;
        heatEl.innerHTML = htmlStr;
      }}

      // Roster table
      const detElos = (state.eval_payoff && state.eval_payoff.elos) || {{}};
      const detSes = (state.eval_payoff && state.eval_payoff.elo_ses) || {{}};
      const onlElos = (state.payoff && state.payoff.elos) || {{}};
      const onlSes = (state.payoff && state.payoff.elo_ses) || {{}};

      const rows = [
        {{
          name: "main",
          kind: "active_learner",
          det_elo: detElos.main ?? onlElos.main ?? 1200,
          det_se: detSes.main ?? 0,
          onl_elo: onlElos.main ?? 1200,
          onl_se: onlSes.main ?? 0,
          nash_w: evals.length ? (evals[evals.length - 1].main_nash_weight ?? 0) : 0,
          games: "—",
        }},
        ...(state.members || []).map(m => ({{
          name: m.name,
          kind: m.kind,
          det_elo: m.det_elo ?? detElos[m.name] ?? m.elo ?? 1200,
          det_se: m.det_elo_se ?? detSes[m.name] ?? 0,
          onl_elo: m.online_elo ?? onlElos[m.name] ?? m.elo ?? 1200,
          onl_se: m.online_elo_se ?? onlSes[m.name] ?? 0,
          nash_w: m.nash_weight ?? 0,
          games: m.games ?? 0,
        }})),
      ].sort((a, b) => b.det_elo - a.det_elo);

      document.getElementById("roster-table").innerHTML = `
        <table class="w-full border-collapse text-xs">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-left">
              <th class="py-2 pr-3">Entity</th>
              <th class="py-2 pr-3">Role / Kind</th>
              <th class="py-2 pr-3 font-mono">Det. BT Elo &plusmn; 95% CI</th>
              <th class="py-2 pr-3 font-mono">Online EWMA Elo</th>
              <th class="py-2 pr-3 font-mono">Nash Support</th>
              <th class="py-2 font-mono">Online Games</th>
            </tr>
          </thead>
          <tbody>
            ${{rows.map(r => `
              <tr class="border-b border-[var(--border)]">
                <td class="py-2 pr-3 font-mono font-semibold text-[var(--foreground)]">${{esc(r.name)}}</td>
                <td class="py-2 pr-3 text-[var(--muted-foreground)]">${{esc(r.kind)}}</td>
                <td class="py-2 pr-3 font-mono tabular-nums text-[var(--foreground)]">${{fmtNum(r.det_elo, 1)}} &plusmn; ${{fmtNum(1.96 * r.det_se, 1)}}</td>
                <td class="py-2 pr-3 font-mono tabular-nums text-[var(--muted-foreground)]">${{fmtNum(r.onl_elo, 1)}} &plusmn; ${{fmtNum(1.96 * r.onl_se, 1)}}</td>
                <td class="py-2 pr-3 font-mono tabular-nums text-[var(--foreground)]">${{fmtPct(r.nash_w, 1)}}</td>
                <td class="py-2 font-mono tabular-nums text-[var(--muted-foreground)]">${{esc(r.games)}}</td>
              </tr>
            `).join("")}}
          </tbody>
        </table>
      `;
    }}

    function renderGauntlet() {{
      if (!gauntlet) return;
      const el = document.getElementById("gauntlet-content");
      const sections = [];
      if (gauntlet.h2h_ab) {{
        const ab = gauntlet.h2h_ab;
        sections.push(`
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Controlled Same-Budget Head-to-Head A/B (${{esc(ab.label || "C1.5 vs. C1 Baseline")}})</h2>
            <p class="text-xs text-[var(--muted-foreground)]">${{esc(ab.subtitle || "")}}</p>
            <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div class="p-3 rounded-lg border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">Overall Score Rate</div><div class="text-lg font-mono font-semibold">${{fmtPct(ab.score_rate, 1)}}</div><div class="text-[var(--muted-foreground)]">${{ab.wins}}W-${{ab.losses}}L-${{ab.draws}}D</div></div>
              <div class="p-3 rounded-lg border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">95% Wilson CI</div><div class="text-lg font-mono font-semibold">${{esc(ab.wilson_ci || "—")}}</div><div class="text-[var(--muted-foreground)]">Implied &Delta;Elo: ${{esc(ab.elo_delta || "—")}}</div></div>
              <div class="p-3 rounded-lg border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">4v4 Mirrored</div><div class="text-lg font-mono font-semibold">${{fmtPct(ab.wr_4v4, 1)}}</div><div class="text-[var(--muted-foreground)]">${{esc(ab.record_4v4 || "")}}</div></div>
              <div class="p-3 rounded-lg border border-[var(--border)]"><div class="text-[var(--muted-foreground)]">5v5 Mirrored</div><div class="text-lg font-mono font-semibold">${{fmtPct(ab.wr_5v5, 1)}}</div><div class="text-[var(--muted-foreground)]">${{esc(ab.record_5v5 || "")}}</div></div>
            </div>
          </div>
        `);
      }}
      if (gauntlet.megamek_rows && gauntlet.megamek_rows.length) {{
        sections.push(`
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
            <h2 class="text-sm font-semibold text-[var(--foreground)]">Live Headless MegaMek Princess Gauntlets (A/B Comparison)</h2>
            <div class="overflow-x-auto">
              <table class="w-full border-collapse text-xs">
                <thead>
                  <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)] text-left">
                    <th class="py-2 pr-3">Suite / Scale</th>
                    <th class="py-2 pr-3 font-mono">C1.5 Record &amp; WR</th>
                    <th class="py-2 pr-3 font-mono">95% Wilson CI</th>
                    <th class="py-2 pr-3 font-mono">Surv. BV Ratio</th>
                    <th class="py-2 font-mono">C1 Baseline WR</th>
                  </tr>
                </thead>
                <tbody>
                  ${{gauntlet.megamek_rows.map(r => `
                    <tr class="border-b border-[var(--border)]">
                      <td class="py-2 pr-3 font-semibold text-[var(--foreground)]">${{esc(r.suite)}}</td>
                      <td class="py-2 pr-3 font-mono text-[var(--foreground)]">${{esc(r.record)}} (${{esc(r.wr)}})</td>
                      <td class="py-2 pr-3 font-mono text-[var(--muted-foreground)]">${{esc(r.ci || "—")}}</td>
                      <td class="py-2 pr-3 font-mono text-[var(--foreground)]">${{esc(r.bv_ratio || "—")}}</td>
                      <td class="py-2 font-mono text-[var(--muted-foreground)]">${{esc(r.baseline_wr || "—")}}</td>
                    </tr>
                  `).join("")}}
                </tbody>
              </table>
            </div>
          </div>
        `);
      }}
      el.innerHTML = sections.join("");
    }}

    // Tabs
    document.querySelectorAll(".tab-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach(b => b.setAttribute("aria-selected", b === btn ? "true" : "false"));
        ["elo", "tactics", "payoff", "gauntlet"].forEach(p => {{
          document.getElementById("panel-" + p).classList.toggle("hidden", p !== target);
        }});
      }});
    }});

    document.getElementById("toggle-online-elo").addEventListener("click", e => {{
      showOnlineElo = !showOnlineElo;
      e.currentTarget.setAttribute("aria-pressed", showOnlineElo ? "true" : "false");
      renderCharts();
    }});

    document.getElementById("btn-mat-det").addEventListener("click", () => {{
      matrixMode = "det";
      document.getElementById("btn-mat-det").setAttribute("aria-pressed", "true");
      document.getElementById("btn-mat-onl").setAttribute("aria-pressed", "false");
      renderPayoffAndRoster();
    }});
    document.getElementById("btn-mat-onl").addEventListener("click", () => {{
      matrixMode = "onl";
      document.getElementById("btn-mat-det").setAttribute("aria-pressed", "false");
      document.getElementById("btn-mat-onl").setAttribute("aria-pressed", "true");
      renderPayoffAndRoster();
    }});

    function renderAll() {{
      initHeaderAndKPIs();
      renderCharts();
      renderPayoffAndRoster();
      renderGauntlet();
    }}

    renderAll();
    window.addEventListener("themechange", renderAll);
  </script>
</body>
</html>
"""


def render_league_dashboard(
    league_dir: Path,
    out_html: Path,
    gauntlet_json: Optional[Path] = None,
    title: str = "BattleTech Classic RL — 3-Role Nash Self-Play League Dashboard",
) -> Path:
    payload = load_league_artifacts(league_dir=Path(league_dir), gauntlet_json=gauntlet_json)
    html_str = build_dashboard_html(payload, title=title)
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(html_str, encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render interactive HTML Proof-of-Work Dashboard from Nash League logs")
    parser.add_argument("--league-dir", type=Path, required=True, help="Directory with league_state.json + league_history.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output HTML file path")
    parser.add_argument("--gauntlet-json", type=Path, default=None, help="Optional JSON with A/B H2H and live MegaMek gauntlet results")
    parser.add_argument("--title", type=str, default="BattleTech Classic RL — 3-Role Nash Self-Play League Dashboard")
    args = parser.parse_args()

    out = render_league_dashboard(
        league_dir=args.league_dir,
        out_html=args.out,
        gauntlet_json=args.gauntlet_json,
        title=args.title,
    )
    print(f"Rendered interactive League dashboard to {out}", flush=True)


if __name__ == "__main__":
    main()
