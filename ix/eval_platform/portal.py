"""Zero-backend four-tab static HTML portal unifying Data Platform and Eval Platform."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ix.data_platform.catalog import AssetRecord
from ix.eval_platform.ledger import EvalRunRecord
from ix.eval_platform.release_gate import GateDecision


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render_dual_platform_html(
    title: str,
    assets: list[AssetRecord],
    mermaid_dag: str,
    runs: list[EvalRunRecord],
    decisions: list[GateDecision],
    flywheel_summary: dict[str, Any],
) -> str:
    """Render an XSS-escaped, self-contained HTML portal with 4 interactive client-side tabs."""
    asset_rows = []
    for a in assets:
        lock = (
            '<span class="badge ok">FROZEN</span>'
            if a.frozen else '<span class="badge">LIVE</span>'
        )
        parents = ', '.join(a.parent_ids) if a.parent_ids else '—'
        q_txt = json.dumps(a.quality_summary, ensure_ascii=False)[:120]
        asset_rows.append(
            f'<tr><td><code>{_esc(a.asset_id)}</code></td><td>{_esc(a.kind)}</td>'
            f'<td>{a.row_count}</td><td>{lock}</td>'
            f'<td><code>{_esc(a.sha256[:12])}</code></td>'
            f'<td><code>{_esc(parents)}</code></td><td>{_esc(q_txt)}</td></tr>'
        )

    run_rows = []
    for r in runs:
        tag = '<span class="badge ok">BASELINE</span>' if r.is_baseline else ''
        m_txt = ' | '.join(f'{k}={v:.4f}' for k, v in sorted(r.metrics.items()))
        lat = f'{r.latency_p50_ms:.1f} ms' if r.latency_p50_ms is not None else '—'
        run_rows.append(
            f'<tr><td><code>{_esc(r.run_id)}</code> {tag}</td>'
            f'<td><code>{_esc(r.suite_name)}</code></td>'
            f'<td>{_esc(r.model_version)}</td>'
            f'<td><code>{_esc(r.git_sha[:7])}</code></td>'
            f'<td>{_esc(m_txt)}</td><td>{_esc(lat)}</td><td>{_esc(r.notes)}</td></tr>'
        )

    gate_cards = []
    for d in decisions:
        cls = 'ok' if d.verdict == 'PASS' else 'err'
        r_lines = []
        for rule in d.rules:
            rc = 'ok' if rule.passed else 'err'
            b = f'{rule.baseline_value:.4f}' if rule.baseline_value is not None else '—'
            c = f'{rule.candidate_value:.4f}' if rule.candidate_value is not None else 'MISSING'
            dl = f'{rule.delta:+.4f}' if rule.delta is not None else '—'
            r_lines.append(
                f'<tr><td><code>{_esc(rule.metric)}</code></td><td>{b}</td><td>{c}</td>'
                f'<td>{dl}</td><td><span class="badge {rc}">'
                f'{"PASS" if rule.passed else "FAIL"}</span></td>'
                f'<td>{_esc(rule.reason)}</td></tr>'
            )
        gate_cards.append(
            f'<div class="card"><h3><span class="badge {cls}">{_esc(d.verdict)}</span> '
            f'{_esc(d.policy_id)} — <code>{_esc(d.candidate_run_id)}</code> vs '
            f'<code>{_esc(d.baseline_run_id or "none")}</code></h3>'
            f'<table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th>'
            f'<th>Delta</th><th>Status</th><th>Reason</th></tr></thead>'
            f'<tbody>{"".join(r_lines)}</tbody></table></div>'
        )

    buckets = flywheel_summary.get('failure_buckets', {})
    bucket_rows = ''.join(
        f'<tr><td><code>{_esc(k)}</code></td><td>{int(v)}</td></tr>'
        for k, v in buckets.items()
    ) or '<tr><td colspan="2" class="muted">No badcases recorded.</td></tr>'

    passed_gates = sum(1 for d in decisions if d.verdict == 'PASS')
    blocked_gates = sum(1 for d in decisions if d.verdict == 'BLOCK')

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  h2, h3 {{ margin: 0 0 12px; color: #79c0ff; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
           gap: 12px; margin: 16px 0 20px; }}
  .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }}
  .kpi .v {{ font-size: 22px; font-weight: 700; color: #58a6ff; }}
  .kpi .l {{ font-size: 12px; color: #8b949e; margin-top: 4px; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }}
  .tab-btn {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d;
              border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }}
  .tab-btn.active {{ background: #1f6feb; border-color: #388bfd; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px;
           padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #21262d; }}
  th {{ color: #8b949e; }}
  code {{ background: #21262d; padding: 2px 6px; border-radius: 4px; font-size: 12px; }}
  pre {{ background: #0b0f14; padding: 12px; border-radius: 6px; overflow-x: auto; }}
  .badge {{ padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 700;
            background: #30363d; color: #e6edf3; }}
  .badge.ok {{ background: #23863644; color: #3fb950; }}
  .badge.err {{ background: #da363344; color: #ff7b72; }}
  .muted {{ color: #8b949e; }}
</style>
</head>
<body>
  <h1>{_esc(title)}</h1>
  <p class="muted">Zero-backend offline Data Platform + Evaluation Platform Portal</p>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(assets)}</div>
      <div class="l">Versioned Data Assets</div></div>
    <div class="kpi"><div class="v">{len(runs)}</div>
      <div class="l">Immutable Eval Runs</div></div>
    <div class="kpi"><div class="v">{passed_gates} PASS / {blocked_gates} BLOCK</div>
      <div class="l">Release Gate Audits</div></div>
    <div class="kpi"><div class="v">{flywheel_summary.get('total_unique_badcases', 0)}</div>
      <div class="l">Flywheel Badcases
      ({flywheel_summary.get('quarantined_eval_only_count', 0)} Quarantined)</div></div>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('data', this)">
      1. Data Catalog &amp; Lineage</button>
    <button class="tab-btn" onclick="showTab('runs', this)">2. Eval Run Ledger</button>
    <button class="tab-btn" onclick="showTab('gates', this)">3. Release Gates</button>
    <button class="tab-btn" onclick="showTab('flywheel', this)">4. Badcase Flywheel</button>
  </div>
  <div id="tab-data" class="panel active">
    <div class="card">
      <h2>Dataset &amp; Feature Asset Catalog</h2>
      <table><thead><tr><th>Asset ID</th><th>Kind</th><th>Rows</th><th>Lock</th>
      <th>SHA-256</th><th>Parents</th><th>Quality Summary</th></tr></thead>
      <tbody>{"".join(asset_rows)}</tbody></table>
    </div>
    <div class="card"><h2>Lineage DAG (Mermaid Source)</h2><pre>{_esc(mermaid_dag)}</pre></div>
  </div>
  <div id="tab-runs" class="panel">
    <div class="card">
      <h2>Immutable Evaluation Run Leaderboard</h2>
      <table><thead><tr><th>Run ID</th><th>Suite</th><th>Model</th><th>Git SHA</th>
      <th>Metrics</th><th>P50 Latency</th><th>Notes</th></tr></thead>
      <tbody>{"".join(run_rows)}</tbody></table>
    </div>
  </div>
  <div id="tab-gates" class="panel">{"".join(gate_cards)}</div>
  <div id="tab-flywheel" class="panel">
    <div class="card">
      <h2>Contamination-Safe Badcase Flywheel</h2>
      <p>Train Review Pool: <b>{flywheel_summary.get('train_review_pool_count', 0)}</b> |
         Quarantined Eval-Only: <b>{flywheel_summary.get('quarantined_eval_only_count', 0)}</b> |
         Duplicates Skipped: <b>{flywheel_summary.get('duplicates_skipped', 0)}</b> |
         Firewall Active:
         <b>{_esc(flywheel_summary.get('contamination_firewall_active', False))}</b></p>
      <table><thead><tr><th>Failure Code</th><th>Count</th></tr></thead>
      <tbody>{bucket_rows}</tbody></table>
    </div>
  </div>
  <script>
    function showTab(id, btn) {{
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + id).classList.add('active');
      btn.classList.add('active');
    }}
  </script>
</body>
</html>
'''


def export_dual_platform_portal(
    out_html: Path,
    title: str,
    assets: list[AssetRecord],
    mermaid_dag: str,
    runs: list[EvalRunRecord],
    decisions: list[GateDecision],
    flywheel_summary: dict[str, Any],
) -> Path:
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(
        render_dual_platform_html(title, assets, mermaid_dag, runs, decisions, flywheel_summary),
        encoding='utf-8',
    )
    return out_html
