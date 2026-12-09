"""Zero-backend single-file HTML exporter for Interventional-X traces & benchmarks."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def load_spans(path: Path) -> list[dict[str, Any]]:
    """Load OpenTelemetry-style JSONL trace spans safely."""
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding='utf-8').splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def summarize_spans(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-stage latency, adapter routing audit, and error totals."""
    total_ms = 0.0
    stages: dict[str, list[float]] = {}
    adapters: dict[str, int] = {}
    errors = 0
    for row in spans:
        duration = float(row.get('duration_ms') or row.get('elapsed_ms') or 0.0)
        total_ms += duration
        stage = str(row.get('stage') or row.get('name') or 'unknown')
        stages.setdefault(stage, []).append(duration)
        adapter = row.get('adapter_id') or row.get('attempted_adapter_id')
        if adapter:
            key = str(adapter)
            adapters[key] = adapters.get(key, 0) + 1
        if row.get('error') or row.get('status') == 'error':
            errors += 1
    stage_summary = {
        name: {
            'count': len(vals),
            'total_ms': round(sum(vals), 2),
            'max_ms': round(max(vals), 2),
        }
        for name, vals in sorted(stages.items())
    }
    return {
        'span_count': len(spans),
        'total_duration_ms': round(total_ms, 2),
        'error_count': errors,
        'adapters': adapters,
        'stages': stage_summary,
    }


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render_dashboard_html(
    title: str,
    spans: list[dict[str, Any]],
    benchmarks: dict[str, Any] | None = None,
) -> str:
    """Render a self-contained, XSS-escaped static HTML trace and benchmark explorer."""
    summary = summarize_spans(spans)
    max_ms = max(
        (float(s.get('duration_ms') or s.get('elapsed_ms') or 0.0) for s in spans),
        default=1.0,
    )
    max_ms = max(max_ms, 1.0)

    span_rows = []
    for row in spans[:200]:
        stage = _esc(row.get('stage') or row.get('name') or 'unknown')
        trace_id = _esc(str(row.get('trace_id', ''))[:12])
        adapter = _esc(row.get('adapter_id') or row.get('attempted_adapter_id') or '-')
        dur = float(row.get('duration_ms') or row.get('elapsed_ms') or 0.0)
        pct = min(100.0, max(2.0, (dur / max_ms) * 100.0))
        status = 'error' if (row.get('error') or row.get('status') == 'error') else 'ok'
        badge_cls = 'err' if status == 'error' else 'ok'
        span_rows.append(
            f'<tr><td><code>{trace_id}</code></td><td>{stage}</td>'
            f'<td><code>{adapter}</code></td>'
            f'<td><span class="badge {badge_cls}">{_esc(status)}</span></td>'
            f'<td><div class="bar-wrap"><div class="bar" style="width:{pct:.1f}%"></div>'
            f'<span>{dur:.1f} ms</span></div></td></tr>'
        )
    spans_html = '\n'.join(span_rows) or (
        '<tr><td colspan="5" class="muted">No spans supplied.</td></tr>'
    )

    bench_sections = []
    for section_name, rows in (benchmarks or {}).items():
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            cols = list(rows[0].keys())
            head = ''.join(f'<th>{_esc(c)}</th>' for c in cols)
            body_lines = []
            for item in rows:
                cells = ''.join(f'<td>{_esc(item.get(c, ""))}</td>' for c in cols)
                body_lines.append(f'<tr>{cells}</tr>')
            bench_sections.append(
                f'<section class="card"><h2>{_esc(section_name)}</h2>'
                f'<table><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(body_lines)}</tbody></table></section>'
            )
    bench_html = '\n'.join(bench_sections)
    adapter_chips = ' '.join(
        f'<span class="chip">{_esc(k)}: {v}</span>' for k, v in sorted(summary['adapters'].items())
    ) or '<span class="muted">None</span>'

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 8px; font-size: 22px; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; color: #79c0ff; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
           gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; color: #58a6ff; }}
  .kpi .lbl {{ font-size: 12px; color: #8b949e; margin-top: 4px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px;
           padding: 16px; margin-bottom: 20px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #21262d; }}
  th {{ color: #8b949e; font-weight: 600; }}
  code {{ background: #21262d; padding: 2px 6px; border-radius: 4px; font-size: 12px; }}
  .badge {{ padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: #1f6feb33; color: #58a6ff; }}
  .badge.err {{ background: #f8514933; color: #ff7b72; }}
  .chip {{ display: inline-block; background: #21262d; padding: 3px 8px;
           border-radius: 12px; margin-right: 6px; font-size: 12px; }}
  .bar-wrap {{ display: flex; align-items: center; gap: 8px; min-width: 140px; }}
  .bar {{ height: 8px; background: #2ea043; border-radius: 4px; }}
  .muted {{ color: #8b949e; }}
</style>
</head>
<body>
  <h1>{_esc(title)}</h1>
  <p class="muted">Zero-backend offline observability &amp; benchmark explorer</p>
  <div class="grid">
    <div class="kpi"><div class="val">{summary['span_count']}</div>
      <div class="lbl">Total Trace Spans</div></div>
    <div class="kpi"><div class="val">{summary['total_duration_ms']} ms</div>
      <div class="lbl">Cumulative Span Duration</div></div>
    <div class="kpi"><div class="val">{summary['error_count']}</div>
      <div class="lbl">Error Spans</div></div>
    <div class="kpi"><div class="val">{len(summary['stages'])}</div>
      <div class="lbl">Distinct Pipeline Stages</div></div>
  </div>
  <section class="card">
    <h2>Adapter Routing Coverage</h2>
    <div>{adapter_chips}</div>
  </section>
  {bench_html}
  <section class="card">
    <h2>Span Latency Waterfall</h2>
    <table>
      <thead><tr><th>Trace</th><th>Stage</th><th>Adapter</th>
      <th>Status</th><th>Duration</th></tr></thead>
      <tbody>{spans_html}</tbody>
    </table>
  </section>
</body>
</html>
'''


def export_dashboard(
    out_html: Path,
    title: str,
    spans_path: Path | None = None,
    benchmarks: dict[str, Any] | None = None,
) -> Path:
    spans = load_spans(spans_path) if spans_path is not None else []
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_dashboard_html(title, spans, benchmarks), encoding='utf-8')
    return out_html
