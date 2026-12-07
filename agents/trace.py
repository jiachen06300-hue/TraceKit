"""Structured JSONL execution tracer and self-contained HTML trace viewer generator."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any


class ExecutionTracer:
    """Records per-turn LLM calls, KV cache hits, tool runs, folds, and skill events to JSONL."""

    def __init__(self, *, session_id: str, trace_dir: Path | None = None, enabled: bool = True):
        self.session_id = session_id
        self.enabled = enabled
        root = trace_dir or (Path.cwd() / ".bear" / "traces")
        self.trace_path = root / f"{session_id}.jsonl"
        self._events: list[dict[str, Any]] = []

    def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ts": round(time.time(), 4),
            "session_id": self.session_id,
            "event": event_type,
            **payload,
        }
        self._events.append(row)
        if self.enabled:
            try:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            except Exception:
                pass
        return row

    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def summarize(self) -> dict[str, Any]:
        llm_events = [e for e in self._events if e.get("event") == "llm_call"]
        tool_events = [e for e in self._events if e.get("event") == "tool_call"]
        fold_events = [e for e in self._events if e.get("event") == "memory_fold"]
        rollback_events = [e for e in self._events if e.get("event") == "rollback"]
        total_in = sum(int(e.get("total_input_tokens", 0) or 0) for e in llm_events)
        total_cache = sum(int(e.get("cache_read_tokens", 0) or 0) for e in llm_events)
        total_out = sum(int(e.get("output_tokens", 0) or 0) for e in llm_events)
        return {
            "session_id": self.session_id,
            "trace_file": str(self.trace_path),
            "llm_calls": len(llm_events),
            "tool_calls": len(tool_events),
            "tool_failures": sum(1 for e in tool_events if not e.get("ok", True)),
            "memory_folds": len(fold_events),
            "rollbacks": len(rollback_events),
            "total_input_tokens": total_in,
            "total_cache_read_tokens": total_cache,
            "total_output_tokens": total_out,
            "cache_hit_rate": round((total_cache / total_in), 4) if total_in > 0 else 0.0,
        }


def load_trace_events(trace_path: Path) -> list[dict[str, Any]]:
    if not trace_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            continue
    return rows


def export_trace_html(trace_path: Path, out_path: Path | None = None) -> Path:
    """Export a single-file interactive HTML timeline report from a JSONL trace."""
    events = load_trace_events(trace_path)
    target = out_path or trace_path.with_suffix(".html")
    target.parent.mkdir(parents=True, exist_ok=True)
    events_json = json.dumps(events, ensure_ascii=False)
    safe_title = html.escape(trace_path.stem)

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>TraceKit Trace — {safe_title}</title>
<style>
  :root {{ --bg:#0f1419; --card:#171f27; --border:#273340; --text:#e6edf3; --muted:#8b9bb4; --accent:#f6c177; --cyan:#56d4dd; --green:#3fb950; --red:#f85149; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  h1 {{ margin:0 0 16px; font-size:20px; color:var(--accent); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .card .label {{ font-size:12px; color:var(--muted); }}
  .card .val {{ font-size:20px; font-weight:700; margin-top:4px; color:var(--cyan); }}
  .event {{ background:var(--card); border:1px solid var(--border); border-left:4px solid var(--cyan); border-radius:8px; padding:10px 14px; margin-bottom:10px; }}
  .event.llm_call {{ border-left-color:var(--accent); }}
  .event.tool_call.fail {{ border-left-color:var(--red); }}
  .event.tool_call.ok {{ border-left-color:var(--green); }}
  .event.memory_fold {{ border-left-color:#c678dd; }}
  .head {{ display:flex; justify-content:space-between; font-size:13px; font-weight:600; }}
  .meta {{ font-size:12px; color:var(--muted); margin-top:4px; }}
  pre {{ margin:8px 0 0; font-size:12px; white-space:pre-wrap; word-break:break-word; color:#cbd5e1; background:#0b0f14; padding:8px; border-radius:6px; }}
</style>
</head>
<body>
  <h1>TraceKit Execution Trace: {safe_title}</h1>
  <div id="summary" class="grid"></div>
  <div id="timeline"></div>
  <script>
    const events = {events_json};
    const llm = events.filter(e => e.event === 'llm_call');
    const tools = events.filter(e => e.event === 'tool_call');
    const folds = events.filter(e => e.event === 'memory_fold');
    const totIn = llm.reduce((a,b) => a + (b.total_input_tokens || 0), 0);
    const totCache = llm.reduce((a,b) => a + (b.cache_read_tokens || 0), 0);
    const totOut = llm.reduce((a,b) => a + (b.output_tokens || 0), 0);
    const hitRate = totIn > 0 ? ((totCache / totIn) * 100).toFixed(1) + '%' : '0.0%';
    const cards = [
      ['LLM Calls', llm.length],
      ['Tool Calls', tools.length],
      ['KV Cache Hit Rate', hitRate],
      ['Input / Cached', totIn + ' / ' + totCache],
      ['Output Tokens', totOut],
      ['Memory Folds', folds.length],
    ];
    document.getElementById('summary').innerHTML = cards.map(([k,v]) => `<div class="card"><div class="label">${{k}}</div><div class="val">${{v}}</div></div>`).join('');
    document.getElementById('timeline').innerHTML = events.map(e => {{
      const cls = [e.event, e.event === 'tool_call' ? (e.ok === false ? 'fail' : 'ok') : ''].join(' ');
      const title = e.event === 'tool_call' ? `tool_call: ${{e.tool || ''}} (${{e.duration_ms || 0}}ms)` :
                    e.event === 'llm_call' ? `llm_call: ${{e.model || ''}} (${{e.duration_ms || 0}}ms, cache=${{e.cache_read_tokens || 0}}/${{e.total_input_tokens || 0}})` :
                    e.event;
      const body = JSON.stringify(e, null, 2);
      return `<div class="event ${{cls}}"><div class="head"><span>${{title}}</span><span>${{e.time || ''}}</span></div><pre>${{body.replace(/</g,'&lt;')}}</pre></div>`;
    }}).join('');
  </script>
</body>
</html>"""
    target.write_text(doc, encoding="utf-8")
    return target
