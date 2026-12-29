#!/usr/bin/env python3
"""
WikiBench Web UI
----------------
A tiny, dependency-free local front end for browsing benchmark runs and
rendering their Wikipedia link webs.

Usage:
  ./wikibench_webui.py                 # http://127.0.0.1:8000
  ./wikibench_webui.py --port 8080 --open

Routes:
  /                        run browser (HTML)
  /api/runs                list of runs as JSON
  /viz?file=<name>&run=N   render the interactive path web for a run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, quote, urlparse

import yaml

from wikibench_visualize import (
    HTML_TEMPLATE,
    _payload_for_html,
    build_graph,
    load_run,
)

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"


def _load(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() in (".yaml", ".yml"):
            return yaml.safe_load(f)
        return json.load(f)


def _result_files() -> List[Path]:
    files: List[Path] = []
    for ext in ("*.json", "*.yaml", "*.yml"):
        files.extend(RESULTS_DIR.glob(ext))
    out = []
    for p in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name == "optimal_paths.json" or p.name.startswith("tasks_"):
            continue
        if p.name.startswith("batch_") or p.name.startswith("optimal_paths"):
            continue
        out.append(p)
    return out


def scan_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for p in _result_files():
        try:
            data = _load(p)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        if isinstance(data.get("runs"), list):
            for i, run in enumerate(data["runs"]):
                summary = run.get("summary") or {}
                optimal = run.get("optimal") or run.get("comparison") or {}
                runs.append({
                    "file": p.name,
                    "run": i,
                    "batch": True,
                    "provider": summary.get("provider") or "unknown",
                    "model": summary.get("model") or "unknown",
                    "start": summary.get("start") or "?",
                    "target": summary.get("target") or "?",
                    "status": summary.get("status") or "unknown",
                    "success": bool(summary.get("reached_target")),
                    "hops": summary.get("hops"),
                    "optimal_hops": optimal.get("hops"),
                    "elapsed_sec": summary.get("elapsed_sec"),
                })
        else:
            summary = data.get("summary") or {}
            if not summary:
                continue
            optimal = data.get("comparison") or data.get("optimal") or {}
            meta = data.get("meta") or {}
            runs.append({
                "file": p.name,
                "run": 0,
                "batch": False,
                "provider": summary.get("provider") or meta.get("provider") or "unknown",
                "model": summary.get("model") or meta.get("model") or "unknown",
                "start": summary.get("start") or "?",
                "target": summary.get("target") or "?",
                "status": summary.get("status") or "unknown",
                "success": bool(summary.get("reached_target")),
                "hops": summary.get("hops"),
                "optimal_hops": optimal.get("hops"),
                "elapsed_sec": summary.get("elapsed_sec"),
            })
    return runs


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WikiBench</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }
  header { padding:22px 28px 14px; border-bottom:1px solid var(--border); }
  header h1 { margin:0; font-size:19px; letter-spacing:.2px; }
  header p { margin:4px 0 0; color:var(--muted); font-size:12px; }
  main { padding:20px 28px 60px; max-width:1400px; }
  .toolbar { display:flex; align-items:center; gap:12px; margin-bottom:16px; flex-wrap:wrap; }
  input[type=search] { background:var(--panel); border:1px solid var(--border); color:var(--text);
                       border-radius:6px; padding:7px 10px; font:inherit; width:260px; }
  .count { color:var(--muted); font-size:12px; }
  table { width:100%; border-collapse:collapse; background:var(--panel);
          border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  th, td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--border);
           font-size:13px; vertical-align:middle; }
  th { color:var(--muted); font-weight:500; font-size:11px; text-transform:uppercase;
       letter-spacing:.6px; background:#11161c; }
  tr:last-child td { border-bottom:none; }
  tr:hover td { background:#1b2230; }
  .model { font-weight:500; }
  .muted { color:var(--muted); }
  .pill { display:inline-block; padding:1px 8px; border-radius:999px; font-size:11px; }
  .ok { background:#1a3f26; color:#7ee2a8; }
  .fail { background:#4a1c1f; color:#ff9da4; }
  .badge { background:#1f2937; color:#93c5fd; font-size:10px; padding:1px 6px; border-radius:4px; }
  a.action { color:#58a6ff; text-decoration:none; font-weight:500; }
  a.action:hover { text-decoration:underline; }
  .empty { color:var(--muted); padding:40px; text-align:center; }
</style>
</head>
<body>
<header>
  <h1>WikiBench</h1>
  <p>Browse runs and render the Wikipedia link web for any model path.</p>
</header>
<main>
  <div class="toolbar">
    <input id="q" type="search" placeholder="Filter by model, start, target..." />
    <span class="count" id="count"></span>
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Start</th><th>Target</th><th>Status</th>
        <th>Hops</th><th>Optimal</th><th>Source</th><th></th>
      </tr>
    </thead>
    <tbody id="rows"></tbody>
  </table>
  <div class="empty" id="empty" style="display:none">No runs found in results/ yet.</div>
</main>
<script>
let RUNS = [];
const rowsEl = document.getElementById('rows');
const emptyEl = document.getElementById('empty');
const countEl = document.getElementById('count');
const qEl = document.getElementById('q');

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
  });
}
function render() {
  const q = qEl.value.trim().toLowerCase();
  const list = RUNS.filter(function (r) {
    const hay = [r.model, r.provider, r.start, r.target, r.file].join(' ').toLowerCase();
    return !q || hay.indexOf(q) >= 0;
  });
  countEl.textContent = list.length + ' of ' + RUNS.length + ' runs';
  rowsEl.innerHTML = list.map(function (r) {
    const status = r.success ? '<span class="pill ok">success</span>'
                             : '<span class="pill fail">' + esc(r.status) + '</span>';
    const url = '/viz?file=' + encodeURIComponent(r.file) + '&run=' + r.run + '&depth=1';
    return '<tr>' +
      '<td class="model">' + esc(r.provider + ':' + r.model) + '</td>' +
      '<td>' + esc(String(r.start).replace(/_/g,' ')) + '</td>' +
      '<td>' + esc(String(r.target).replace(/_/g,' ')) + '</td>' +
      '<td>' + status + '</td>' +
      '<td>' + (r.hops == null ? '-' : r.hops) + '</td>' +
      '<td>' + (r.optimal_hops == null ? '-' : r.optimal_hops) + '</td>' +
      '<td><span class="badge">' + (r.batch ? 'batch' : 'single') + '</span> ' +
        '<span class="muted">' + esc(r.file) + '</span></td>' +
      '<td><a class="action" target="_blank" rel="noopener" href="' + url + '">Visualize &rarr;</a></td>' +
      '</tr>';
  }).join('');
  emptyEl.style.display = list.length ? 'none' : 'block';
}
fetch('/api/runs').then(function (r) { return r.json(); }).then(function (data) {
  RUNS = data; render();
});
qEl.addEventListener('input', render);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "WikiBenchUI/0.1"

    def log_message(self, fmt: str, *args) -> None:  # quieter default logging
        print(f"[web] {self.address_string()} {fmt % args}")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
            return

        if path == "/api/runs":
            body = json.dumps(scan_runs(), indent=2).encode("utf-8")
            self._send(200, "application/json; charset=utf-8", body)
            return

        if path == "/viz":
            file_name = (query.get("file") or [""])[0]
            try:
                run_idx = int((query.get("run") or ["0"])[0])
                depth = max(1, min(3, int((query.get("depth") or ["1"])[0])))
            except ValueError:
                self._send(400, "text/plain; charset=utf-8", b"Invalid run/depth parameter")
                return
            target_file = (RESULTS_DIR / file_name).resolve()
            if not file_name or RESULTS_DIR.resolve() not in target_file.parents or not target_file.exists():
                self._send(404, "text/plain; charset=utf-8", b"Result file not found")
                return
            try:
                run = load_run(target_file, run_idx)
                G = asyncio.run(build_graph(
                    run["agent_path"], run["optimal_path"],
                    run.get("start"), run.get("target"),
                    depth=depth, max_nodes=400,
                ))
                payload = _payload_for_html(G, run)
                html = HTML_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
                self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
            except Exception as e:
                self._send(500, "text/plain; charset=utf-8", f"Error rendering visualization: {e}".encode("utf-8"))
            return

        self._send(404, "text/plain; charset=utf-8", b"Not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local WikiBench result browser and path visualizer.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    parser.add_argument("--open", action="store_true", help="Open the UI in a browser")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[INFO] WikiBench UI running at {url}")
    print("[INFO] Press Ctrl+C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Stopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
