#!/usr/bin/env python3
"""
WikiBench Web UI
----------------
A local front end for WikiBench.

Features:
  - browse and visualize existing runs
  - run a navigation episode with Ollama / OpenRouter / OpenAI / Groq
  - searchable OpenRouter model picker (API key auto-read from env or secrets.local)
  - random Wikipedia start article, or paste a Wikipedia URL/title
  - automatic optimal-path computation + multi-axis scoring
  - Max steps defaults to 1.5x the optimal hops and can never go below it
  - live leaderboard

API keys are read from the environment. If a `secrets.local` file exists in the
repo root (lines of the form `export KEY=value` or `KEY=value`), it is loaded
automatically without overriding variables that are already exported.

Usage:
  ./wikibench_webui.py                 # http://127.0.0.1:8000
  ./wikibench_webui.py --port 8080 --open
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote, urlparse

import requests
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_TARGET = "Adolf Hitler"


def load_secrets_local() -> None:
    """Load KEY=VALUE / export KEY=VALUE lines from secrets.local (if present)."""
    for name in ("secrets.local", ".secrets.local"):
        p = SCRIPT_DIR / name
        if not p.exists():
            continue
        try:
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        except Exception as e:
            print(f"[WARN] Could not read {p}: {e}")


load_secrets_local()

try:
    from dotenv import load_dotenv
    load_dotenv(SCRIPT_DIR / ".env")
except Exception:
    pass

from wikibench_backends import (  # noqa: E402
    BackendError,
    detect_providers,
    get_backend,
    list_openrouter_models,
    resolve_provider,
)
from wikibench_ollama_harness import (  # noqa: E402
    compute_optimal_path,
    load_prompt_template,
    resolve_prompt_path,
    run_navigation,
    save_results,
)
from wikibench_scoring import AXES, score_run  # noqa: E402
from wikibench_visualize import (  # noqa: E402
    build_graph,
    load_run,
    render_html_string,
)

# Optional: leaderboard builder
try:
    from wikibench_benchmark import build_leaderboard  # noqa: E402
except Exception:  # pragma: no cover
    build_leaderboard = None  # type: ignore

_MODEL_CACHE: Dict[str, Any] = {}
_RUN_TOKEN = secrets.token_hex(32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
                    "file": p.name, "run": i, "batch": True,
                    "provider": summary.get("provider") or "unknown",
                    "model": summary.get("model") or "unknown",
                    "start": summary.get("start") or "?",
                    "target": summary.get("target") or "?",
                    "status": summary.get("status") or "unknown",
                    "success": bool(summary.get("reached_target")),
                    "hops": summary.get("hops"),
                    "optimal_hops": optimal.get("hops"),
                })
        else:
            summary = data.get("summary") or {}
            if not summary:
                continue
            optimal = data.get("comparison") or data.get("optimal") or {}
            meta = data.get("meta") or {}
            runs.append({
                "file": p.name, "run": 0, "batch": False,
                "provider": summary.get("provider") or meta.get("provider") or "unknown",
                "model": summary.get("model") or meta.get("model") or "unknown",
                "start": summary.get("start") or "?",
                "target": summary.get("target") or "?",
                "status": summary.get("status") or "unknown",
                "success": bool(summary.get("reached_target")),
                "hops": summary.get("hops"),
                "optimal_hops": optimal.get("hops"),
            })
    return runs


def normalize_wiki_input(value: str) -> str:
    """Accept a title, a Wikipedia URL, or an index.php?title= URL."""
    v = (value or "").strip()
    if not v:
        return ""
    if v.lower().startswith("http://") or v.lower().startswith("https://"):
        parsed = urlparse(v)
        if "/wiki/" in parsed.path:
            title = parsed.path.split("/wiki/", 1)[1]
            title = urllib.parse.unquote(title)
        else:
            qs = parse_qs(parsed.query)
            title = (qs.get("title") or [""])[0]
        return title.replace(" ", "_").split("#", 1)[0]
    return v.replace(" ", "_")


def _wiki_get(params: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(params)
    params.setdefault("format", "json")
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        headers={"User-Agent": "WikiBenchBot/0.3 (+https://github.com/soyuz43/wikibench)"},
        timeout=20,
    )
    r.raise_for_status()
    return r.json()


def random_article() -> str:
    data = _wiki_get({
        "action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 1,
    })
    pages = data.get("query", {}).get("random", [])
    if not pages:
        raise RuntimeError("No random article returned")
    return pages[0]["title"].replace(" ", "_")


def _fetch_openai_models(base_url: str, api_key: str) -> List[str]:
    url = base_url.rstrip("/") + "/models"
    r = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=20)
    r.raise_for_status()
    return sorted(m.get("id", "") for m in r.json().get("data", []) if m.get("id"))


def models_for_provider(provider: str, refresh: bool = False) -> Dict[str, Any]:
    if provider == "auto":
        try:
            provider = resolve_provider("auto", None)
        except BackendError as e:
            return {"provider": "auto", "models": [], "error": str(e)}
    cache_key = provider
    if not refresh and cache_key in _MODEL_CACHE:
        cached = _MODEL_CACHE[cache_key]
        if time.time() - cached["ts"] < 300:
            return cached["data"]

    result: Dict[str, Any] = {"provider": provider, "models": [], "error": None}
    try:
        if provider == "openrouter":
            key = os.getenv("OPENROUTER_API_KEY")
            if not key:
                result["error"] = "OPENROUTER_API_KEY is not set (env or secrets.local)."
            else:
                raw = list_openrouter_models(key)
                result["models"] = [
                    {
                        "id": m.get("id", ""),
                        "name": m.get("name") or m.get("id", ""),
                        "context": m.get("context_length"),
                        "prompt_price": (m.get("pricing") or {}).get("prompt"),
                    }
                    for m in raw if m.get("id")
                ]
        elif provider == "ollama":
            try:
                out = subprocess.check_output(["ollama", "list"], timeout=15).decode(
                    "utf-8", errors="ignore"
                )
                for line in out.splitlines()[1:]:
                    parts = line.split()
                    if parts:
                        result["models"].append({"id": parts[0], "name": parts[0]})
            except Exception as e:
                result["error"] = f"Could not list Ollama models: {e}"
        elif provider == "openai":
            key = os.getenv("OPENAI_API_KEY")
            if not key:
                result["error"] = "OPENAI_API_KEY is not set."
            else:
                base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
                result["models"] = [{"id": m, "name": m} for m in _fetch_openai_models(base, key)]
        elif provider == "groq":
            key = os.getenv("GROQ_API_KEY")
            if not key:
                result["error"] = "GROQ_API_KEY is not set."
            else:
                base = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
                result["models"] = [{"id": m, "name": m} for m in _fetch_openai_models(base, key)]
        elif provider == "openai-compatible":
            key = os.getenv("WIKIBENCH_API_KEY")
            base = os.getenv("WIKIBENCH_BASE_URL")
            if not key or not base:
                result["error"] = "WIKIBENCH_API_KEY and WIKIBENCH_BASE_URL are not set."
            else:
                result["models"] = [{"id": m, "name": m} for m in _fetch_openai_models(base, key)]
        else:
            result["error"] = f"Unknown provider: {provider}"
    except Exception as e:
        result["error"] = str(e)

    _MODEL_CACHE[cache_key] = {"ts": time.time(), "data": result}
    return result


MAX_BFS_DEPTH = 10
DEFAULT_BFS_DEPTH = 6

_OPTIMAL_CACHE: Dict[tuple, Dict[str, Any]] = {}
_OPTIMAL_LOCK = threading.Lock()
_OPTIMAL_INFLIGHT: Dict[tuple, Dict[str, Any]] = {}


def clamp_max_depth(value: Any) -> int:
    """Apply the same BFS depth bounds everywhere (API preview, run, cache key)."""
    try:
        depth = int(value)
    except (TypeError, ValueError):
        depth = DEFAULT_BFS_DEPTH
    return max(1, min(MAX_BFS_DEPTH, depth))


def budget_steps(optimal_hops: int) -> int:
    """Default max-steps budget: 50% more than the optimal path."""
    return max(1, int(math.ceil(optimal_hops * 1.5)))


def optimal_for(start: str, target: str, max_depth: int) -> Dict[str, Any]:
    """Compute (and cache) the optimal path between two normalized Wikipedia titles.

    Concurrent callers for the same key share one running search.  Only
    successful results are cached: transient Wikipedia failures (or a search
    stopped by its work limit) must not poison previews and runs until restart.
    """
    max_depth = clamp_max_depth(max_depth)
    key = (start, target, max_depth)
    with _OPTIMAL_LOCK:
        cached = _OPTIMAL_CACHE.get(key)
        if cached is not None:
            return dict(cached)
        entry = _OPTIMAL_INFLIGHT.get(key)
        if entry is None:
            entry = {
                "event": threading.Event(),
                "result": None,
                "error": None,
            }
            _OPTIMAL_INFLIGHT[key] = entry
            leader = True
        else:
            leader = False

    if not leader:
        entry["event"].wait()
        if entry["error"] is not None:
            raise entry["error"]
        return dict(entry["result"])

    try:
        result = compute_optimal_path(start, target, max_depth=max_depth)
        result = dict(result)
        result["start"] = start
        result["target"] = target
        entry["result"] = result
        # Only a genuine found path is deterministic enough to keep forever.
        # Failed/incomplete searches are retried on the next request.
        if result.get("hops") is not None:
            with _OPTIMAL_LOCK:
                _OPTIMAL_CACHE[key] = result
        return dict(result)
    except Exception as e:
        entry["error"] = e
        raise
    finally:
        with _OPTIMAL_LOCK:
            _OPTIMAL_INFLIGHT.pop(key, None)
        entry["event"].set()


def run_episode(payload: Dict[str, Any]) -> Dict[str, Any]:
    provider = payload.get("provider") or "auto"
    model = payload.get("model") or None
    start = normalize_wiki_input(payload.get("start", ""))
    target = normalize_wiki_input(payload.get("target", ""))
    if not start or not target:
        raise ValueError("Both start and target articles are required.")

    max_steps_raw = payload.get("max_steps")
    max_steps_given = None if max_steps_raw in (None, "") else int(max_steps_raw)
    max_retries_raw = payload.get("max_retries")
    max_retries = int(2 if max_retries_raw in (None, "") else max_retries_raw)
    max_depth_raw = payload.get("max_depth")
    max_depth = clamp_max_depth(
        DEFAULT_BFS_DEPTH if max_depth_raw in (None, "") else max_depth_raw
    )
    seed_raw = payload.get("seed")
    seed = int(seed_raw) if seed_raw not in (None, "") else None

    # The optimal path is always computed first: it gives full multi-axis
    # scoring AND a hard lower bound on max_steps (the model cannot be
    # expected to reach the target in fewer hops than a shortest path).
    optimal = optimal_for(start, target, max_depth)
    optimal_hops = optimal.get("hops")
    if optimal_hops is not None:
        min_steps = max(1, int(optimal_hops))
        if max_steps_given is None:
            max_steps = budget_steps(int(optimal_hops))
        else:
            # Hard floor: the budget can never be below the optimal hop count.
            max_steps = max(int(max_steps_given), min_steps)
    else:
        max_steps = 20 if max_steps_given is None else max(1, int(max_steps_given))

    backend = get_backend(provider, model)
    prompt_path = resolve_prompt_path(None)
    prompt_template = load_prompt_template(prompt_path)

    trace, summary = run_navigation(
        model=backend.model,
        start_title=start,
        target_title=target,
        max_steps=max_steps,
        max_retries=max_retries,
        prompt_template=prompt_template,
        generate_fn=backend.generate,
        provider=backend.provider,
    )
    scores = score_run(summary, optimal, trace=trace["trace"])
    out_path = save_results(
        model=backend.model,
        start=start,
        target=target,
        prompt_path=prompt_path,
        trace=trace,
        summary=summary,
        comparison=optimal,
        provider=backend.provider,
        seed=seed,
    )
    return {
        "summary": summary,
        "scores": scores,
        "optimal": optimal,
        "max_steps": max_steps,
        "file": out_path.name,
        "viz_url": "/viz?file=" + quote(out_path.name) + "&run=0&depth=1",
    }


def leaderboard_data() -> Dict[str, Any]:
    if build_leaderboard is None:
        return {"leaderboard": []}
    return build_leaderboard(RESULTS_DIR)


# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WikiBench</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --panel2:#11161c; --border:#30363d;
          --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#7ee2a8;
          --red:#ff9da4; --purple:#c297ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }
  header { display:flex; align-items:center; gap:18px; padding:14px 24px;
           border-bottom:1px solid var(--border); background:var(--panel2); }
  header h1 { margin:0; font-size:17px; letter-spacing:.2px; }
  nav { display:flex; gap:4px; margin-left:8px; }
  nav button { background:transparent; border:1px solid transparent; color:var(--muted);
               padding:6px 12px; border-radius:6px; cursor:pointer; font:inherit; }
  nav button:hover { color:var(--text); }
  nav button.active { background:var(--panel); border-color:var(--border); color:var(--text); }
  main { padding:20px 24px 80px; max-width:1400px; }
  .tab { display:none; }
  .tab.active { display:block; }
  .grid { display:grid; grid-template-columns: minmax(360px, 440px) 1fr; gap:20px; align-items:start; }
  @media (max-width: 1000px) { .grid { grid-template-columns: 1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:16px; }
  .card h2 { margin:0 0 12px; font-size:12px; text-transform:uppercase; letter-spacing:.8px;
             color:var(--muted); font-weight:600; }
  label { display:block; font-size:11px; text-transform:uppercase; letter-spacing:.5px;
          color:var(--muted); margin:12px 0 5px; }
  input, select, textarea { width:100%; background:#0d1117; color:var(--text);
      border:1px solid var(--border); border-radius:6px; padding:7px 9px; font:inherit; }
  input:focus, select:focus, textarea:focus { outline:none; border-color:var(--accent); }
  .row { display:flex; gap:8px; }
  .row > * { flex:1; }
  .row > button { flex:0 0 auto; }
  button.primary { background:#238636; border:1px solid #2ea043; color:#fff; }
  button.primary:hover { background:#2ea043; }
  button.primary:disabled { opacity:.55; cursor:wait; }
  button.ghost { background:var(--panel2); border:1px solid var(--border); color:var(--text);
                 border-radius:6px; padding:7px 12px; cursor:pointer; font:inherit; }
  button.ghost:hover { border-color:var(--accent); }
  button.run { width:100%; margin-top:16px; padding:10px; font-weight:600; border-radius:6px;
               cursor:pointer; font-size:14px; }
  .hint { color:var(--muted); font-size:11px; margin-top:5px; }
  .combo { position:relative; }
  .combo-list { position:absolute; z-index:30; left:0; right:0; top:100%; margin-top:4px;
       background:var(--panel2); border:1px solid var(--border); border-radius:6px;
       max-height:280px; overflow-y:auto; display:none; box-shadow:0 10px 30px rgba(0,0,0,.5); }
  .combo-list.show { display:block; }
  .combo-item { padding:6px 10px; cursor:pointer; border-bottom:1px solid #21262d; }
  .combo-item:last-child { border-bottom:none; }
  .combo-item:hover, .combo-item.sel { background:#1f6feb33; }
  .combo-item .meta { color:var(--muted); font-size:10px; }
  .combo-empty { padding:8px 10px; color:var(--muted); font-size:12px; }
  details { margin-top:12px; }
  summary { cursor:pointer; color:var(--muted); font-size:12px; }
  details .row { margin-top:8px; }
  .result { min-height:140px; }
  .kv { display:flex; justify-content:space-between; gap:10px; padding:3px 0; border-bottom:1px solid #21262d; }
  .kv:last-child { border-bottom:none; }
  .kv span:first-child { color:var(--muted); }
  .pill { display:inline-block; padding:1px 8px; border-radius:999px; font-size:11px; }
  .ok { background:#1a3f26; color:var(--green); }
  .fail { background:#4a1c1f; color:var(--red); }
  table { width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border);
          border-radius:8px; overflow:hidden; margin-top:12px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); font-size:12px; }
  th { color:var(--muted); font-weight:500; font-size:10px; text-transform:uppercase;
       letter-spacing:.5px; background:var(--panel2); }
  tr:last-child td { border-bottom:none; }
  tr:hover td { background:#1b2230; }
  .muted { color:var(--muted); }
  a.action { color:var(--accent); text-decoration:none; font-weight:500; }
  a.action:hover { text-decoration:underline; }
  .toolbar { display:flex; gap:10px; align-items:center; margin-bottom:12px; flex-wrap:wrap; }
  .toolbar input { width:260px; }
  .scorebar { height:5px; background:#21262d; border-radius:3px; overflow:hidden; width:90px; display:inline-block;
              vertical-align:middle; margin-right:6px; }
  .scorebar i { display:block; height:100%; background:var(--accent); }
  .error { color:var(--red); font-size:12px; margin-top:8px; white-space:pre-wrap; }
  .banner { background:#1a2b3f; border:1px solid #2b4c73; color:#9cc7ff; padding:8px 12px;
            border-radius:6px; margin-bottom:14px; font-size:12px; }
  .spinner { display:inline-block; width:12px; height:12px; border:2px solid #ffffff44;
             border-top-color:#fff; border-radius:50%; animation:spin .7s linear infinite;
             vertical-align:-2px; margin-right:6px; }
  @keyframes spin { to { transform:rotate(360deg); } }
  code { background:#0d1117; border:1px solid var(--border); padding:1px 5px; border-radius:4px; font-size:11px; }
</style>
</head>
<body>
<header>
  <h1>WikiBench</h1>
  <nav>
    <button data-tab="run" class="active">Run</button>
    <button data-tab="leaderboard">Leaderboard</button>
    <button data-tab="runs">Runs</button>
  </nav>
</header>
<main>
  <div id="keybanner" class="banner" style="display:none"></div>

  <!-- ================= RUN TAB ================= -->
  <section id="tab-run" class="tab active">
    <div class="grid">
      <div class="card">
        <h2>Run an episode</h2>
        <label>Provider</label>
        <select id="provider">
          <option value="auto">auto (auto-detect)</option>
          <option value="openrouter">OpenRouter</option>
          <option value="ollama">Ollama (local)</option>
          <option value="openai">OpenAI</option>
          <option value="groq">Groq</option>
          <option value="openai-compatible">OpenAI-compatible</option>
        </select>

        <label>Model</label>
        <div class="combo" id="model-combo">
          <input id="model" autocomplete="off" placeholder="Search models..." />
          <div class="combo-list" id="model-list"></div>
        </div>
        <div class="hint" id="model-hint"></div>

        <label>Start article</label>
        <div class="row">
          <input id="start" placeholder="Title or Wikipedia URL" />
          <button class="ghost" id="random-start" type="button" title="Pick a random Wikipedia article">Random</button>
        </div>
        <div class="hint">Paste a link like https://en.wikipedia.org/wiki/Internet or type a title.</div>

        <label>Target article</label>
        <input id="target" value="Adolf Hitler" placeholder="Title or Wikipedia URL" />
        <div class="hint">Pre-filled from WIKIBENCH_TARGET (Adolf Hitler by default); edit to change the goal.</div>

        <details>
          <summary>Advanced options</summary>
          <div class="row">
            <div><label>Max steps</label><input id="max-steps" type="number" value="20" min="1" />
              <div class="hint" id="steps-hint">Enter a start and target article to compute the optimal path.</div>
            </div>
            <div><label>Max retries</label><input id="max-retries" type="number" value="2" min="0" /></div>
          </div>
          <div class="row">
            <div><label>Max BFS depth</label><input id="max-depth" type="number" value="6" min="1" max="10" /></div>
            <div><label>Seed (optional)</label><input id="seed" type="number" placeholder="none" /></div>
          </div>
          <div class="hint">The optimal path is computed automatically (cached) and enables full scoring.</div>
        </details>

        <button class="run primary" id="run-btn" type="button">Run episode</button>
        <div id="run-error" class="error"></div>
      </div>

      <div class="card result">
        <h2>Result</h2>
        <div id="result-body" class="muted">Configure a run and press "Run episode".</div>
      </div>
    </div>
  </section>

  <!-- ================= LEADERBOARD TAB ================= -->
  <section id="tab-leaderboard" class="tab">
    <div class="card">
      <h2>Leaderboard</h2>
      <div class="toolbar">
        <button class="ghost" id="refresh-lb" type="button">Refresh</button>
        <span class="muted" id="lb-count"></span>
      </div>
      <div id="lb-body" class="muted">Loading...</div>
    </div>
  </section>

  <!-- ================= RUNS TAB ================= -->
  <section id="tab-runs" class="tab">
    <div class="card">
      <h2>Recorded runs</h2>
      <div class="toolbar">
        <input id="q" type="search" placeholder="Filter by model, start, target..." />
        <button class="ghost" id="refresh-runs" type="button">Refresh</button>
      </div>
      <table>
        <thead><tr>
          <th>Model</th><th>Start</th><th>Target</th><th>Status</th>
          <th>Hops</th><th>Optimal</th><th>Source</th><th></th>
        </tr></thead>
        <tbody id="runs-body"></tbody>
      </table>
      <div id="runs-empty" class="muted" style="display:none; padding:24px; text-align:center;">
        No runs found in results/ yet.
      </div>
    </div>
  </section>
</main>

<script>
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
  });
}
function pct(v) { return ((v || 0) * 100).toFixed(1) + '%'; }

// ---- Tabs ----------------------------------------------------------------
document.querySelectorAll('nav button').forEach(function (btn) {
  btn.addEventListener('click', function () {
    document.querySelectorAll('nav button').forEach(function (b) { b.classList.remove('active'); });
    document.querySelectorAll('.tab').forEach(function (t) { t.classList.remove('active'); });
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'leaderboard') loadLeaderboard();
    if (btn.dataset.tab === 'runs') loadRuns();
  });
});

// ---- Config / key status -------------------------------------------------
fetch('/api/config').then(function (r) { return r.json(); }).then(function (cfg) {
  const banner = document.getElementById('keybanner');
  const missing = [];
  if (cfg.providers && cfg.providers.openrouter && !cfg.has_openrouter_key) {
    missing.push('OPENROUTER_API_KEY');
  }
  if (cfg.has_secrets_local === false && !cfg.has_openrouter_key) {
    banner.style.display = 'block';
    banner.innerHTML = 'Tip: add <code>OPENROUTER_API_KEY=...</code> to <code>secrets.local</code> ' +
      'in the repo root (or export it) and reload to benchmark OpenRouter models.';
  }
  if (cfg.default_provider) {
    document.getElementById('provider').value = cfg.default_provider;
  }
  document.getElementById('target').value = cfg.default_target || 'Adolf Hitler';
  RUN_TOKEN = cfg.csrf_token || '';
  loadModels();
  refreshOptimal();
});

// ---- Provider / searchable model combo -----------------------------------
const providerEl = document.getElementById('provider');
const modelEl = document.getElementById('model');
const listEl = document.getElementById('model-list');
const hintEl = document.getElementById('model-hint');
let MODELS = [];
let RUN_TOKEN = '';

function renderModelList(filter) {
  const q = (filter || '').trim().toLowerCase();
  const matches = MODELS.filter(function (m) {
    return !q || m.id.toLowerCase().indexOf(q) >= 0 ||
           (m.name || '').toLowerCase().indexOf(q) >= 0;
  });
  if (!MODELS.length) {
    listEl.innerHTML = '<div class="combo-empty">No models loaded.</div>';
  } else if (!matches.length) {
    listEl.innerHTML = '<div class="combo-empty">No models match your search.</div>';
  } else {
    listEl.innerHTML = matches.slice(0, 200).map(function (m) {
      const meta = [];
      if (m.name && m.name !== m.id) meta.push(m.name);
      if (m.context) meta.push(m.context.toLocaleString() + ' ctx');
      return '<div class="combo-item" data-id="' + esc(m.id) + '">' +
        esc(m.id) + (meta.length ? '<div class="meta">' + esc(meta.join(' · ')) + '</div>' : '') +
        '</div>';
    }).join('') + (matches.length > 200
      ? '<div class="combo-empty">Showing first 200 of ' + matches.length + ' — keep typing to narrow.</div>'
      : '');
  }
  listEl.classList.add('show');
}

listEl.addEventListener('mousedown', function (ev) {
  const item = ev.target.closest('.combo-item');
  if (!item) return;
  ev.preventDefault();
  modelEl.value = item.dataset.id;
  listEl.classList.remove('show');
});

modelEl.addEventListener('focus', function () { renderModelList(modelEl.value); });
modelEl.addEventListener('input', function () { renderModelList(modelEl.value); });
modelEl.addEventListener('blur', function () {
  setTimeout(function () { listEl.classList.remove('show'); }, 120);
});

let modelRequestSeq = 0;
function loadModels() {
  const provider = providerEl.value;
  const reqId = ++modelRequestSeq;
  hintEl.textContent = 'Loading models...';
  fetch('/api/models?provider=' + encodeURIComponent(provider)).then(function (r) { return r.json(); })
    .then(function (data) {
      if (reqId !== modelRequestSeq || providerEl.value !== provider) return;
      MODELS = data.models || [];
      if (data.error) {
        hintEl.textContent = data.error;
      } else {
        hintEl.textContent = MODELS.length + ' models available — type to filter.';
      }
      if (document.activeElement === modelEl) renderModelList(modelEl.value);
    }).catch(function (e) {
      if (reqId !== modelRequestSeq || providerEl.value !== provider) return;
      hintEl.textContent = 'Could not load models: ' + e;
    });
}
providerEl.addEventListener('change', function () {
  modelEl.value = '';
  loadModels();
});

// ---- Optimal path / minimum max steps ------------------------------------
let optimalSeq = 0;
let maxStepsEdited = false;
function clampMaxDepth(value) {
  const n = parseInt(value || '6', 10);
  if (!isFinite(n)) return 6;
  return Math.max(1, Math.min(10, n));
}
function refreshOptimal() {
  const start = document.getElementById('start').value.trim();
  const target = document.getElementById('target').value.trim();
  const maxDepth = clampMaxDepth(document.getElementById('max-depth').value);
  const stepsEl = document.getElementById('max-steps');
  const hint = document.getElementById('steps-hint');
  const reqId = ++optimalSeq;
  if (!start || !target) {
    stepsEl.min = 1;
    hint.textContent = 'Enter a start and target article to compute the optimal path.';
    hint.style.color = 'var(--muted)';
    return Promise.resolve(null);
  }
  hint.textContent = 'Computing optimal path (BFS)...';
  hint.style.color = 'var(--muted)';
  const url = '/api/optimal?start=' + encodeURIComponent(start) +
              '&target=' + encodeURIComponent(target) +
              '&max_depth=' + encodeURIComponent(maxDepth);
  return fetch(url, {
    headers: {'X-WikiBench-Token': RUN_TOKEN}
  }).then(function (r) {
    return r.json().then(function (d) { return {ok: r.ok, data: d}; });
  }).then(function (res) {
    if (reqId !== optimalSeq) return null;
    if (!res.ok || res.data.error) {
      stepsEl.min = 1;
      if (!maxStepsEdited) stepsEl.value = 20;
      hint.textContent = 'Could not compute optimal path: ' + (res.data.error || 'unknown error');
      hint.style.color = 'var(--red)';
      return null;
    }
    const data = res.data;
    if (data.optimal_hops == null) {
      stepsEl.min = 1;
      if (!maxStepsEdited) stepsEl.value = 20;
      const reason = data.reason || 'no_path';
      let why;
      if (reason === 'page_limit') {
        why = 'Optimal-path search stopped at the Wikipedia page-work limit — no minimum enforced; retry or narrow the task.';
      } else if (reason === 'time_limit') {
        why = 'Optimal-path search stopped at the time limit — no minimum enforced; retry or narrow the task.';
      } else if (reason === 'fetch_failure') {
        why = 'Optimal-path search stopped because a Wikipedia page could not be fetched — no minimum enforced; retry.';
      } else if (reason === 'depth_limit') {
        why = 'No path found within BFS depth ' + maxDepth +
          ' — no minimum enforced (raise Max BFS depth to compute one).';
      } else {
        why = 'No path found within BFS depth ' + maxDepth + ' — no minimum enforced.';
      }
      hint.textContent = why;
      hint.style.color = reason === 'fetch_failure' ? 'var(--red)' : 'var(--muted)';
      return data;
    }
    const minSteps = Math.max(1, data.optimal_hops);
    const budget = Math.max(1, Math.ceil(data.optimal_hops * 1.5));
    stepsEl.min = minSteps;
    if (!maxStepsEdited) {
      stepsEl.value = budget;
    } else if (!stepsEl.value || parseInt(stepsEl.value, 10) < minSteps) {
      stepsEl.value = minSteps;
    }
    hint.textContent = 'Optimal path: ' + data.optimal_hops + ' hop' +
      (data.optimal_hops === 1 ? '' : 's') +
      (data.elapsed_sec != null ? ' (' + data.elapsed_sec + 's)' : '') +
      ' — default budget ' + budget + ' steps (50% extra); minimum ' + minSteps + '.';
    hint.style.color = 'var(--muted)';
    return data;
  }).catch(function (e) {
    if (reqId !== optimalSeq) return null;
    stepsEl.min = 1;
    if (!maxStepsEdited) stepsEl.value = 20;
    hint.textContent = 'Could not compute optimal path: ' + (e.message || e);
    hint.style.color = 'var(--red)';
    return null;
  });
}

document.getElementById('start').addEventListener('change', refreshOptimal);
document.getElementById('target').addEventListener('change', refreshOptimal);
document.getElementById('max-depth').addEventListener('change', refreshOptimal);
document.getElementById('max-steps').addEventListener('input', function () {
  maxStepsEdited = true;
});
document.getElementById('max-steps').addEventListener('change', function () {
  const min = parseInt(this.min || '1', 10);
  if (!this.value || parseInt(this.value, 10) < min) this.value = min;
});

// ---- Random start --------------------------------------------------------
document.getElementById('random-start').addEventListener('click', function () {
  const btn = this;
  btn.disabled = true; btn.textContent = '...';
  fetch('/api/random_article').then(function (r) { return r.json(); }).then(function (data) {
    if (data.title) {
      document.getElementById('start').value = data.title;
      refreshOptimal();
    } else {
      alert(data.error || 'Failed to get random article');
    }
  }).finally(function () { btn.disabled = false; btn.textContent = 'Random'; });
});

// ---- Run episode ---------------------------------------------------------
const runBtn = document.getElementById('run-btn');
runBtn.addEventListener('click', function () {
  const errEl = document.getElementById('run-error');
  errEl.textContent = '';
  const start = document.getElementById('start').value.trim();
  const target = document.getElementById('target').value.trim();
  if (!start || !target) {
    errEl.textContent = 'Please enter both a start and a target article.';
    return;
  }
  // Capture every setting before waiting on the optimal-path search so edits
  // made while that request is in flight cannot change this run.
  const settings = {
    provider: providerEl.value,
    model: modelEl.value.trim(),
    start: start,
    target: target,
    max_retries: parseInt(document.getElementById('max-retries').value || '2', 10),
    max_depth: clampMaxDepth(document.getElementById('max-depth').value),
    seed: document.getElementById('seed').value.trim(),
    stepsEdited: maxStepsEdited,
    stepsValue: document.getElementById('max-steps').value
  };
  runBtn.disabled = true;
  runBtn.innerHTML = '<span class="spinner"></span>Computing optimal path...';
  document.getElementById('result-body').innerHTML = '<span class="muted">Working...</span>';
  refreshOptimal().then(function () {
    runBtn.innerHTML = '<span class="spinner"></span>Running episode...';
    const payload = {
      provider: settings.provider,
      model: settings.model,
      start: settings.start,
      target: settings.target,
      max_retries: settings.max_retries,
      max_depth: settings.max_depth,
      seed: settings.seed
    };
    if (settings.stepsEdited) {
      const minSteps = parseInt(document.getElementById('max-steps').min || '1', 10) || 1;
      let maxSteps = parseInt(settings.stepsValue || '1', 10);
      if (!isFinite(maxSteps) || maxSteps < minSteps) maxSteps = minSteps;
      payload.max_steps = maxSteps;
    }
    fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-WikiBench-Token': RUN_TOKEN},
      body: JSON.stringify(payload)
    }).then(function (r) { return r.json().then(function (d) { return {ok: r.ok, data: d}; }); })
    .then(function (res) {
      if (!res.ok) throw new Error(res.data.error || 'Run failed');
      renderResult(res.data);
    })
    .catch(function (e) {
      errEl.textContent = e.message || String(e);
      document.getElementById('result-body').innerHTML = '<span class="muted">No result.</span>';
    })
      .finally(function () {
        runBtn.disabled = false;
        runBtn.textContent = 'Run episode';
      });
  });
});

function renderResult(data) {
  const s = data.summary || {};
  const sc = data.scores || {};
  const axes = sc.axes || {};
  const ok = !!s.reached_target;
  let html = '';
  html += '<div class="kv"><span>Status</span><span><span class="pill ' + (ok ? 'ok' : 'fail') + '">' +
          esc(s.status || (ok ? 'success' : 'failed')) + '</span></span></div>';
  html += '<div class="kv"><span>Provider / model</span><span>' +
          esc((s.provider || '') + ':' + (s.model || '')) + '</span></div>';
  html += '<div class="kv"><span>Path</span><span>' +
          esc(String(s.start || '').replace(/_/g,' ')) + ' → ' +
          esc(String(s.target || '').replace(/_/g,' ')) + '</span></div>';
  html += '<div class="kv"><span>Hops</span><span>' + (s.hops == null ? '-' : s.hops) +
          (sc.optimal_hops != null ? ' (optimal ' + sc.optimal_hops + ')' : '') + '</span></div>';
  if (s.elapsed_sec != null) {
    html += '<div class="kv"><span>Elapsed</span><span>' + Number(s.elapsed_sec).toFixed(1) + 's</span></div>';
  }
  html += '<div class="kv"><span>Visited pages</span><span>' +
          esc((s.visited || []).map(function (p) { return String(p).replace(/_/g,' '); }).join(' → ')) +
          '</span></div>';
  if (Object.keys(axes).length) {
    html += '<h2 style="margin-top:18px;">Scores</h2><table><thead><tr>' +
            '<th>Axis</th><th>Value</th><th>Details</th></tr></thead><tbody>';
    const labels = {completion:'Completion', hop_efficiency:'Hop efficiency',
      path_precision:'On optimal path', optimal_coverage:'Optimal path covered',
      progress:'Progress', compliance:'Valid choices'};
    Object.keys(axes).forEach(function (k) {
      if (axes[k] == null) return;
      let detail = '';
      if (k === 'hop_efficiency' && sc.hop_detail) {
        detail = 'took ' + sc.hop_detail.model_hops + ', optimal ' + sc.hop_detail.optimal_hops;
      } else if (k === 'path_precision' && sc.precision_detail) {
        detail = sc.precision_detail.on_optimal_path + ' of ' + sc.precision_detail.visited_pages + ' pages';
      } else if (k === 'optimal_coverage' && sc.coverage_detail) {
        detail = sc.coverage_detail.visited_optimal_intermediate + ' of ' +
                 sc.coverage_detail.optimal_intermediate_pages + ' required pages';
      } else if (k === 'compliance' && sc.compliance_detail && sc.compliance_detail.total_attempts) {
        detail = sc.compliance_detail.valid_moves + ' of ' + sc.compliance_detail.total_attempts + ' attempts';
      }
      html += '<tr><td>' + esc(labels[k] || k) + '</td><td>' +
              ((axes[k] * 100).toFixed(1) + '%') + '</td><td class="muted">' + esc(detail) + '</td></tr>';
    });
    html += '</tbody></table>';
    html += '<div class="kv" style="margin-top:10px;"><span>Overall score</span><span><b>' +
            ((sc.overall || 0) * 100).toFixed(1) + ' / 100</b></span></div>';
  }
  html += '<p style="margin-top:16px;"><a class="action" target="_blank" rel="noopener" href="' +
          esc(data.viz_url) + '">Open path visualization &rarr;</a></p>';
  html += '<div class="hint">Saved to <code>' + esc(data.file) + '</code></div>';
  document.getElementById('result-body').innerHTML = html;
}

// ---- Runs tab ------------------------------------------------------------
let RUNS = [];
function renderRuns() {
  const q = document.getElementById('q').value.trim().toLowerCase();
  const list = RUNS.filter(function (r) {
    const hay = [r.model, r.provider, r.start, r.target, r.file].join(' ').toLowerCase();
    return !q || hay.indexOf(q) >= 0;
  });
  document.getElementById('runs-body').innerHTML = list.map(function (r) {
    const status = r.success ? '<span class="pill ok">success</span>'
                             : '<span class="pill fail">' + esc(r.status) + '</span>';
    const url = '/viz?file=' + encodeURIComponent(r.file) + '&run=' + r.run + '&depth=1';
    return '<tr>' +
      '<td>' + esc(r.provider + ':' + r.model) + '</td>' +
      '<td>' + esc(String(r.start).replace(/_/g,' ')) + '</td>' +
      '<td>' + esc(String(r.target).replace(/_/g,' ')) + '</td>' +
      '<td>' + status + '</td>' +
      '<td>' + (r.hops == null ? '-' : r.hops) + '</td>' +
      '<td>' + (r.optimal_hops == null ? '-' : r.optimal_hops) + '</td>' +
      '<td class="muted">' + esc(r.file) + '</td>' +
      '<td><a class="action" target="_blank" rel="noopener" href="' + url + '">Visualize &rarr;</a></td>' +
      '</tr>';
  }).join('');
  document.getElementById('runs-empty').style.display = list.length ? 'none' : 'block';
}
function loadRuns() {
  fetch('/api/runs').then(function (r) { return r.json(); }).then(function (data) {
    RUNS = data; renderRuns();
  });
}
document.getElementById('q').addEventListener('input', renderRuns);
document.getElementById('refresh-runs').addEventListener('click', loadRuns);

// ---- Leaderboard tab -----------------------------------------------------
function loadLeaderboard() {
  document.getElementById('lb-body').textContent = 'Loading...';
  fetch('/api/leaderboard').then(function (r) { return r.json(); }).then(function (lb) {
    const rows = lb.leaderboard || [];
    document.getElementById('lb-count').textContent = rows.length + ' models';
    if (!rows.length) {
      document.getElementById('lb-body').innerHTML = '<span class="muted">No scored runs yet.</span>';
      return;
    }
    const axes = ['completion','hop_efficiency','path_precision','optimal_coverage','progress','compliance'];
    let html = '<table><thead><tr><th>Model</th><th>Runs</th><th>Success</th><th>Overall</th>' +
      axes.map(function (a) { return '<th>' + a.replace(/_/g,' ') + '</th>'; }).join('') +
      '<th>Avg hops</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      const score = Math.round((r.avg_overall || 0) * 100);
      html += '<tr><td>' + esc(r.model_key) + '</td><td>' + r.runs + '</td>' +
        '<td>' + (r.success_rate * 100).toFixed(0) + '%</td>' +
        '<td><span class="scorebar"><i style="width:' + score + '%"></i></span>' +
        (r.avg_overall * 100).toFixed(1) + '</td>' +
        axes.map(function (a) {
          return '<td>' + (((r['avg_' + a]) || 0) * 100).toFixed(0) + '%</td>';
        }).join('') +
        '<td>' + (r.avg_hops || 0).toFixed(1) + '</td></tr>';
    });
    html += '</tbody></table>';
    document.getElementById('lb-body').innerHTML = html;
  }).catch(function (e) {
    document.getElementById('lb-body').innerHTML = '<span class="error">' + esc(e) + '</span>';
  });
}
document.getElementById('refresh-lb').addEventListener('click', loadLeaderboard);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "WikiBenchUI/0.2"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} {fmt % args}")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: Any) -> None:
        self._send(status, "application/json; charset=utf-8",
                   json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8"))
            return

        if path == "/api/config":
            providers = detect_providers()
            has_or = bool(os.getenv("OPENROUTER_API_KEY"))
            default_provider = "openrouter" if has_or else ("ollama" if providers.get("ollama") else "auto")
            default_target = (os.getenv("WIKIBENCH_TARGET") or "").strip() or DEFAULT_TARGET
            self._json(200, {
                "providers": providers,
                "has_openrouter_key": has_or,
                "has_secrets_local": any(
                    (SCRIPT_DIR / n).exists() for n in ("secrets.local", ".secrets.local")
                ),
                "default_provider": default_provider,
                "default_target": default_target,
                "csrf_token": _RUN_TOKEN,
            })
            return

        if path == "/api/models":
            provider = (query.get("provider") or ["openrouter"])[0]
            refresh = (query.get("refresh") or ["0"])[0] == "1"
            self._json(200, models_for_provider(provider, refresh=refresh))
            return

        if path == "/api/optimal":
            token = self.headers.get("X-WikiBench-Token") or ""
            if not token or not secrets.compare_digest(token, _RUN_TOKEN):
                self._json(403, {"error": "Missing or invalid request token"})
                return
            start = normalize_wiki_input((query.get("start") or [""])[0])
            target = normalize_wiki_input((query.get("target") or [""])[0])
            if not start or not target:
                self._json(400, {"error": "start and target are required"})
                return
            max_depth = clamp_max_depth((query.get("max_depth") or [str(DEFAULT_BFS_DEPTH)])[0])
            try:
                res = optimal_for(start, target, max_depth)
            except Exception as e:
                self._json(500, {"error": str(e)})
                return
            res["optimal_hops"] = res.get("hops")
            self._json(200, res)
            return

        if path == "/api/random_article":
            try:
                self._json(200, {"title": random_article()})
            except Exception as e:
                self._json(500, {"error": str(e)})
            return

        if path == "/api/runs":
            self._json(200, scan_runs())
            return

        if path == "/api/leaderboard":
            try:
                self._json(200, leaderboard_data())
            except Exception as e:
                self._json(500, {"error": str(e), "leaderboard": []})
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
                html = render_html_string(G, run)
                self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
            except Exception as e:
                self._send(500, "text/plain; charset=utf-8",
                           f"Error rendering visualization: {e}".encode("utf-8"))
            return

        self._send(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return

        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._send(415, "text/plain; charset=utf-8", b"Content-Type must be application/json")
            return

        token = self.headers.get("X-WikiBench-Token") or ""
        if not token or not secrets.compare_digest(token, _RUN_TOKEN):
            self._send(403, "text/plain; charset=utf-8", b"Missing or invalid request token")
            return

        origin = self.headers.get("Origin")
        if origin:
            host = self.headers.get("Host") or ""
            allowed_origins = {f"http://{host}", f"https://{host}"}
            if origin not in allowed_origins:
                self._send(403, "text/plain; charset=utf-8", b"Cross-origin run requests are not allowed")
                return

        try:
            payload = self._read_json()
            result = run_episode(payload)
            self._json(200, result)
        except (BackendError, ValueError) as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            self._json(500, {"error": str(e)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local WikiBench browser, runner, and path visualizer.")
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
