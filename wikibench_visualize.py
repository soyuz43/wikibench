#!/usr/bin/env python3
"""
WikiBench Path Visualizer
-------------------------
Render the Wikipedia link "web" around a benchmark run so you can see how a
model navigated compared to the optimal path.

Visual conventions:
  blue    optimal (ground-truth) path
  red     the model's actual path
  purple  pages shared by both paths
  grey    surrounding link neighbourhood (the "web")

Outputs:
  - a self-contained interactive HTML file (pan / zoom / drag / hover) that
    needs no network access and no external JS libraries
  - a static PNG rendered with networkx + matplotlib

Examples:
  ./wikibench_visualize.py results/20260101-120000_llama3_Wiki_to_Hypertext.json
  ./wikibench_visualize.py --batch results/batch_...json --run 0 --depth 2
  ./wikibench_visualize.py <result file> --format png --out path.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import networkx as nx  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = SCRIPT_DIR / "results"

# Node roles -> display colors
COLORS = {
    "start": "#1b5e20",
    "target": "#b71c1c",
    "optimal": "#1f6feb",
    "agent": "#d1242f",
    "both": "#8250df",
    "neighbor": "#9aa0a6",
}


# ---------------------------------------------------------------------------
# Loading runs
# ---------------------------------------------------------------------------

def _load_payload(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() in (".yaml", ".yml"):
            return yaml.safe_load(f)
        return json.load(f)


def list_runs(path: Path) -> List[Dict[str, Any]]:
    """Return a list of runs described by a result file (single or batch)."""
    data = _load_payload(path)
    if not isinstance(data, dict):
        return []
    if isinstance(data.get("runs"), list):
        runs = []
        for i, run in enumerate(data["runs"]):
            summary = run.get("summary") or {}
            runs.append({
                "index": i,
                "label": (
                    f"[{i}] {summary.get('start', '?')} -> {summary.get('target', '?')} "
                    f"({summary.get('status', 'unknown')})"
                ),
            })
        return runs
    summary = data.get("summary") or {}
    return [{
        "index": 0,
        "label": (
            f"[0] {summary.get('start', '?')} -> {summary.get('target', '?')} "
            f"({summary.get('status', 'unknown')})"
        ),
    }]


def load_run(path: Path, run_index: int = 0) -> Dict[str, Any]:
    """Load a single run (from a single-run file or a batch file)."""
    data = _load_payload(path)
    if not isinstance(data, dict):
        raise ValueError(f"Unrecognized result file: {path}")

    meta = data.get("meta") or {}

    if isinstance(data.get("runs"), list):
        runs = data["runs"]
        if not runs:
            raise ValueError(f"Batch file contains no runs: {path}")
        if run_index < 0 or run_index >= len(runs):
            raise IndexError(
                f"Run index {run_index} out of range (batch has {len(runs)} runs)"
            )
        run = runs[run_index]
        summary = run.get("summary") or {}
        trace = run.get("trace")
        optimal = run.get("optimal") or run.get("comparison")
        scores = run.get("scores")
    else:
        summary = data.get("summary") or {}
        trace = data.get("trace")
        optimal = data.get("comparison") or data.get("optimal")
        scores = None

    agent_path = list(summary.get("visited") or [])
    optimal_path = list((optimal or {}).get("path") or [])

    return {
        "source_file": str(path),
        "is_batch": isinstance(data.get("runs"), list),
        "run_index": run_index,
        "meta": meta,
        "summary": summary,
        "trace": trace,
        "optimal": optimal,
        "scores": scores,
        "agent_path": agent_path,
        "optimal_path": optimal_path,
        "model": summary.get("model") or meta.get("model") or "unknown",
        "provider": summary.get("provider") or meta.get("provider") or "unknown",
        "start": summary.get("start"),
        "target": summary.get("target"),
        "status": summary.get("status"),
    }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _classify_node(
    title: str,
    agent_path: List[str],
    optimal_path: List[str],
    start: Optional[str],
    target: Optional[str],
) -> str:
    a = _norm(title) in {_norm(x) for x in agent_path}
    o = _norm(title) in {_norm(x) for x in optimal_path}
    if start and _norm(title) == _norm(start) and not (a or o):
        return "start"
    if target and _norm(title) == _norm(target) and not (a or o):
        return "target"
    if a and o:
        return "both"
    if o:
        return "optimal"
    if a:
        return "agent"
    return "neighbor"


def _norm(title: str) -> str:
    return (title or "").strip().replace("_", " ").lower()


async def _fetch_wiki_links(session, api_url: str, title: str) -> List[str]:
    """Fetch article namespaces-0 links via the Wikipedia API."""
    params = {
        "action": "parse",
        "page": title,
        "prop": "links",
        "format": "json",
        "redirects": 1,
    }
    async with session.get(api_url, params=params) as resp:
        if resp.status != 200:
            return []
        data = await resp.json(content_type=None)
    parse = data.get("parse") or {}
    out: List[str] = []
    for item in parse.get("links") or []:
        if item.get("ns") != 0:
            continue
        t = (item.get("*") or "").replace(" ", "_")
        if t and t not in out:
            out.append(t)
    return out


async def build_graph(
    agent_path: List[str],
    optimal_path: List[str],
    start: Optional[str] = None,
    target: Optional[str] = None,
    depth: int = 1,
    max_nodes: int = 400,
    max_links_per_node: int = 60,
) -> nx.DiGraph:
    """
    Build the link neighbourhood around the two paths.

    Nodes are Wikipedia article titles; an edge A -> B means B is a visible
    in-body link on A. Path nodes are always included; surrounding nodes are
    added breadth-first up to `depth` hops away.
    """
    G = nx.DiGraph()

    path_nodes: List[str] = []
    for title in list(agent_path) + list(optimal_path):
        if title and title not in path_nodes:
            path_nodes.append(title)

    for title in path_nodes:
        G.add_node(title)

    agent_set = {_norm(x) for x in agent_path}
    optimal_set = {_norm(x) for x in optimal_path}

    # Always include the recorded path edges themselves, even if Wikipedia's
    # fetched link list is truncated or a page fetch failed.
    for path in (agent_path, optimal_path):
        for u, v in zip(path, path[1:]):
            if not u or not v:
                continue
            if u not in G:
                G.add_node(u)
            if v not in G and G.number_of_nodes() < max_nodes:
                G.add_node(v)
            if v in G:
                G.add_edge(u, v)

    # Breadth-first expansion from the path nodes.
    frontier = list(path_nodes)
    visited = set(path_nodes)
    links_cache: Dict[str, List[str]] = {}

    import aiohttp

    api_url = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": "WikiBenchBot/0.3 (+https://github.com/soyuz43/wikibench)"}
    connector = aiohttp.TCPConnector(limit=8)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(
        headers=headers, connector=connector, timeout=timeout
    ) as session:
        for level in range(max(1, depth)):
            new_frontier: List[str] = []
            for node in frontier:
                if len(visited) >= max_nodes:
                    break
                try:
                    links = await _fetch_wiki_links(session, api_url, node)
                except Exception:
                    links = []
                links_cache[node] = links
                for link in links[:max_links_per_node]:
                    if link not in G:
                        # Respect the node budget for *new* surrounding nodes,
                        # while still allowing edges between existing nodes.
                        if G.number_of_nodes() >= max_nodes:
                            continue
                        G.add_node(link)
                    G.add_edge(node, link)
                    if link not in visited:
                        visited.add(link)
                        new_frontier.append(link)
            frontier = new_frontier
            if not frontier or len(visited) >= max_nodes:
                break

    # Mark roles.
    for node in G.nodes():
        role = _classify_node(node, agent_path, optimal_path, start, target)
        G.nodes[node]["role"] = role
        G.nodes[node]["on_agent"] = _norm(node) in agent_set
        G.nodes[node]["on_optimal"] = _norm(node) in optimal_set

    # Collapse parallel edges between the same pair (keep direction info).
    simple = nx.DiGraph()
    simple.add_nodes_from(G.nodes(data=True))
    for u, v, data in G.edges(data=True):
        simple.add_edge(u, v, **data)
    simple.graph["links_cache"] = links_cache
    return simple


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

def _norm_pair(u: str, v: str) -> Tuple[str, str]:
    return (_norm(u), _norm(v))


def _path_pairs(path: List[str]) -> set:
    return {
        _norm_pair(u, v)
        for u, v in zip(path, path[1:])
        if u and v
    }


def _edge_kind(u: str, v: str, agent_pairs: set, optimal_pairs: set) -> str:
    pair = _norm_pair(u, v)
    in_a = pair in agent_pairs
    in_o = pair in optimal_pairs
    if in_a and in_o:
        return "both"
    if in_a:
        return "agent"
    if in_o:
        return "optimal"
    return "neighbor"


def _payload_for_html(G: nx.DiGraph, run: Dict[str, Any]) -> Dict[str, Any]:
    agent_pairs = _path_pairs(run.get("agent_path") or [])
    optimal_pairs = _path_pairs(run.get("optimal_path") or [])
    nodes = []
    for n, d in G.nodes(data=True):
        nodes.append({
            "id": n,
            "label": n.replace("_", " "),
            "role": d.get("role", "neighbor"),
            "on_agent": bool(d.get("on_agent")),
            "on_optimal": bool(d.get("on_optimal")),
            "url": "https://en.wikipedia.org/wiki/"
                   + urllib.parse.quote(n.replace(" ", "_"), safe=""),
        })
    edges = []
    seen = set()
    for u, v in G.edges():
        key = (u, v)
        if key in seen:
            continue
        seen.add(key)
        edges.append({
            "source": u,
            "target": v,
            "kind": _edge_kind(u, v, agent_pairs, optimal_pairs),
        })
    return {
        "nodes": nodes,
        "edges": edges,
        "colors": COLORS,
        "meta": {
            "model": run.get("model"),
            "provider": run.get("provider"),
            "start": run.get("start"),
            "target": run.get("target"),
            "status": run.get("status"),
            "agent_path": run.get("agent_path"),
            "optimal_path": run.get("optimal_path"),
            "source_file": run.get("source_file"),
        },
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>WikiBench path web</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    background: var(--bg); color: var(--text);
    font: 13px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    display: flex; overflow: hidden;
  }
  #stage { flex: 1 1 auto; position: relative; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  canvas.dragging { cursor: grabbing; }
  #tip {
    position: absolute; pointer-events: none; opacity: 0; transition: opacity .1s;
    background: rgba(22,27,34,.97); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 10px; max-width: 340px; z-index: 20; box-shadow: 0 6px 22px rgba(0,0,0,.55);
  }
  #tip b { color: #fff; }
  #tip .role { color: var(--muted); font-size: 11px; }
  #panel {
    width: 330px; flex: 0 0 330px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 16px; overflow-y: auto;
  }
  h1 { font-size: 15px; margin: 0 0 4px; letter-spacing: .2px; }
  h2 { font-size: 11px; text-transform: uppercase; letter-spacing: .8px; color: var(--muted);
       margin: 20px 0 8px; border-bottom: 1px solid var(--border); padding-bottom: 5px; }
  .kv { display: flex; justify-content: space-between; gap: 10px; padding: 2px 0; }
  .kv span:first-child { color: var(--muted); }
  .kv span:last-child { text-align: right; word-break: break-word; }
  .legend { display: flex; align-items: center; gap: 8px; padding: 3px 0; }
  .swatch { width: 11px; height: 11px; border-radius: 50%; flex: 0 0 auto; }
  .pathline { color: var(--muted); }
  .pathline b { color: var(--text); font-weight: 500; }
  .arrows { color: var(--muted); padding: 0 0 2px 2px; }
  .hint { color: var(--muted); font-size: 11px; margin-top: 6px; }
  input[type=search], button {
    background: #0d1117; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font: inherit; width: 100%;
  }
  button { cursor: pointer; width: auto; margin-top: 8px; padding: 6px 12px; }
  button:hover { border-color: #58a6ff; }
  .row { display: flex; gap: 6px; }
  .row button { flex: 1; }
</style>
</head>
<body>
<div id="stage">
  <canvas id="cv"></canvas>
  <div id="tip"></div>
</div>
<div id="panel">
  <h1>WikiBench path web</h1>
  <div class="hint" id="subtitle"></div>

  <h2>Run</h2>
  <div class="kv"><span>Model</span><span id="m-model"></span></div>
  <div class="kv"><span>Provider</span><span id="m-provider"></span></div>
  <div class="kv"><span>Status</span><span id="m-status"></span></div>
  <div class="kv"><span>Start</span><span id="m-start"></span></div>
  <div class="kv"><span>Target</span><span id="m-target"></span></div>

  <h2>Legend</h2>
  <div class="legend"><i class="swatch" style="background:#1f6feb"></i> optimal path</div>
  <div class="legend"><i class="swatch" style="background:#d1242f"></i> model path</div>
  <div class="legend"><i class="swatch" style="background:#8250df"></i> shared by both</div>
  <div class="legend"><i class="swatch" style="background:#9aa0a6"></i> surrounding links</div>
  <div class="legend"><i class="swatch" style="background:#1b5e20"></i> start</div>
  <div class="legend"><i class="swatch" style="background:#b71c1c"></i> target</div>

  <h2>Optimal path</h2>
  <div class="pathline" id="p-optimal"></div>
  <h2>Model path</h2>
  <div class="pathline" id="p-agent"></div>

  <h2>Find a page</h2>
  <input type="search" id="search" placeholder="article title..." />
  <div class="row">
    <button id="focus">Focus</button>
    <button id="reset">Reset view</button>
  </div>
  <div class="hint">Drag nodes to rearrange · scroll to zoom · drag background to pan ·
    click a node to open Wikipedia.</div>
</div>

<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById('payload').textContent);
  const COLORS = DATA.colors;
  const META = DATA.meta;
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }

  document.getElementById('m-model').textContent = META.model || '-';
  document.getElementById('m-provider').textContent = META.provider || '-';
  document.getElementById('m-status').textContent = META.status || '-';
  document.getElementById('m-start').textContent = (META.start || '-').replace(/_/g,' ');
  document.getElementById('m-target').textContent = (META.target || '-').replace(/_/g,' ');
  document.getElementById('subtitle').textContent =
    (META.source_file || '') + ' — ' + DATA.nodes.length + ' pages, ' + DATA.edges.length + ' links';

  function pathHtml(path) {
    if (!path || !path.length) return '<span class="pathline">not available</span>';
    return path.map(function (p, i) {
      return (i ? ' <span class="arrows">&#8594;</span> ' : '') +
             '<b>' + esc(String(p).replace(/_/g,' ')) + '</b>';
    }).join('');
  }
  document.getElementById('p-optimal').innerHTML = pathHtml(META.optimal_path);
  document.getElementById('p-agent').innerHTML = pathHtml(META.agent_path);

  // ---- Graph data -------------------------------------------------------
  const nodes = DATA.nodes.map(function (n, i) {
    return {
      id: n.id, label: n.label, role: n.role, url: n.url,
      on_agent: n.on_agent, on_optimal: n.on_optimal,
      x: 0, y: 0, vx: 0, vy: 0, idx: i, pinned: false
    };
  });
  const byId = {};
  nodes.forEach(function (n) { byId[n.id] = n; });
  const edges = DATA.edges.map(function (e) {
    return { s: byId[e.source], t: byId[e.target], kind: e.kind || 'neighbor' };
  }).filter(function (e) { return e.s && e.t; });

  // Seed positions: paths laid out along a gentle arc, neighbours scattered.
  const pathOrder = {};
  let pi = 0;
  (META.optimal_path || []).concat(META.agent_path || []).forEach(function (p) {
    if (!(p in pathOrder)) { pathOrder[p] = pi++; }
  });
  const W = 1200, H = 800;
  nodes.forEach(function (n, i) {
    if (n.id in pathOrder) {
      const k = pathOrder[n.id];
      const ang = (k / Math.max(1, pi)) * Math.PI * 1.6 - Math.PI * 0.8;
      n.x = W / 2 + Math.cos(ang) * 300;
      n.y = H / 2 + Math.sin(ang) * 220;
    } else {
      const ang = i * 2.399963;   // golden angle
      const rad = 180 + (i % 17) * 26;
      n.x = W / 2 + Math.cos(ang) * rad;
      n.y = H / 2 + Math.sin(ang) * rad * 0.75;
    }
  });

  // ---- Force simulation -------------------------------------------------
  const REPULSION = 5200, SPRING = 0.035, DAMPING = 0.86, CENTER = 0.006;
  let alpha = 1;

  function tick() {
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        let dx = b.x - a.x, dy = b.y - a.y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 1) { d2 = 1; dx = (Math.random() - 0.5); dy = (Math.random() - 0.5); }
        if (d2 > 400000) continue;
        const d = Math.sqrt(d2);
        const f = REPULSION / d2;
        const fx = (dx / d) * f, fy = (dy / d) * f;
        a.vx -= fx; a.vy -= fy; b.vx += fx; b.vy += fy;
      }
    }
    edges.forEach(function (e) {
      const dx = e.t.x - e.s.x, dy = e.t.y - e.s.y;
      const d = Math.max(1, Math.hypot(dx, dy));
      const f = (d - 120) * SPRING;
      const fx = (dx / d) * f, fy = (dy / d) * f;
      e.s.vx += fx; e.s.vy += fy; e.t.vx -= fx; e.t.vy -= fy;
    });
    nodes.forEach(function (n) {
      if (n.pinned) { n.vx = n.vy = 0; return; }
      n.vx += (W / 2 - n.x) * CENTER;
      n.vy += (H / 2 - n.y) * CENTER;
      n.vx *= DAMPING; n.vy *= DAMPING;
      n.x += n.vx * alpha; n.y += n.vy * alpha;
    });
    alpha *= 0.994;
  }

  // ---- Canvas rendering -------------------------------------------------
  const cv = document.getElementById('cv');
  const ctx = cv.getContext('2d');
  const tip = document.getElementById('tip');
  let scale = 1, tx = 0, ty = 0;
  let dragNode = null, panning = false, lastX = 0, lastY = 0, moved = false;

  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const r = cv.parentElement.getBoundingClientRect();
    cv.width = r.width * dpr; cv.height = r.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cv.style.width = r.width + 'px'; cv.style.height = r.height + 'px';
    view.w = r.width; view.h = r.height;
  }
  const view = { w: 800, h: 600 };

  function nodeRadius(n) {
    if (n.on_agent || n.on_optimal) return 7;
    return 3.6;
  }

  function draw() {
    const w = view.w, h = view.h;
    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.translate(tx, ty); ctx.scale(scale, scale);

    // edges
    edges.forEach(function (e) {
      const s = e.s, t = e.t;
      ctx.beginPath();
      ctx.moveTo(s.x, s.y); ctx.lineTo(t.x, t.y);
      if (e.kind === 'both') { ctx.strokeStyle = 'rgba(130,80,223,.9)'; ctx.lineWidth = 2.8 / scale; }
      else if (e.kind === 'agent') { ctx.strokeStyle = 'rgba(209,36,47,.85)'; ctx.lineWidth = 2.4 / scale; }
      else if (e.kind === 'optimal') { ctx.strokeStyle = 'rgba(31,111,235,.85)'; ctx.lineWidth = 2.4 / scale; }
      else { ctx.strokeStyle = 'rgba(154,160,166,.18)'; ctx.lineWidth = 1 / scale; }
      ctx.stroke();
    });

    // nodes
    nodes.forEach(function (n) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, nodeRadius(n), 0, Math.PI * 2);
      ctx.fillStyle = COLORS[n.role] || COLORS.neighbor;
      ctx.fill();
      if (n.on_agent || n.on_optimal) {
        ctx.lineWidth = 1.6 / scale; ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.stroke();
      }
    });

    // labels for path nodes
    ctx.font = (11 / scale) + 'px -apple-system, Segoe UI, Roboto, sans-serif';
    ctx.textAlign = 'center';
    nodes.forEach(function (n) {
      if (!(n.on_agent || n.on_optimal)) return;
      ctx.fillStyle = 'rgba(230,237,243,.95)';
      ctx.fillText(n.label, n.x, n.y - nodeRadius(n) - 5 / scale);
    });
    ctx.restore();
  }

  function toWorld(clientX, clientY) {
    const r = cv.getBoundingClientRect();
    return {
      x: (clientX - r.left - tx) / scale,
      y: (clientY - r.top - ty) / scale
    };
  }

  function pick(clientX, clientY) {
    const p = toWorld(clientX, clientY);
    let best = null, bestD = 16 / scale;
    nodes.forEach(function (n) {
      const d = Math.hypot(n.x - p.x, n.y - p.y);
      if (d < bestD + nodeRadius(n)) { bestD = d; best = n; }
    });
    return best;
  }

  cv.addEventListener('mousemove', function (ev) {
    const p = toWorld(ev.clientX, ev.clientY);
    if (dragNode) {
      dragNode.x = p.x; dragNode.y = p.y; dragNode.vx = dragNode.vy = 0;
      moved = true;
      return;
    }
    if (panning) {
      tx += ev.clientX - lastX; ty += ev.clientY - lastY;
      lastX = ev.clientX; lastY = ev.clientY; moved = true;
      return;
    }
    const n = pick(ev.clientX, ev.clientY);
    if (n) {
      const r = cv.getBoundingClientRect();
      tip.innerHTML = '<b>' + esc(n.label) + '</b><br><span class="role">' + esc(n.role) +
        (n.on_agent && n.on_optimal ? ' · on both paths' :
         n.on_agent ? ' · model path' : n.on_optimal ? ' · optimal path' : '') +
        '</span><br><span class="role">click to open on Wikipedia</span>';
      tip.style.left = (ev.clientX - r.left + 14) + 'px';
      tip.style.top = (ev.clientY - r.top + 14) + 'px';
      tip.style.opacity = 1;
      cv.style.cursor = 'pointer';
    } else {
      tip.style.opacity = 0;
      cv.style.cursor = 'grab';
    }
  });

  cv.addEventListener('mousedown', function (ev) {
    moved = false;
    const n = pick(ev.clientX, ev.clientY);
    if (n) { dragNode = n; n.pinned = true; }
    else { panning = true; lastX = ev.clientX; lastY = ev.clientY; cv.classList.add('dragging'); }
  });

  window.addEventListener('mouseup', function (ev) {
    if (dragNode && !moved && dragNode.url) { window.open(dragNode.url, '_blank'); }
    if (dragNode) { dragNode.pinned = false; dragNode = null; }
    if (panning) { panning = false; cv.classList.remove('dragging'); }
  });

  cv.addEventListener('wheel', function (ev) {
    ev.preventDefault();
    const r = cv.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    const factor = Math.exp(-ev.deltaY * 0.0015);
    const ns = Math.max(0.15, Math.min(6, scale * factor));
    tx = mx - (mx - tx) * (ns / scale);
    ty = my - (my - ty) * (ns / scale);
    scale = ns;
  }, { passive: false });

  function resetView() {
    scale = 1; tx = 0; ty = 0;
    nodes.forEach(function (n) { n.pinned = false; });
    alpha = 1;
  }
  document.getElementById('reset').addEventListener('click', resetView);

  document.getElementById('search').addEventListener('keydown', function (ev) {
    if (ev.key !== 'Enter') return;
    const q = ev.target.value.trim().toLowerCase();
    if (!q) return;
    const hit = nodes.find(function (n) { return n.label.toLowerCase() === q; }) ||
                nodes.find(function (n) { return n.label.toLowerCase().indexOf(q) >= 0; });
    if (!hit) return;
    tx = view.w / 2 - hit.x * scale;
    ty = view.h / 2 - hit.y * scale;
    hit.pinned = true;
    setTimeout(function () { hit.pinned = false; }, 2500);
  });
  document.getElementById('focus').addEventListener('click', function () {
    const inp = document.getElementById('search');
    inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
  });

  window.addEventListener('resize', resize);
  resize();
  // fit initial view
  (function fit() {
    if (!nodes.length) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    nodes.forEach(function (n) {
      minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x);
      minY = Math.min(minY, n.y); maxY = Math.max(maxY, n.y);
    });
    const pad = 90;
    scale = Math.max(0.2, Math.min(1.6,
      Math.min((view.w - pad * 2) / Math.max(1, maxX - minX),
               (view.h - pad * 2) / Math.max(1, maxY - minY))));
    tx = view.w / 2 - ((minX + maxX) / 2) * scale;
    ty = view.h / 2 - ((minY + maxY) / 2) * scale;
  })();

  (function loop() {
    if (alpha > 0.01) tick();
    draw();
    requestAnimationFrame(loop);
  })();
})();
</script>
</body>
</html>
"""


def _serialize_payload(payload: Dict[str, Any]) -> str:
    """Serialize JSON for safe embedding inside a <script> element."""
    text = json.dumps(payload, ensure_ascii=False)
    return (
        text.replace("<", "\\u003c")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
    )


def render_html_string(G: nx.DiGraph, run: Dict[str, Any]) -> str:
    payload = _payload_for_html(G, run)
    return HTML_TEMPLATE.replace("__PAYLOAD__", _serialize_payload(payload))


def render_html(G: nx.DiGraph, run: Dict[str, Any], out_path: Path) -> Path:
    html = render_html_string(G, run)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# PNG rendering
# ---------------------------------------------------------------------------

def render_png(G: nx.DiGraph, run: Dict[str, Any], out_path: Path) -> Path:
    pos = nx.spring_layout(G, seed=42, k=0.55, iterations=120)

    fig, ax = plt.subplots(figsize=(14, 9), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    agent_pairs = _path_pairs(run.get("agent_path") or [])
    optimal_pairs = _path_pairs(run.get("optimal_path") or [])

    path_edges = []
    edge_kinds = {}
    for u, v in G.edges():
        kind = _edge_kind(u, v, agent_pairs, optimal_pairs)
        edge_kinds[(u, v)] = kind
        if kind != "neighbor":
            path_edges.append((u, v))

    nx.draw_networkx_edges(
        G, pos, edgelist=[e for e in G.edges() if e not in path_edges],
        edge_color="#3a4149", alpha=0.35, width=0.7, ax=ax, arrows=False,
    )

    # Draw recorded/path edges manually so we control colors and arrowheads.
    for u, v in G.edges():
        kind = edge_kinds.get((u, v), "neighbor")
        if kind == "neighbor":
            continue
        x1, y1 = pos[u]; x2, y2 = pos[v]
        if kind == "both":
            color, width, z = "#8250df", 2.8, 3
        elif kind == "agent":
            color, width, z = "#d1242f", 2.6, 4
        else:  # optimal
            color, width, z = "#1f6feb", 2.6, 2
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=width,
                            shrinkA=14, shrinkB=16, alpha=0.9),
            zorder=z,
        )

    role_colors = [COLORS.get(G.nodes[n].get("role", "neighbor"), COLORS["neighbor"]) for n in G.nodes()]
    sizes = [330 if (G.nodes[n].get("on_agent") or G.nodes[n].get("on_optimal")) else 45
             for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=role_colors, node_size=sizes,
                           edgecolors="#e6edf3", linewidths=[1.2 if s > 100 else 0 for s in sizes],
                           ax=ax)

    labels = {n: n.replace("_", " ") for n in G.nodes()
              if G.nodes[n].get("on_agent") or G.nodes[n].get("on_optimal")}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, font_color="#e6edf3",
                             ax=ax)

    ax.set_title(
        f"{run.get('provider')}:{run.get('model')} — {run.get('start')} → {run.get('target')}",
        color="#e6edf3", fontsize=13, pad=18,
    )
    ax.legend(
        handles=[
            plt.Line2D([], [], color="#1f6feb", lw=2.6, label="optimal path"),
            plt.Line2D([], [], color="#d1242f", lw=2.6, label="model path"),
            plt.Line2D([], [], color="#8250df", lw=1.6, label="shared"),
            plt.Line2D([], [], color="#9aa0a6", lw=1.6, label="surrounding links"),
        ],
        loc="upper left", facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3",
        fontsize=9,
    )
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_out(run: Dict[str, Any], ext: str) -> Path:
    stem = Path(run["source_file"]).stem
    if run.get("is_batch"):
        stem += f"_run{run.get('run_index', 0)}"
    return RESULTS_DIR / "viz" / f"{stem}.{ext}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize the Wikipedia link web around a WikiBench run."
    )
    parser.add_argument("result", nargs="?", help="Result file (JSON or YAML) to visualize")
    parser.add_argument("--batch", help="Batch result file to visualize")
    parser.add_argument("--run", type=int, default=0, help="Run index inside a batch file")
    parser.add_argument("--list", action="store_true", help="List runs in the result file and exit")
    parser.add_argument("--depth", type=int, default=1,
                        help="How many link hops around the paths to include (default 1)")
    parser.add_argument("--max-nodes", type=int, default=400, help="Maximum nodes in the graph")
    parser.add_argument("--format", choices=["html", "png", "both"], default="both",
                        help="Output format (default: both)")
    parser.add_argument("--out", help="Output path (single format only)")
    parser.add_argument("--open", action="store_true", help="Open the HTML file in a browser")
    args = parser.parse_args()

    path_str = args.result or args.batch
    if not path_str:
        parser.error("a result file is required (positional argument or --batch)")

    path = Path(path_str)
    if not path.exists():
        parser.error(f"result file not found: {path}")

    if args.list:
        for run in list_runs(path):
            print(run["label"])
        return

    run = load_run(path, args.run)
    if not run["agent_path"] and not run["optimal_path"]:
        print("[WARN] This run has no recorded path to visualize.")
        return

    print(f"[INFO] Building link web for {run['provider']}:{run['model']} "
          f"({run['start']} → {run['target']}), depth={args.depth}")

    import asyncio

    G = asyncio.run(build_graph(
        agent_path=run["agent_path"],
        optimal_path=run["optimal_path"],
        start=run.get("start"),
        target=run.get("target"),
        depth=args.depth,
        max_nodes=args.max_nodes,
    ))
    print(f"[INFO] Graph: {G.number_of_nodes()} pages, {G.number_of_edges()} links")

    written: List[Path] = []
    if args.format in ("html", "both"):
        out = Path(args.out) if (args.out and args.format == "html") else _default_out(run, "html")
        written.append(render_html(G, run, out))
    if args.format in ("png", "both"):
        out = Path(args.out) if (args.out and args.format == "png") else _default_out(run, "png")
        written.append(render_png(G, run, out))

    for p in written:
        print(f"[INFO] Wrote {p}")

    if args.open:
        import webbrowser
        html_files = [p for p in written if p.suffix == ".html"]
        if html_files:
            webbrowser.open(html_files[0].resolve().as_uri())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted.")
