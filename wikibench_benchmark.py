#!/usr/bin/env python3
"""
WikiBench Batch Benchmark Runner
--------------------------------
Runs one or more navigation tasks against a model and aggregates results.

Task files may be CSV (columns: start,target[,max_steps]) or YAML/JSON:
    - a list of {start, target} mappings, or
    - {"tasks": [{start, target}, ...]}

Use start=RANDOM to select a random starting article (seeded via --seed
or WIKIBENCH_SEED). Optimal paths can be precomputed and cached in
results/optimal_paths.json.

Examples:
  ./wikibench_benchmark.py --tasks tasks.csv --model llama3.2:3b --precompute-optimal
  ./wikibench_benchmark.py --tasks tasks.yaml --model gpt-4o-mini --provider openai
  ./wikibench_benchmark.py --leaderboard
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import uuid
from contextlib import contextmanager
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml
from dotenv import load_dotenv

from wikibench_backends import (
    PROVIDER_CHOICES,
    BackendError,
    LLMBackend,
    available_providers,
    get_backend,
    list_openrouter_models,
)
from wikibench_ollama_harness import (
    compute_optimal_path,
    load_prompt_template,
    normalize_title,
    resolve_prompt_path,
    run_navigation,
    save_results,
)
from wikibench_scoring import aggregate_scores, score_run

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")
RESULTS_DIR = SCRIPT_DIR / "results"
OPTIMAL_CACHE_PATH = RESULTS_DIR / "optimal_paths.json"
CACHE_DIR = SCRIPT_DIR / "cache"


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------

def _clean_task(item: Dict[str, Any]) -> Dict[str, Any]:
    if not item.get("start") or not item.get("target"):
        raise ValueError(f"Task entry must include 'start' and 'target': {item}")
    task = {
        "start": str(item["start"]),
        "target": str(item["target"]),
    }
    for key in ("max_steps", "max_depth", "id"):
        if key in item and item[key] not in (None, ""):
            task[key] = int(item[key]) if key != "id" else str(item[key])
    return task


def load_tasks(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Task file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        with open(p, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        return [_clean_task(row) for row in rows]
    if suffix in (".yaml", ".yml", ".json"):
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict):
            data = data.get("tasks", [])
        if not isinstance(data, list):
            raise ValueError("YAML/JSON task file must contain a list or {'tasks': [...]}")
        return [_clean_task(item) for item in data]
    raise ValueError(f"Unsupported task file format: {suffix}")


# ---------------------------------------------------------------------------
# Random start selection
# ---------------------------------------------------------------------------

def _load_start_pool() -> List[str]:
    env_pool = os.getenv("WIKIBENCH_START_POOL")
    if env_pool:
        p = Path(env_pool)
        if not p.is_absolute():
            p = SCRIPT_DIR / p
        if p.exists():
            if p.suffix.lower() in (".yaml", ".yml", ".json"):
                with open(p, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                if isinstance(data, list):
                    return [str(x).replace(" ", "_") for x in data]
            else:
                with open(p, "r", encoding="utf-8") as f:
                    return [ln.strip().replace(" ", "_") for ln in f if ln.strip()]

    # Fall back to cached page titles, if any.
    if CACHE_DIR.exists():
        cached = sorted(
            f.stem for f in CACHE_DIR.glob("*.json") if f.is_file()
        )
        if cached:
            return cached
    return []


def pick_random_start(rng: random.Random, target: str, pool: Optional[List[str]] = None) -> str:
    if pool is None:
        pool = _load_start_pool()
    if pool:
        choices = [t for t in pool if t.lower() != normalize_title(target).lower()]
        if choices:
            return rng.choice(choices)

    # Last resort: Wikipedia random article API (not reproducible server-side).
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "random",
        "rnnamespace": 0,
        "rnlimit": 1,
        "format": "json",
    }
    r = requests.get(
        url,
        params=params,
        headers={"User-Agent": "WikiBenchBot/0.3 (+https://github.com/soyuz43)"},
        timeout=20,
    )
    r.raise_for_status()
    pages = r.json().get("query", {}).get("random", [])
    if not pages:
        raise RuntimeError("Failed to fetch a random Wikipedia article.")
    return pages[0]["title"].replace(" ", "_")


# ---------------------------------------------------------------------------
# Optimal path cache
# ---------------------------------------------------------------------------

def _optimal_key(start: str, target: str) -> str:
    return f"{normalize_title(start)}|||{normalize_title(target)}"


def load_optimal_cache() -> Dict[str, Any]:
    if OPTIMAL_CACHE_PATH.exists():
        try:
            with open(OPTIMAL_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def save_optimal_cache(cache: Dict[str, Any]) -> None:
    _atomic_write_json(OPTIMAL_CACHE_PATH, cache)


@contextmanager
def _optimal_cache_lock(timeout: float = 60.0):
    """
    Cross-process lock protecting the optimal-path cache read-modify-write.

    Uses an OS-level advisory lock (fcntl on POSIX, msvcrt on Windows) so the
    lock is released automatically when the holding process exits or is killed.
    A plain "create the lock file exclusively" scheme would leave a stale lock
    behind after a crash and block every later run until it was deleted.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = OPTIMAL_CACHE_PATH.with_suffix(".lock")
    deadline = time.time() + timeout

    handle = open(lock_path, "a+b")
    try:
        # Ensure at least one byte exists so msvcrt.locking can lock a region.
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()

        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.time() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for optimal-path cache lock: {lock_path}"
                        )
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.time() > deadline:
                        raise TimeoutError(
                            f"Timed out waiting for optimal-path cache lock: {lock_path}"
                        )
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        handle.close()


def get_optimal_path(
    start: str,
    target: str,
    cache: Dict[str, Any],
    max_depth: int,
    precompute: bool = False,
) -> Optional[Dict[str, Any]]:
    key = _optimal_key(start, target)
    if key in cache and cache[key].get("path"):
        return cache[key]
    if not precompute:
        return None
    result = compute_optimal_path(start, target, max_depth=max_depth)
    # Merge into the on-disk cache under a lock so parallel batches do not
    # overwrite each other's entries.
    with _optimal_cache_lock():
        disk_cache = load_optimal_cache()
        disk_cache[key] = result
        save_optimal_cache(disk_cache)
        cache.clear()
        cache.update(disk_cache)
    return result


# ---------------------------------------------------------------------------
# Benchmark execution
# ---------------------------------------------------------------------------

def run_benchmark(
    tasks: List[Dict[str, Any]],
    backend: LLMBackend,
    prompt_template: Dict[str, Any],
    prompt_path: Path,
    max_steps: int,
    max_retries: int,
    max_depth: int,
    precompute_optimal: bool,
    seed: Optional[int],
    out_format: str = "json",
) -> Dict[str, Any]:
    rng = random.Random(seed)
    optimal_cache = load_optimal_cache()
    batch_rows: List[Dict[str, Any]] = []
    run_results: List[Dict[str, Any]] = []

    ts = time.strftime("%Y%m%d-%H%M%S")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", backend.model).strip("_") or "model"
    # Unique per-batch id so concurrent batches never overwrite each other's
    # task list or report file.
    batch_id = f"{ts}-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    # Resolve RANDOM starts once, from a fixed pool, before any searches run.
    # Precomputing optimal paths can add pages to the live cache mid-batch, so
    # snapshotting the pool keeps repeated runs with the same seed stable.
    start_pool = _load_start_pool()
    resolved_tasks: List[Dict[str, Any]] = []
    for idx, raw_task in enumerate(tasks, start=1):
        task = dict(raw_task)
        if task["start"].strip().upper() == "RANDOM":
            task["start"] = pick_random_start(rng, task["target"], pool=start_pool)
            print(f"[INFO] Task {idx}: RANDOM start → {task['start']}")
        resolved_tasks.append(task)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_path = RESULTS_DIR / f"tasks_{batch_id}_{safe_model}.json"
    with open(resolved_path, "w", encoding="utf-8") as f:
        json.dump(resolved_tasks, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Resolved task list saved to {resolved_path}")

    for idx, task in enumerate(resolved_tasks, start=1):
        step_limit = int(task.get("max_steps", max_steps))
        depth_limit = int(task.get("max_depth", max_depth))

        optimal = get_optimal_path(
            task["start"], task["target"], optimal_cache, depth_limit,
            precompute=precompute_optimal,
        )

        print(
            f"[INFO] ({idx}/{len(tasks)}) {backend.provider}:{backend.model} "
            f"{task['start']} → {task['target']}"
        )

        trace, summary = run_navigation(
            model=backend.model,
            start_title=task["start"],
            target_title=task["target"],
            max_steps=step_limit,
            max_retries=max_retries,
            prompt_template=prompt_template,
            generate_fn=backend.generate,
            provider=backend.provider,
        )

        metrics = score_run(summary, optimal, trace=trace["trace"])
        row = {
            "task_index": idx,
            "task_id": task.get("id", str(idx)),
            "start": task["start"],
            "target": task["target"],
            "summary": summary,
            "scores": metrics,
            "optimal": optimal,
        }
        batch_rows.append(row)

        out_path = save_results(
            model=backend.model,
            start=task["start"],
            target=task["target"],
            prompt_path=prompt_path,
            trace=trace,
            summary=summary,
            comparison=optimal,
            out_format=out_format,
            provider=backend.provider,
            seed=seed,
            run_id=f"task{idx:04d}",
        )
        run_results.append({"path": str(out_path), "scores": metrics, "task_id": row["task_id"]})

    aggregate = aggregate_scores([r["scores"] for r in batch_rows])
    payload = {
        "meta": {
            "provider": backend.provider,
            "model": backend.model,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "seed": seed,
            "tasks_file": None,
            "precompute_optimal": precompute_optimal,
            "max_steps": max_steps,
            "max_depth": max_depth,
        },
        "aggregate": aggregate,
        "runs": batch_rows,
    }

    payload["meta"]["resolved_tasks_file"] = str(resolved_path)
    payload["meta"]["batch_id"] = batch_id
    if out_format == "yaml":
        batch_path = RESULTS_DIR / f"batch_{batch_id}_{safe_model}.yaml"
        with open(batch_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    else:
        batch_path = RESULTS_DIR / f"batch_{batch_id}_{safe_model}.json"
        _atomic_write_json(batch_path, payload)
    print(f"[INFO] Batch results saved to {batch_path}")
    return payload


# ---------------------------------------------------------------------------
# Leaderboard aggregation
# ---------------------------------------------------------------------------

def build_leaderboard(results_dir: Path) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    result_files = sorted(
        list(results_dir.glob("*.json"))
        + list(results_dir.glob("*.yaml"))
        + list(results_dir.glob("*.yml"))
    )
    for p in result_files:
        if p.name in ("optimal_paths.json",) or p.name.startswith("batch_") or p.name.startswith("tasks_"):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                if p.suffix.lower() in (".yaml", ".yml"):
                    data = yaml.safe_load(f)
                else:
                    data = json.load(f)
            if not isinstance(data, dict):
                continue
            summary = data.get("summary")
            if not summary:
                continue
            meta = data.get("meta", {})
            model = summary.get("model") or meta.get("model") or "unknown"
            provider = summary.get("provider") or meta.get("provider") or "unknown"
            key = f"{provider}:{model}"
            scores = score_run(summary, data.get("comparison"), trace=data.get("trace"))
            groups.setdefault(key, []).append(scores)
        except Exception:
            continue

    rows = []
    for key, score_rows in groups.items():
        agg = aggregate_scores(score_rows)
        agg["model_key"] = key
        rows.append(agg)
    rows.sort(key=lambda r: (-r["avg_overall"], -r["success_rate"], r["model_key"]))
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "leaderboard": rows}


def leaderboard_to_markdown(lb: Dict[str, Any]) -> str:
    header = (
        "| Model | Runs | Success | Overall | Completion | Hop eff | Precision | "
        "Coverage | Progress | Compliance | Avg hops |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for r in lb["leaderboard"]:
        lines.append(
            f"| {r['model_key']} | {r['runs']} | {r['success_rate']:.1%} | "
            f"{r['avg_overall'] * 100:.1f} | {r['avg_completion'] * 100:.1f} | "
            f"{r['avg_hop_efficiency'] * 100:.1f} | {r['avg_path_precision'] * 100:.1f} | "
            f"{r['avg_optimal_coverage'] * 100:.1f} | {r['avg_progress'] * 100:.1f} | "
            f"{r['avg_compliance'] * 100:.1f} | {r['avg_hops']:.2f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run WikiBench navigation tasks in batch and aggregate scores."
    )
    parser.add_argument("--tasks", help="CSV/YAML/JSON task file with start,target pairs")
    parser.add_argument("--provider", default=os.getenv("WIKIBENCH_PROVIDER", "auto"),
                        choices=PROVIDER_CHOICES)
    parser.add_argument("--model", help="Model name")
    parser.add_argument("--prompt", help="Path to YAML prompt template")
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("WIKIBENCH_MAX_STEPS", "20")))
    parser.add_argument("--max-retries", type=int, default=int(os.getenv("WIKIBENCH_MAX_RETRIES", "2")))
    parser.add_argument("--max-depth", type=int, default=int(os.getenv("WIKIBENCH_MAX_DEPTH", "6")),
                        help="Max BFS depth for optimal path computation")
    parser.add_argument("--seed", type=int,
                        default=int(os.getenv("WIKIBENCH_SEED")) if os.getenv("WIKIBENCH_SEED") else None)
    parser.add_argument("--precompute-optimal", action="store_true",
                        help="Compute and cache optimal paths for all tasks")
    parser.add_argument("--out-format", choices=["json", "yaml"], default="json")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--leaderboard", action="store_true",
                        help="Aggregate existing results into a leaderboard and exit")
    parser.add_argument("--leaderboard-md", help="Write leaderboard Markdown to this file")
    parser.add_argument("--list-openrouter-models", action="store_true",
                        help="List available OpenRouter model IDs and exit")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    if args.list_openrouter_models:
        try:
            models = list_openrouter_models()
            for m in sorted(models, key=lambda x: x.get("id", "")):
                print(m.get("id", ""))
        except BackendError as e:
            print(f"[ERROR] {e}")
        return

    if args.leaderboard:
        lb = build_leaderboard(results_dir)
        print(json.dumps(lb, indent=2))
        md = leaderboard_to_markdown(lb)
        print("\n" + md)
        if args.leaderboard_md:
            Path(args.leaderboard_md).write_text(md + "\n", encoding="utf-8")
            print(f"\n[INFO] Wrote leaderboard to {args.leaderboard_md}")
        return

    if not args.tasks:
        parser.error("--tasks is required unless --leaderboard is used")

    tasks = load_tasks(args.tasks)

    model = args.model
    try:
        backend = get_backend(args.provider, model)
    except BackendError as e:
        print(f"[ERROR] {e}")
        return

    prompt_path = resolve_prompt_path(args.prompt)
    prompt_template = load_prompt_template(prompt_path)

    print(f"[INFO] Providers detected: {', '.join(available_providers()) or 'none'}")
    payload = run_benchmark(
        tasks=tasks,
        backend=backend,
        prompt_template=prompt_template,
        prompt_path=prompt_path,
        max_steps=args.max_steps,
        max_retries=args.max_retries,
        max_depth=args.max_depth,
        precompute_optimal=args.precompute_optimal,
        seed=args.seed,
        out_format=args.out_format,
    )
    print(json.dumps({"aggregate": payload["aggregate"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted by user.")
