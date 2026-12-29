#!/usr/bin/env python3
"""
WikiBench Scorecard
-------------------
Score existing WikiBench result files across multiple axes and print an
easy-to-read table.

Examples:
  ./wikibench_score.py                          # score everything in results/
  ./wikibench_score.py results/run.json         # score a specific result
  ./wikibench_score.py --format markdown        # Markdown table
  ./wikibench_score.py --per-run                # include individual runs
  ./wikibench_score.py --format json            # machine-readable output
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv

from wikibench_scoring import AXES, aggregate_scores, score_run

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR / ".env")
RESULTS_DIR = SCRIPT_DIR / "results"
AXIS_LABELS = {
    "completion": "Completion",
    "hop_efficiency": "HopEff",
    "path_precision": "Precision",
    "optimal_coverage": "Coverage",
    "progress": "Progress",
    "compliance": "Compliance",
}


def _iter_result_files(paths: Optional[List[str]], results_dir: Path) -> List[Path]:
    if paths:
        return [Path(p) for p in paths]
    if not results_dir.exists():
        return []
    files = []
    candidates = (
        sorted(results_dir.glob("*.json"))
        + sorted(results_dir.glob("*.yaml"))
        + sorted(results_dir.glob("*.yml"))
    )
    for p in candidates:
        if p.name == "optimal_paths.json" or p.name.startswith("batch_") or p.name.startswith("tasks_"):
            continue
        files.append(p)
    return files


def _load_result_file(path: Path) -> Any:
    """Load a result file, supporting both JSON and YAML run files."""
    with open(path, "r", encoding="utf-8") as f:
        if path.suffix.lower() in (".yaml", ".yml"):
            return yaml.safe_load(f)
        return json.load(f)


def _scores_from_payload(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract score rows from a single-run or batch result payload."""
    # Batch results: {"runs": [{"summary":..., "optimal":..., ...}]}
    if isinstance(data.get("runs"), list):
        rows = []
        for run in data["runs"]:
            summary = run.get("summary")
            if not summary:
                continue
            trace = run.get("trace")
            optimal = run.get("optimal") or run.get("comparison")
            rows.append(score_run(summary, optimal, trace=trace))
        return rows

    summary = data.get("summary")
    if not summary:
        return []
    optimal = data.get("comparison") or data.get("optimal")
    return [score_run(summary, optimal, trace=data.get("trace"))]


def collect_scores(paths: Optional[List[str]], results_dir: Path) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    for p in _iter_result_files(paths, results_dir):
        if not p.exists():
            print(f"[WARN] Missing result file: {p}", file=sys.stderr)
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = _load_result_file(p)
            if not isinstance(data, dict):
                continue
        except Exception as e:
            print(f"[WARN] Could not read {p}: {e}", file=sys.stderr)
            continue
        for row in _scores_from_payload(data):
            row["_file"] = str(p)
            all_rows.append(row)
    return all_rows


def _model_key(row: Dict[str, Any], payload_summary: Optional[Dict[str, Any]] = None) -> str:
    # score rows don't include model; caller attaches model_key when reading files.
    return row.get("model_key", "unknown")


def build_report(
    paths: Optional[List[str]],
    results_dir: Path,
) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    per_run: List[Dict[str, Any]] = []

    for p in _iter_result_files(paths, results_dir):
        if not p.exists():
            print(f"[WARN] Missing result file: {p}", file=sys.stderr)
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = _load_result_file(p)
            if not isinstance(data, dict):
                continue
        except Exception as e:
            print(f"[WARN] Could not read {p}: {e}", file=sys.stderr)
            continue

        meta = data.get("meta") or {}
        if isinstance(data.get("runs"), list):
            for run in data["runs"]:
                summary = run.get("summary")
                if not summary:
                    continue
                model = summary.get("model") or meta.get("model") or "unknown"
                provider = summary.get("provider") or meta.get("provider") or "unknown"
                key = f"{provider}:{model}"
                scores = score_run(
                    summary, run.get("optimal") or run.get("comparison"), trace=run.get("trace")
                )
                scores["model_key"] = key
                scores["file"] = str(p)
                groups.setdefault(key, []).append(scores)
                per_run.append({"model_key": key, "file": str(p), **scores})
        else:
            summary = data.get("summary")
            if not summary:
                continue
            model = summary.get("model") or meta.get("model") or "unknown"
            provider = summary.get("provider") or meta.get("provider") or "unknown"
            key = f"{provider}:{model}"
            scores = score_run(summary, data.get("comparison") or data.get("optimal"),
                               trace=data.get("trace"))
            scores["model_key"] = key
            scores["file"] = str(p)
            groups.setdefault(key, []).append(scores)
            per_run.append({"model_key": key, "file": str(p), **scores})

    leaderboard = []
    for key, rows in groups.items():
        agg = aggregate_scores(rows)
        agg["model_key"] = key
        leaderboard.append(agg)
    leaderboard.sort(key=lambda r: (-r["avg_overall"], -r["success_rate"], r["model_key"]))
    return {"leaderboard": leaderboard, "per_run": per_run}


def _pct(v: Any) -> str:
    return f"{(float(v or 0.0) * 100):5.1f}"


def _detail(r: Dict[str, Any]) -> Dict[str, Any]:
    """Return detail dicts, falling back gracefully for older result files."""
    return r


def _human_aggregate(r: Dict[str, Any]) -> List[str]:
    """Plain-English summary for one model."""
    runs = r.get("runs", 0)
    successes = r.get("successes", 0)
    lines = [
        f"Model: {r['model_key']}",
        f"  Success: {successes} of {runs} runs reached the target "
        f"({r['success_rate'] * 100:.0f}%) ",
        f"  Overall score: {r['avg_overall'] * 100:.1f} / 100",
    ]
    opt = r.get("avg_optimal_hops", 0.0)
    hops = r.get("avg_hops", 0.0)
    extra = r.get("avg_extra_hops_successful")
    if opt:
        extra_txt = f" ({extra:+.1f} extra on successes)" if extra is not None else ""
        lines.append(
            f"  Hops: model averaged {hops:.1f}, optimal path is {opt:.1f}{extra_txt}"
        )
        lines.append(
            f"  Hop efficiency: {r.get('avg_efficiency_successful', 0.0) * 100:.1f}% of optimal on successful runs "
            f"(lower hops = closer to optimal)"
        )
        lines.append(
            f"  On optimal path: {r.get('avg_path_precision', 0.0) * 100:.1f}% of the pages visited were on the optimal path "
            f"(100% = never wandered off)"
        )
        lines.append(
            f"  Optimal path covered: {r.get('avg_optimal_coverage', 0.0) * 100:.1f}% of required intermediate pages were visited"
        )
        lines.append(
            f"  Progress: {r.get('avg_progress', 0.0) * 100:.1f}% average progress toward target per hop"
        )
    lines.append(
        f"  Valid choices: {r.get('avg_compliance', 0.0) * 100:.1f}% of attempts were valid moves "
        f"(penalizes retries, invalid output, hallucinations)"
    )
    return lines


def _human_run(r: Dict[str, Any]) -> List[str]:
    """Plain-English breakdown for one episode."""
    yes_no = "YES" if r.get("success") else "NO"
    status = r.get("status") or "unknown"
    start = r.get("start") or "?"
    target = r.get("target") or "?"
    lines = [
        f"  Run: {start} -> {target}  [{r.get('file', '')}]",
        f"    Success: {yes_no} (status: {status})",
    ]

    hop = r.get("hop_detail") or {}
    if hop.get("optimal_hops") is not None:
        opt = hop["optimal_hops"]
        took = hop.get("model_hops", r.get("model_hops"))
        if r.get("success"):
            extra = hop.get("extra_hops", 0)
            extra_txt = "exact optimal path" if extra == 0 else f"+{extra} extra hop{'s' if extra != 1 else ''}"
            lines.append(
                f"    Hops: took {took}, optimal is {opt} ({extra_txt}); "
                f"efficiency {hop.get('efficiency_pct', 0.0):.1f}%"
            )
        else:
            lines.append(
                f"    Hops: took {took} before giving up (optimal is {opt})"
            )
    else:
        lines.append(f"    Hops: took {r.get('model_hops')} (optimal path not computed)")

    prec = r.get("precision_detail")
    if prec:
        lines.append(
            f"    On optimal path: {prec['on_optimal_path']} of {prec['visited_pages']} "
            f"visited pages were on the optimal path ({prec['precision_pct']:.1f}%)"
        )

    cov = r.get("coverage_detail")
    if cov:
        lines.append(
            f"    Optimal path covered: {cov['visited_optimal_intermediate']} of "
            f"{cov['optimal_intermediate_pages']} required intermediate pages visited "
            f"({cov['coverage_pct']:.1f}%)"
        )

    prog = r.get("progress_detail")
    if prog:
        lines.append(
            f"    Progress: {prog['average_progress_per_hop_pct']:.1f}% average progress "
            f"toward the target per hop"
        )

    comp = r.get("compliance_detail") or {}
    if comp.get("total_attempts"):
        lines.append(
            f"    Valid choices: {comp['valid_moves']} of {comp['total_attempts']} "
            f"attempts were valid moves ({r.get('compliance', 0.0) * 100:.1f}%)"
        )
    else:
        lines.append(
            f"    Valid choices: {r.get('compliance', 0.0) * 100:.1f}%"
        )

    lines.append(f"    Overall score: {r.get('overall', 0.0) * 100:.1f} / 100")
    return lines


def format_human(report: Dict[str, Any], per_run: bool = False) -> str:
    """Default output: plain-English per-model summaries plus optional per-run detail."""
    lines = ["=" * 78, "WikiBench scorecard", "=" * 78, ""]
    for i, r in enumerate(report["leaderboard"]):
        if i:
            lines.append("-" * 78)
        lines.extend(_human_aggregate(r))
        lines.append("")

    if per_run:
        lines.append("=" * 78)
        lines.append("Per-run details")
        lines.append("=" * 78)
        for i, r in enumerate(report["per_run"]):
            if i:
                lines.append("-" * 78)
            lines.extend(_human_run(r))
        lines.append("")
    return "\n".join(lines).rstrip()


def format_table(report: Dict[str, Any]) -> str:
    """Compact one-row-per-model comparison table."""
    headers = [
        "Model", "Runs", "Success", "Overall",
        "Hops (model/optimal)", "Extra hops", "Efficiency",
        "On optimal path", "Optimal path covered", "Progress", "Valid choices",
    ]
    rows = []
    for r in report["leaderboard"]:
        opt = r.get("avg_optimal_hops", 0.0)
        hops = r.get("avg_hops", 0.0)
        extra = r.get("avg_extra_hops_successful")
        hop_txt = f"{hops:.1f} / {opt:.1f}" if opt else f"{hops:.1f} / ?"
        rows.append([
            r["model_key"],
            str(r["runs"]),
            f"{r['successes']}/{r['runs']} ({r['success_rate'] * 100:.0f}%)",
            f"{r['avg_overall'] * 100:.1f}",
            hop_txt,
            f"{extra:+.1f}" if extra is not None else "n/a",
            f"{r.get('avg_hop_efficiency', 0.0) * 100:.0f}%",
            f"{r.get('avg_path_precision', 0.0) * 100:.0f}%",
            f"{r.get('avg_optimal_coverage', 0.0) * 100:.0f}%",
            f"{r.get('avg_progress', 0.0) * 100:.0f}%",
            f"{r.get('avg_compliance', 0.0) * 100:.0f}%",
        ])

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def fmt(row: List[str]) -> str:
        return " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row))

    lines = [fmt(headers), "-+-".join("-" * w for w in widths)]
    lines += [fmt(r) for r in rows]
    return "\n".join(lines)


def format_markdown(report: Dict[str, Any]) -> str:
    headers = ["Model", "Runs", "Success", "Overall"] + [
        AXIS_LABELS[a] for a in AXES
    ] + ["Avg hops", "Optimal hops"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in report["leaderboard"]:
        cells = [
            r["model_key"],
            str(r["runs"]),
            f"{r['success_rate'] * 100:.1f}%",
            f"{r['avg_overall'] * 100:.1f}",
        ]
        cells += [f"{(r.get(f'avg_{a}', 0.0) or 0.0) * 100:.1f}" for a in AXES]
        cells += [f"{r['avg_hops']:.2f}", f"{r['avg_optimal_hops']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Score WikiBench results across multiple navigation axes."
    )
    parser.add_argument("paths", nargs="*", help="Result JSON files to score (default: results/*.json)")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Directory to scan for results")
    parser.add_argument("--format", choices=["all", "human", "table", "markdown", "json"], default="all",
                        help="Output format (default: all = human-readable + machine-readable JSON)")
    parser.add_argument("--per-run", action="store_true", help="Include per-run details in human/table/all output")
    args = parser.parse_args()

    report = build_report(args.paths or None, Path(args.results_dir))
    if not report["leaderboard"]:
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print("No results found to score.")
        return

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(format_markdown(report))
    elif args.format == "table":
        print(format_table(report))
        if args.per_run:
            print()
            print("Per-run details:")
            for r in report["per_run"]:
                print("\n".join(_human_run(r)))
    elif args.format == "human":
        print(format_human(report, per_run=args.per_run))
    else:  # all
        print(format_human(report, per_run=args.per_run))
        machine = {
            "leaderboard": report["leaderboard"],
            "per_run": report["per_run"] if args.per_run else [],
        }
        print("\n" + "=" * 78)
        print("Machine-readable JSON")
        print("=" * 78)
        print(json.dumps(machine, indent=2))


if __name__ == "__main__":
    main()
