#!/usr/bin/env python3
"""
WikiBench Scoring
-----------------
Multi-axis scoring of LLM navigation traces against a ground-truth shortest path.

Axes (each normalized to 0..1):
  completion       1 if the target was reached, else 0
  hop_efficiency   optimal_hops / model_hops (only for successful runs)
  path_precision   fraction of the model's visited nodes that lie on the optimal path
  optimal_coverage fraction of optimal intermediate nodes visited by the model
  progress         average per-hop progress toward the target measured along the
                   optimal path (off-path nodes count as no progress)
  compliance       fraction of model attempts that produced a valid move
                   (penalizes retries, invalid output, and hallucinations)

`overall` is a weighted average of the available axes. Weights can be overridden
via the `weights` argument or the `WIKIBENCH_SCORE_WEIGHTS` environment variable
(format: "completion=0.3,hop_efficiency=0.25,...").

Legacy flat fields (`efficiency`, `percent_optimal`, `excess_hops`, ...) are
still returned for backwards compatibility.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_WEIGHTS: Dict[str, float] = {
    "completion": 0.30,
    "hop_efficiency": 0.25,
    "path_precision": 0.15,
    "optimal_coverage": 0.10,
    "progress": 0.10,
    "compliance": 0.10,
}

AXES = tuple(DEFAULT_WEIGHTS.keys())


def _norm_title(title: str) -> str:
    return (title or "").strip().replace("_", " ").lower()


def _norm_path(path: Optional[Iterable[str]]) -> List[str]:
    return [_norm_title(p) for p in (path or []) if p]


def get_weights(weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Merge default weights with env-var and/or explicit overrides."""
    merged = dict(DEFAULT_WEIGHTS)
    env_weights = os.getenv("WIKIBENCH_SCORE_WEIGHTS", "").strip()
    if env_weights:
        for part in env_weights.split(","):
            if "=" not in part:
                continue
            key, val = part.split("=", 1)
            key = key.strip()
            try:
                merged[key] = float(val)
            except ValueError:
                continue
    if weights:
        for key, val in weights.items():
            if key in merged:
                merged[key] = float(val)
    return merged


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value or 0.0))


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _compliance(summary: Dict[str, Any], trace: Optional[List[Dict[str, Any]]]) -> tuple[float, Dict[str, Any]]:
    """Return (rate, detail) where detail describes valid vs total attempts."""
    if trace:
        attempts = sum(len(s.get("model_raw_attempts") or []) for s in trace)
        valid_steps = sum(1 for s in trace if s.get("chosen"))
        rate = valid_steps / attempts if attempts else (1.0 if valid_steps else 0.0)
        return rate, {
            "valid_moves": valid_steps,
            "total_attempts": attempts,
            "invalid_attempts": max(0, attempts - valid_steps),
        }
    attempts = int(summary.get("total_attempts") or 0)
    invalid = int(summary.get("invalid_selections") or 0)
    if attempts:
        if summary.get("valid_selections") is not None:
            valid = int(summary["valid_selections"])
        else:
            # Older result files lack valid_selections. Derive the real count of
            # accepted moves from the visited path instead of attempts-invalid:
            # a STOP consumes an attempt but is not a valid move.
            visited = summary.get("visited") or []
            valid = max(0, len(visited) - 1)
            if summary.get("hops") is not None:
                valid = int(summary["hops"])
            valid = min(valid, attempts)
        return valid / attempts, {
            "valid_moves": valid,
            "total_attempts": attempts,
            "invalid_attempts": max(0, attempts - valid),
        }
    rate = 1.0 if summary.get("reached_target") else 0.0
    return rate, {"valid_moves": None, "total_attempts": None, "invalid_attempts": None}


def score_run(
    summary: Dict[str, Any],
    optimal: Optional[Dict[str, Any]] = None,
    trace: Optional[List[Dict[str, Any]]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute multi-axis metrics for a single run."""
    success = bool(summary.get("reached_target"))
    model_path = list(summary.get("visited") or [])
    model_hops = summary.get("hops")
    if model_hops is None:
        model_hops = max(0, len(model_path) - 1)

    optimal_path = None
    optimal_hops = None
    if optimal:
        optimal_path = optimal.get("path")
        optimal_hops = optimal.get("hops")
        if optimal_hops is None and optimal_path:
            optimal_hops = max(0, len(optimal_path) - 1)

    compliance_rate, compliance_detail = _compliance(summary, trace)
    metrics: Dict[str, Any] = {
        "success": success,
        "start": summary.get("start"),
        "target": summary.get("target"),
        "status": summary.get("status"),
        "model_hops": model_hops,
        "optimal_hops": optimal_hops,
        "excess_hops": None,
        "efficiency": None,
        "percent_optimal": None,
        "exact_path": None,
        "overlap_ratio": None,
        "optimal_coverage": None,
        "off_path_nodes": None,
        "compliance": round(compliance_rate, 4),
        "elapsed_sec": summary.get("elapsed_sec"),
        "sec_per_hop": None,
        "hop_detail": None,
        "precision_detail": None,
        "coverage_detail": None,
        "progress_detail": None,
        "compliance_detail": compliance_detail,
        "axes": {},
        "overall": 0.0,
        "score": 0.0,
    }

    if metrics["elapsed_sec"] is not None and model_hops:
        metrics["sec_per_hop"] = round(metrics["elapsed_sec"] / model_hops, 3)

    axes: Dict[str, Optional[float]] = {
        "completion": 1.0 if success else 0.0,
        "hop_efficiency": None,
        "path_precision": None,
        "optimal_coverage": None,
        "progress": None,
        "compliance": metrics["compliance"],
    }

    # --- Optimal-path-dependent axes ---
    if optimal_hops is not None:
        if success:
            efficiency = min(1.0, optimal_hops / model_hops) if model_hops > 0 else (
                1.0 if optimal_hops == 0 else 0.0
            )
            metrics["efficiency"] = round(efficiency, 4)
            metrics["percent_optimal"] = round(efficiency * 100, 2)
            metrics["excess_hops"] = model_hops - optimal_hops
            axes["hop_efficiency"] = efficiency
        else:
            metrics["efficiency"] = 0.0
            metrics["percent_optimal"] = 0.0
            axes["hop_efficiency"] = 0.0
        metrics["hop_detail"] = {
            "optimal_hops": optimal_hops,
            "model_hops": model_hops,
            "extra_hops": (model_hops - optimal_hops) if success else None,
            "efficiency_pct": round((metrics["efficiency"] or 0.0) * 100, 1),
        }

    if optimal_path:
        m_norm = _norm_path(model_path)
        o_norm = _norm_path(optimal_path)
        m_set, o_set = set(m_norm), set(o_norm)

        metrics["exact_path"] = m_norm == o_norm
        union = m_set | o_set
        metrics["overlap_ratio"] = (
            round(len(m_set & o_set) / len(union), 4) if union else 1.0
        )

        precision = len(m_set & o_set) / len(m_set) if m_set else 0.0
        axes["path_precision"] = precision
        metrics["precision_detail"] = {
            "on_optimal_path": len(m_set & o_set),
            "visited_pages": len(m_set),
            "precision_pct": round(precision * 100, 1),
        }

        intermediate = o_set - {o_norm[0], o_norm[-1]}
        coverage = (
            len(intermediate & m_set) / len(intermediate)
            if intermediate
            else (1.0 if success else 0.0)
        )
        metrics["optimal_coverage"] = round(coverage, 4)
        axes["optimal_coverage"] = coverage
        metrics["coverage_detail"] = {
            "optimal_intermediate_pages": len(intermediate),
            "visited_optimal_intermediate": len(intermediate & m_set),
            "coverage_pct": round(coverage * 100, 1),
        }

        metrics["off_path_nodes"] = len(m_set - o_set)

        # Per-hop progress along the optimal path.
        o_hops = optimal_hops if optimal_hops is not None else max(0, len(o_norm) - 1)
        if o_hops == 0:
            axes["progress"] = 1.0 if success else 0.0
            metrics["progress_detail"] = {
                "average_progress_per_hop_pct": 100.0 if success else 0.0,
                "hops_measured": 0,
            }
        else:
            idx_map = {title: i for i, title in enumerate(o_norm)}
            step_progress: List[float] = []
            for node in m_norm[1:]:
                j = idx_map.get(node)
                remaining = max(0, o_hops - j) if j is not None else o_hops
                step_progress.append((o_hops - remaining) / o_hops)
            axes["progress"] = _mean(step_progress) if step_progress else 0.0
            metrics["progress_detail"] = {
                "average_progress_per_hop_pct": round(axes["progress"] * 100, 1),
                "hops_measured": len(step_progress),
            }

    metrics["axes"] = {
        k: (round(v, 4) if v is not None else None) for k, v in axes.items()
    }

    # --- Weighted overall score over available axes ---
    weights = get_weights(weights)
    available = [(k, v) for k, v in axes.items() if v is not None]
    total_weight = sum(weights.get(k, 0.0) for k, _ in available)
    if total_weight > 0:
        overall = sum(weights.get(k, 0.0) * v for k, v in available) / total_weight
    else:
        overall = 0.0
    metrics["overall"] = round(_clamp(overall), 4)
    metrics["score"] = metrics["overall"]  # legacy alias

    return metrics


def aggregate_scores(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-run score dicts into benchmark-level statistics."""
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {
            "runs": 0,
            "successes": 0,
            "success_rate": 0.0,
            "avg_overall": 0.0,
            "avg_score": 0.0,
            **{f"avg_{axis}": 0.0 for axis in AXES},
            "avg_hops": 0.0,
            "avg_optimal_hops": 0.0,
            "avg_efficiency_successful": 0.0,
            "avg_percent_optimal_successful": 0.0,
        }

    successful = [r for r in rows if r.get("success")]

    def _mean_available(vals: Iterable[Optional[float]]) -> float:
        clean = [v for v in vals if v is not None]
        return round(_mean(clean), 4) if clean else 0.0

    hops = [r["model_hops"] for r in rows if r.get("model_hops") is not None]
    opt_hops = [r["optimal_hops"] for r in rows if r.get("optimal_hops") is not None]

    result: Dict[str, Any] = {
        "runs": n,
        "successes": len(successful),
        "success_rate": round(len(successful) / n, 4),
        "avg_overall": _mean_available([r.get("overall") for r in rows]),
        "avg_hops": _mean_available(hops),
        "avg_optimal_hops": _mean_available(opt_hops),
        "avg_efficiency_successful": _mean_available(
            [r.get("efficiency") for r in successful]
        ),
        "avg_percent_optimal_successful": _mean_available(
            [r.get("percent_optimal") for r in successful]
        ),
    }
    result["avg_score"] = result["avg_overall"]

    for axis in AXES:
        result[f"avg_{axis}"] = _mean_available(
            [(r.get("axes") or {}).get(axis) for r in rows]
        )

    extra_hops = [
        r["excess_hops"] for r in rows
        if r.get("success") and r.get("excess_hops") is not None
    ]
    result["avg_extra_hops_successful"] = (
        round(_mean(extra_hops), 2) if extra_hops else None
    )

    elapsed = [r["elapsed_sec"] for r in rows if r.get("elapsed_sec") is not None]
    result["avg_elapsed_sec"] = round(_mean(elapsed), 2) if elapsed else 0.0
    return result


def format_axes_100(axes: Dict[str, Optional[float]]) -> Dict[str, float]:
    """Convert a run's 0..1 axes to rounded 0..100 values for display."""
    return {
        k: round((v or 0.0) * 100, 1)
        for k, v in axes.items()
    }
