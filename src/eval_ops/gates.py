"""CI/CD regression gates for non-deterministic ML + LLM pipelines."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field


class GateThresholds(BaseModel):
    max_pass_rate_drop: float = Field(default=0.03, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=500.0, gt=0.0)
    max_cost_per_1k_usd: float = Field(default=2.50, ge=0.0)
    min_schema_valid_rate: float = Field(default=0.99, ge=0.0, le=1.0)


class CandidateMetrics(BaseModel):
    baseline_passes: list[int]
    candidate_passes: list[int]
    latencies_ms: list[float]
    cost_per_1k_usd: float = Field(ge=0.0)
    schema_valid_rate: float = Field(ge=0.0, le=1.0)


class RegressionGateReport(BaseModel):
    passed: bool
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    delta_ci95_low: float
    delta_ci95_high: float
    p95_latency_ms: float
    cost_per_1k_usd: float
    schema_valid_rate: float
    violations: list[str]


def evaluate_release_gate(
    metrics: CandidateMetrics,
    thresholds: GateThresholds,
    n_boot: int = 500,
    seed: int = 42,
) -> RegressionGateReport:
    """Block release if paired-bootstrap quality regresses or latency/cost/schema budgets fail."""
    base = np.asarray(metrics.baseline_passes, dtype=float)
    cand = np.asarray(metrics.candidate_passes, dtype=float)
    if len(base) != len(cand) or len(base) == 0:
        raise ValueError("baseline_passes and candidate_passes must be equal non-empty length")

    rng = np.random.default_rng(seed)
    n = len(base)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = float(np.mean(cand[idx]) - np.mean(base[idx]))

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    base_rate = float(np.mean(base))
    cand_rate = float(np.mean(cand))
    delta = cand_rate - base_rate

    lat_sorted = sorted(metrics.latencies_ms)
    p95 = float(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))])

    violations: list[str] = []
    if ci_low < -thresholds.max_pass_rate_drop:
        violations.append(
            f"Paired pass-rate delta 95% CI lower bound ({ci_low:+.3f}) < -{thresholds.max_pass_rate_drop:.3f}"
        )
    if p95 > thresholds.max_p95_latency_ms:
        violations.append(f"p95 latency ({p95:.1f} ms) > {thresholds.max_p95_latency_ms:.1f} ms")
    if metrics.cost_per_1k_usd > thresholds.max_cost_per_1k_usd:
        violations.append(f"cost/1k (${metrics.cost_per_1k_usd:.2f}) > ${thresholds.max_cost_per_1k_usd:.2f}")
    if metrics.schema_valid_rate < thresholds.min_schema_valid_rate:
        violations.append(
            f"schema_valid_rate ({metrics.schema_valid_rate:.3f}) < {thresholds.min_schema_valid_rate:.3f}"
        )

    return RegressionGateReport(
        passed=len(violations) == 0,
        baseline_pass_rate=round(base_rate, 4),
        candidate_pass_rate=round(cand_rate, 4),
        pass_rate_delta=round(delta, 4),
        delta_ci95_low=round(ci_low, 4),
        delta_ci95_high=round(ci_high, 4),
        p95_latency_ms=round(p95, 2),
        cost_per_1k_usd=round(metrics.cost_per_1k_usd, 3),
        schema_valid_rate=round(metrics.schema_valid_rate, 4),
        violations=violations,
    )
