"""Unit and integration tests for judge calibration, drift detection, and CI/CD gates."""

from __future__ import annotations

import numpy as np

from eval_ops.drift import concept_drift_report, embedding_drift_report, tabular_drift_report
from eval_ops.gates import CandidateMetrics, GateThresholds, evaluate_release_gate
from eval_ops.judge import calibrate_and_audit_judge, evaluate_with_position_swap, rogan_gladen_prevalence


def test_position_swap_detects_bias():
    pairs = [("a1", "b1"), ("a2", "b2"), ("a3", "b3"), ("a4", "b4")]

    def always_first(x: str, y: str) -> str:
        return "A"

    rep = evaluate_with_position_swap(pairs, always_first)
    assert rep.position_consistency_rate == 0.0
    assert rep.win_rate_a == 0.0


def test_rogan_gladen_and_platt_calibration():
    # Suppose true pass rate is 0.60, judge has sens=0.90, spec=0.70 -> raw = 0.60*0.90 + 0.40*0.30 = 0.66
    adj = rogan_gladen_prevalence(0.66, sensitivity=0.90, specificity=0.70)
    assert abs(adj - 0.60) < 1e-6

    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.60, 400)
    scores = np.where(y == 1, np.clip(rng.normal(0.84, 0.12, 400), 0.01, 0.99), np.clip(rng.normal(0.45, 0.16, 400), 0.01, 0.99))
    preds = (scores >= 0.50).astype(int)
    rep = calibrate_and_audit_judge(y, scores, preds)
    assert rep["calibrated_ece"] < rep["raw_ece"]
    assert rep["cohen_kappa"] > 0.30


def test_tabular_embedding_and_concept_drift():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, 600)
    same = rng.normal(0.0, 1.0, 600)
    shifted = rng.normal(0.8, 1.2, 600)

    assert tabular_drift_report(ref, same)["status"] == "ok"
    assert tabular_drift_report(ref, shifted)["status"] == "alert"

    e_ref = rng.normal(0.0, 1.0, (80, 12))
    e_same = rng.normal(0.0, 1.0, (80, 12))
    e_shift = rng.normal(0.5, 1.0, (80, 12))
    assert embedding_drift_report(e_ref, e_same, n_perm=100)["drift_detected"] is False
    assert embedding_drift_report(e_ref, e_shift, n_perm=100)["drift_detected"] is True

    y_ref = rng.binomial(1, 0.3, 300)
    p_ref = np.where(y_ref == 1, 0.75, 0.20)
    y_cur = rng.binomial(1, 0.5, 300)
    p_cur = np.where(y_cur == 1, 0.35, 0.40)
    assert concept_drift_report(y_ref, p_ref, y_cur, p_cur)["concept_drift_detected"] is True


def test_release_gate_blocks_regressions_and_allows_clean_release():
    base = [1] * 90 + [0] * 10
    good = CandidateMetrics(
        baseline_passes=base,
        candidate_passes=[1] * 92 + [0] * 8,
        latencies_ms=[100.0] * 100,
        cost_per_1k_usd=1.10,
        schema_valid_rate=1.0,
    )
    bad = CandidateMetrics(
        baseline_passes=base,
        candidate_passes=[1] * 70 + [0] * 30,
        latencies_ms=[600.0] * 100,
        cost_per_1k_usd=4.00,
        schema_valid_rate=0.95,
    )
    th = GateThresholds()
    assert evaluate_release_gate(good, th).passed is True
    bad_rep = evaluate_release_gate(bad, th)
    assert bad_rep.passed is False
    assert len(bad_rep.violations) == 4
