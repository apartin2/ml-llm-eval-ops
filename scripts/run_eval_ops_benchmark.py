"""End-to-end benchmark for judge calibration, tabular/embedding drift, and CI/CD release gates."""

from __future__ import annotations

import json

import numpy as np

from eval_ops.drift import concept_drift_report, embedding_drift_report, tabular_drift_report
from eval_ops.gates import CandidateMetrics, GateThresholds, evaluate_release_gate
from eval_ops.judge import calibrate_and_audit_judge, evaluate_with_position_swap


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Judge Position-Bias Swap + Platt Calibration + Rogan-Gladen Prevalence Adjustment
    pairs = [(f"cand_{i}", f"base_{i}") for i in range(40)]

    def _biased_judge(a: str, b: str) -> str:
        # 25% of pairs exhibit first-position bias ("A" regardless of order)
        idx = int(a.split("_")[1]) if a.startswith("cand_") else int(b.split("_")[1])
        if idx % 4 == 0:
            return "A"
        return "A" if a.startswith("cand_") else "B"

    swap_summary = evaluate_with_position_swap(pairs, _biased_judge)

    # Simulated 400-sample human vs. lenient/overconfident judge audit
    n_j = 400
    human = rng.binomial(1, 0.62, size=n_j)
    # Judge has ~88% sensitivity, ~72% specificity, and overconfident raw probabilities
    raw_scores = np.where(
        human == 1,
        np.clip(rng.normal(0.82, 0.14, n_j), 0.05, 0.99),
        np.clip(rng.normal(0.42, 0.18, n_j), 0.01, 0.95),
    )
    judge_preds = (raw_scores >= 0.50).astype(int)
    judge_cal = calibrate_and_audit_judge(human, raw_scores, judge_preds)

    # 2. Tabular Data Drift + Embedding Drift + Concept Drift
    ref_feat = rng.normal(0.0, 1.0, 1000)
    cur_feat_ok = rng.normal(0.02, 1.02, 1000)
    cur_feat_shift = rng.normal(0.65, 1.25, 1000)

    ref_emb = rng.normal(0.0, 1.0, (120, 16))
    ref_emb /= np.linalg.norm(ref_emb, axis=1, keepdims=True)
    cur_emb_ok = rng.normal(0.0, 1.0, (120, 16))
    cur_emb_ok /= np.linalg.norm(cur_emb_ok, axis=1, keepdims=True)
    cur_emb_shift = rng.normal(0.35, 1.0, (120, 16))
    cur_emb_shift /= np.linalg.norm(cur_emb_shift, axis=1, keepdims=True)

    # Concept drift: P(X) unchanged, P(Y|X) shifts (probabilities become miscalibrated)
    y_ref = rng.binomial(1, 0.30, 500)
    p_ref = np.clip(np.where(y_ref == 1, rng.normal(0.65, 0.15, 500), rng.normal(0.20, 0.12, 500)), 0.01, 0.99)
    y_cur = rng.binomial(1, 0.45, 500)
    p_cur = np.clip(np.where(y_cur == 1, rng.normal(0.38, 0.18, 500), rng.normal(0.35, 0.18, 500)), 0.01, 0.99)

    drift_summary = {
        "tabular_stable": tabular_drift_report(ref_feat, cur_feat_ok),
        "tabular_shifted": tabular_drift_report(ref_feat, cur_feat_shift),
        "embedding_stable": embedding_drift_report(ref_emb, cur_emb_ok),
        "embedding_shifted": embedding_drift_report(ref_emb, cur_emb_shift),
        "concept_drift": concept_drift_report(y_ref, p_ref, y_cur, p_cur),
    }

    # 3. CI/CD Release Gates (Pass vs. Fail)
    base_pass = rng.binomial(1, 0.88, 200).tolist()
    good_cand = CandidateMetrics(
        baseline_passes=base_pass,
        candidate_passes=rng.binomial(1, 0.90, 200).tolist(),
        latencies_ms=rng.uniform(45, 180, 200).tolist(),
        cost_per_1k_usd=0.85,
        schema_valid_rate=1.0,
    )
    bad_cand = CandidateMetrics(
        baseline_passes=base_pass,
        candidate_passes=rng.binomial(1, 0.72, 200).tolist(),
        latencies_ms=rng.uniform(220, 680, 200).tolist(),
        cost_per_1k_usd=3.40,
        schema_valid_rate=0.95,
    )
    thresholds = GateThresholds()
    gates_summary = {
        "good_release": evaluate_release_gate(good_cand, thresholds).model_dump(),
        "blocked_release": evaluate_release_gate(bad_cand, thresholds).model_dump(),
    }

    print(
        json.dumps(
            {
                "position_swap_audit": swap_summary.__dict__,
                "judge_calibration": judge_cal,
                "drift_diagnostics": drift_summary,
                "ci_cd_gates": gates_summary,
            },
            indent=2,
        )
    )

    assert judge_cal["calibrated_ece"] < judge_cal["raw_ece"]
    assert drift_summary["tabular_shifted"]["status"] == "alert"
    assert drift_summary["embedding_shifted"]["drift_detected"] is True
    assert drift_summary["concept_drift"]["concept_drift_detected"] is True
    assert gates_summary["good_release"]["passed"] is True
    assert gates_summary["blocked_release"]["passed"] is False


if __name__ == "__main__":
    main()
