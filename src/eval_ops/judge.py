"""Calibrated LLM-as-a-Judge: position-bias swap checks, Cohen's kappa, and Rogan-Gladen correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score

Verdict = Literal["A", "B", "tie"]


@dataclass
class SwapEvalSummary:
    """Position-bias audit across pairwise A/B comparisons."""

    total_pairs: int
    consistent_pairs: int
    position_consistency_rate: float
    win_rate_a: float
    win_rate_b: float
    tie_or_inconsistent_rate: float


def evaluate_with_position_swap(
    pairs: list[tuple[str, str]],
    judge_fn: Callable[[str, str], Verdict],
) -> SwapEvalSummary:
    """Run every (A, B) pair in both orders (A, B) and (B, A) to detect position bias."""
    consistent = 0
    wins_a = wins_b = 0
    for a, b in pairs:
        v_ab = judge_fn(a, b)
        v_ba = judge_fn(b, a)
        flipped_ba: Verdict = "B" if v_ba == "A" else ("A" if v_ba == "B" else "tie")
        if v_ab == flipped_ba:
            consistent += 1
            if v_ab == "A":
                wins_a += 1
            elif v_ab == "B":
                wins_b += 1

    n = max(1, len(pairs))
    return SwapEvalSummary(
        total_pairs=len(pairs),
        consistent_pairs=consistent,
        position_consistency_rate=round(consistent / n, 4),
        win_rate_a=round(wins_a / n, 4),
        win_rate_b=round(wins_b / n, 4),
        tie_or_inconsistent_rate=round((len(pairs) - wins_a - wins_b) / n, 4),
    )


def rogan_gladen_prevalence(raw_pass_rate: float, sensitivity: float, specificity: float) -> float:
    """Correct a biased binary judge's raw pass rate using its sensitivity & specificity."""
    denom = sensitivity + specificity - 1.0
    if denom <= 1e-6:
        raise ValueError("Judge sensitivity + specificity must exceed 1.0 for Rogan-Gladen adjustment")
    adjusted = (raw_pass_rate + specificity - 1.0) / denom
    return float(np.clip(adjusted, 0.0, 1.0))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_p >= lo) & (y_p <= hi if hi == 1.0 else y_p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(y_p[mask])))
    return float(ece)


def calibrate_and_audit_judge(
    human_labels: np.ndarray,
    judge_scores: np.ndarray,
    judge_preds: np.ndarray,
    cal_fraction: float = 0.40,
) -> dict[str, float]:
    """Audit human-judge agreement (kappa), Platt-calibrate scores, and apply Rogan-Gladen correction."""
    y = np.asarray(human_labels, dtype=int)
    s = np.asarray(judge_scores, dtype=float)
    p = np.asarray(judge_preds, dtype=int)

    split = max(20, int(round(cal_fraction * len(y))))
    y_cal, s_cal, p_cal = y[:split], s[:split], p[:split]
    y_eval, s_eval, p_eval = y[split:], s[split:], p[split:]

    # Estimate judge sensitivity/specificity strictly on the calibration split
    tp = int(np.sum((p_cal == 1) & (y_cal == 1)))
    fn = int(np.sum((p_cal == 0) & (y_cal == 1)))
    tn = int(np.sum((p_cal == 0) & (y_cal == 0)))
    fp = int(np.sum((p_cal == 1) & (y_cal == 0)))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)

    platt = LogisticRegression(C=10.0, max_iter=500).fit(s_cal.reshape(-1, 1), y_cal)
    cal_probs = platt.predict_proba(s_eval.reshape(-1, 1))[:, 1]

    raw_rate = float(np.mean(p_eval))
    adj_rate = rogan_gladen_prevalence(raw_rate, sens, spec)
    true_rate = float(np.mean(y_eval))

    return {
        "eval_samples": len(y_eval),
        "cohen_kappa": round(float(cohen_kappa_score(y_eval, p_eval)), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "raw_judge_pass_rate": round(raw_rate, 4),
        "rogan_gladen_adjusted_rate": round(adj_rate, 4),
        "true_human_pass_rate": round(true_rate, 4),
        "raw_brier": round(float(brier_score_loss(y_eval, np.clip(s_eval, 0.0, 1.0))), 4),
        "calibrated_brier": round(float(brier_score_loss(y_eval, cal_probs)), 4),
        "raw_ece": round(expected_calibration_error(y_eval, np.clip(s_eval, 0.0, 1.0)), 4),
        "calibrated_ece": round(expected_calibration_error(y_eval, cal_probs), 4),
    }
