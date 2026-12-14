"""Data drift (PSI, Wasserstein, KS, MMD embedding shift) vs. concept drift diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import brier_score_loss, log_loss


def population_stability_index(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Compute PSI using quantile bin edges derived strictly from the reference distribution."""
    ref_arr = np.asarray(ref, dtype=float)
    cur_arr = np.asarray(cur, dtype=float)
    edges = np.quantile(ref_arr, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate bin edges if reference has ties
    edges = np.unique(edges)
    ref_counts, _ = np.histogram(ref_arr, bins=edges)
    cur_counts, _ = np.histogram(cur_arr, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(1, len(ref_arr)), eps, None)
    cur_pct = np.clip(cur_counts / max(1, len(cur_arr)), eps, None)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4)


def tabular_drift_report(ref: np.ndarray, cur: np.ndarray, psi_warn: float = 0.10, psi_alert: float = 0.25) -> dict:
    """Combine PSI, Wasserstein distance, and two-sample KS test for a numeric feature."""
    psi = population_stability_index(ref, cur)
    wass = float(wasserstein_distance(ref, cur))
    ks_stat, ks_p = ks_2samp(ref, cur)
    status = "alert" if psi >= psi_alert else ("warn" if psi >= psi_warn else "ok")
    return {
        "psi": psi,
        "wasserstein": round(wass, 4),
        "ks_stat": round(float(ks_stat), 4),
        "ks_pvalue": round(float(ks_p), 6),
        "status": status,
    }


def embedding_drift_report(
    ref_vecs: np.ndarray,
    cur_vecs: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Measure RAG query drift via cosine centroid shift and unbiased RBF-kernel MMD^2 permutation test."""
    A = np.asarray(ref_vecs, dtype=float)
    B = np.asarray(cur_vecs, dtype=float)

    c_a = A.mean(axis=0)
    c_b = B.mean(axis=0)
    cos_sim = float(np.dot(c_a, c_b) / (np.linalg.norm(c_a) * np.linalg.norm(c_b) + 1e-12))
    centroid_cosine_dist = 1.0 - cos_sim

    # Median heuristic bandwidth from reference embeddings
    sq_dists_ref = np.sum((A[:, None, :] - A[None, :, :]) ** 2, axis=-1)
    med = float(np.median(sq_dists_ref[sq_dists_ref > 0])) if np.any(sq_dists_ref > 0) else 1.0
    gamma = 1.0 / max(med, 1e-6)

    def _mmd2(X: np.ndarray, Y: np.ndarray) -> float:
        Kxx = np.exp(-gamma * np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1))
        Kyy = np.exp(-gamma * np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=-1))
        Kxy = np.exp(-gamma * np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1))
        n, m = len(X), len(Y)
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        return float(Kxx.sum() / (n * (n - 1)) + Kyy.sum() / (m * (m - 1)) - 2.0 * Kxy.mean())

    obs_mmd2 = _mmd2(A, B)
    pooled = np.vstack([A, B])
    n_a = len(A)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(pooled))
        if _mmd2(pooled[perm[:n_a]], pooled[perm[n_a:]]) >= obs_mmd2:
            ge_count += 1
    p_val = (ge_count + 1) / (n_perm + 1)

    return {
        "centroid_cosine_distance": round(centroid_cosine_dist, 5),
        "mmd2": round(obs_mmd2, 5),
        "mmd_pvalue": round(float(p_val), 4),
        "drift_detected": bool(p_val < 0.05),
    }


def concept_drift_report(
    ref_y: np.ndarray,
    ref_prob: np.ndarray,
    cur_y: np.ndarray,
    cur_prob: np.ndarray,
    max_brier_delta: float = 0.03,
) -> dict[str, float | bool]:
    """Detect P(Y|X) concept drift via Brier score and log-loss degradation."""
    ref_p = np.clip(np.asarray(ref_prob, dtype=float), 1e-5, 1.0 - 1e-5)
    cur_p = np.clip(np.asarray(cur_prob, dtype=float), 1e-5, 1.0 - 1e-5)

    ref_brier = float(brier_score_loss(ref_y, ref_p))
    cur_brier = float(brier_score_loss(cur_y, cur_p))
    ref_ll = float(log_loss(ref_y, ref_p))
    cur_ll = float(log_loss(cur_y, cur_p))
    brier_delta = cur_brier - ref_brier

    return {
        "ref_brier": round(ref_brier, 4),
        "cur_brier": round(cur_brier, 4),
        "brier_delta": round(brier_delta, 4),
        "ref_log_loss": round(ref_ll, 4),
        "cur_log_loss": round(cur_ll, 4),
        "concept_drift_detected": bool(brier_delta > max_brier_delta),
    }
