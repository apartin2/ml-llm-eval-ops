"""Non-fine-tuning system improvement: DSPy-style prompt search vs. classical TF-IDF + Bayesian NLP."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class PromptCandidate:
    """Discrete instruction + few-shot demo count candidate evaluated during prompt optimization."""

    name: str
    instruction: str
    top_k_demos: int


@dataclass
class OptimizationResult:
    """Best candidate selected strictly on the dev split, plus held-out test metrics."""

    best_candidate: str
    dev_accuracy: float
    test_accuracy: float
    test_macro_f1: float
    p50_latency_ms: float


def dspy_style_prompt_search(
    candidates: list[PromptCandidate],
    dev_queries: list[str],
    dev_labels: list[str],
    test_queries: list[str],
    test_labels: list[str],
    predict_fn: Callable[[PromptCandidate, str], str],
) -> tuple[OptimizationResult, list[dict]]:
    """Select the best instruction + few-shot config on dev, then evaluate once on held-out test."""
    dev_scores: list[dict] = []
    best_cand = candidates[0]
    best_dev_acc = -1.0

    for cand in candidates:
        preds = [predict_fn(cand, q) for q in dev_queries]
        acc = float(accuracy_score(dev_labels, preds))
        dev_scores.append({"candidate": cand.name, "top_k_demos": cand.top_k_demos, "dev_accuracy": round(acc, 4)})
        if acc > best_dev_acc:
            best_dev_acc = acc
            best_cand = cand

    latencies: list[float] = []
    test_preds: list[str] = []
    for q in test_queries:
        t0 = time.perf_counter()
        test_preds.append(predict_fn(best_cand, q))
        latencies.append((time.perf_counter() - t0) * 1000)

    res = OptimizationResult(
        best_candidate=best_cand.name,
        dev_accuracy=round(best_dev_acc, 4),
        test_accuracy=round(float(accuracy_score(test_labels, test_preds)), 4),
        test_macro_f1=round(float(f1_score(test_labels, test_preds, average="macro")), 4),
        p50_latency_ms=round(float(np.median(latencies)), 4),
    )
    return res, dev_scores


def benchmark_classical_nlp_router(
    train_texts: list[str],
    train_labels: list[str],
    test_texts: list[str],
    test_labels: list[str],
) -> dict[str, float]:
    """Train and benchmark a TF-IDF (1-2 gram) + ComplementNB classifier as a zero-LLM offload."""
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("nb", ComplementNB(alpha=0.5)),
        ]
    )
    t_fit0 = time.perf_counter()
    pipe.fit(train_texts, train_labels)
    fit_ms = round((time.perf_counter() - t_fit0) * 1000, 3)

    latencies: list[float] = []
    preds: list[str] = []
    for text in test_texts:
        t0 = time.perf_counter()
        preds.append(str(pipe.predict([text])[0]))
        latencies.append((time.perf_counter() - t0) * 1000)

    return {
        "fit_ms": fit_ms,
        "test_accuracy": round(float(accuracy_score(test_labels, preds)), 4),
        "test_macro_f1": round(float(f1_score(test_labels, preds, average="macro")), 4),
        "p50_latency_ms": round(float(np.median(latencies)), 4),
    }
