"""Zero-LLM inline guardrails and non-fine-tuning few-shot prompt optimization from chat logs."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_-])\d+(?:\.\d+)?%?")
_CITE_RE = re.compile(r"\[([A-Za-z0-9_.-]+)\]")


class InlineEvalReport(BaseModel):
    """Deterministic inline check results executed before returning a response."""

    passed: bool
    numeric_grounding_ok: bool
    citation_coverage_ok: bool
    relevance_score: float = Field(ge=0.0, le=1.0)
    relevance_ok: bool
    ungrounded_numbers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    latency_ms: float


def run_inline_checks(
    query: str,
    answer: str,
    evidence_texts: list[str],
    allowed_doc_ids: set[str],
    min_relevance: float = 0.08,
) -> InlineEvalReport:
    """Run <2ms deterministic grounding, citation, and TF-IDF relevance checks without an LLM."""
    t0 = time.perf_counter()

    evidence_blob = " ".join(evidence_texts)
    allowed_nums = set(_NUM_RE.findall(evidence_blob))
    answer_nums = _NUM_RE.findall(answer)
    ungrounded = [n for n in answer_nums if n not in allowed_nums]

    cited_ids = _CITE_RE.findall(answer)
    invalid_cites = [cid for cid in cited_ids if cid not in allowed_doc_ids]

    if evidence_texts:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([query + " " + evidence_blob, answer])
        rel = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    else:
        rel = 0.0

    num_ok = len(ungrounded) == 0
    cite_ok = len(invalid_cites) == 0
    rel_ok = rel >= min_relevance
    ms = round((time.perf_counter() - t0) * 1000, 3)

    return InlineEvalReport(
        passed=num_ok and cite_ok and rel_ok,
        numeric_grounding_ok=num_ok,
        citation_coverage_ok=cite_ok,
        relevance_score=round(rel, 4),
        relevance_ok=rel_ok,
        ungrounded_numbers=ungrounded,
        invalid_citations=invalid_cites,
        latency_ms=ms,
    )


@dataclass(frozen=True)
class ChatLogExemplar:
    """Audited Q&A pair from production logs used for dynamic few-shot prompt optimization."""

    question: str
    approved_answer: str
    category: str
    human_approved: bool = True


class FewShotPromptOptimizer:
    """Retrieve approved Q&A exemplars from chat logs in lieu of weight fine-tuning."""

    def __init__(self, logs: list[ChatLogExemplar]) -> None:
        self.approved = [row for row in logs if row.human_approved]
        if not self.approved:
            raise ValueError("At least one human_approved exemplar is required")
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._matrix = self._vectorizer.fit_transform([row.question for row in self.approved])

    def select_exemplars(self, query: str, top_k: int = 3) -> list[tuple[ChatLogExemplar, float]]:
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.approved[int(i)], round(float(sims[int(i)]), 4)) for i in top_idx]

    def build_prompt(self, query: str, system_instruction: str, top_k: int = 2) -> str:
        exemplars = self.select_exemplars(query, top_k=top_k)
        blocks = [system_instruction.strip(), "", "Approved reference examples:"]
        for ex, score in exemplars:
            blocks.append(f"- Q ({ex.category}, sim={score:.2f}): {ex.question}")
            blocks.append(f"  A: {ex.approved_answer}")
        blocks.extend(["", f"Current question: {query}", "Answer:"])
        return "\n".join(blocks)
