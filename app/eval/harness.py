"""Evaluation harness for MedGuide.

Two layers:
  1. Retrieval metrics (gold-standard chunk-level): recall@k, MRR.
  2. Generation metrics (LLM-judged or lexical proxy): faithfulness,
     answer relevance, citation accuracy.

The eval set is a curated JSONL with: question, expected_source_files,
expected_answer_keywords. Lightweight by design so it runs anywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.pipeline import answer_question
from app.retrieval.hybrid import get_retriever


@dataclass
class EvalQuestion:
    question: str
    expected_sources: list[str]   # filenames considered relevant
    expected_keywords: list[str]  # phrases that should appear in a good answer

    @classmethod
    def from_dict(cls, d: dict) -> "EvalQuestion":
        return cls(
            question=d["question"],
            expected_sources=d.get("expected_sources", []),
            expected_keywords=d.get("expected_keywords", []),
        )


def load_eval_set(path: Path | None = None) -> list[EvalQuestion]:
    path = path or (settings.eval_dir / "questions.jsonl")
    if not path.exists():
        raise FileNotFoundError(f"Eval set not found: {path}")
    out: list[EvalQuestion] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(EvalQuestion.from_dict(json.loads(line)))
    return out


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int) -> float:
    if not expected_sources:
        return 1.0
    top = retrieved_sources[:k]
    hits = sum(1 for s in expected_sources if s in top)
    return hits / len(expected_sources)


def reciprocal_rank(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    for i, src in enumerate(retrieved_sources, start=1):
        if src in expected_sources:
            return 1.0 / i
    return 0.0


def faithfulness_proxy(answer: str, context_text: str) -> float:
    """Token-overlap proxy for faithfulness. Real systems use LLM-as-judge.

    We compute the share of content tokens in the answer that appear in
    the concatenated retrieved context. High score => answer's vocabulary
    is grounded in retrieved sources.
    """
    import re
    tok = re.compile(r"[A-Za-z0-9]+")
    stop = {
        "the","a","an","is","are","was","were","be","this","that","of","to",
        "and","or","in","on","for","with","as","by","it","its","you","your",
        "may","can","should","also","but","if","not","no","yes","please",
    }
    a_tokens = [t.lower() for t in tok.findall(answer) if t.lower() not in stop and len(t) > 2]
    c_tokens = {t.lower() for t in tok.findall(context_text) if t.lower() not in stop and len(t) > 2}
    if not a_tokens:
        return 1.0
    hits = sum(1 for t in a_tokens if t in c_tokens)
    return hits / len(a_tokens)


def answer_keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    a = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in a)
    return hits / len(expected_keywords)


def run_eval(eval_path: Path | None = None, output_path: Path | None = None) -> dict[str, Any]:
    questions = load_eval_set(eval_path)
    retriever = get_retriever()

    per_question: list[dict] = []
    sum_r5, sum_r10, sum_mrr, sum_faith, sum_kw = 0.0, 0.0, 0.0, 0.0, 0.0

    for eq in questions:
        # Retrieval
        retrieved = retriever.search(eq.question, top_k=10)
        retrieved_sources = [r.chunk.source for r in retrieved]
        r5 = recall_at_k(retrieved_sources, eq.expected_sources, 5)
        r10 = recall_at_k(retrieved_sources, eq.expected_sources, 10)
        mrr = reciprocal_rank(retrieved_sources, eq.expected_sources)

        # Generation
        ans = answer_question(eq.question)
        ctx = " ".join(c.snippet for c in ans.citations)
        faith = faithfulness_proxy(ans.answer, ctx) if ctx else 0.0
        kw_recall = answer_keyword_recall(ans.answer, eq.expected_keywords)

        per_question.append({
            "question": eq.question,
            "recall@5": round(r5, 3),
            "recall@10": round(r10, 3),
            "mrr": round(mrr, 3),
            "faithfulness": round(faith, 3),
            "answer_relevance": round(kw_recall, 3),
            "grounding_score": ans.grounding_score,
            "n_citations": len(ans.citations),
            "retrieved_sources": retrieved_sources[:5],
        })
        sum_r5 += r5; sum_r10 += r10; sum_mrr += mrr
        sum_faith += faith; sum_kw += kw_recall

    n = max(1, len(questions))
    summary = {
        "n_questions": len(questions),
        "retrieval": {
            "recall_at_5": sum_r5 / n,
            "recall_at_10": sum_r10 / n,
            "mrr_at_10": sum_mrr / n,
        },
        "generation": {
            "faithfulness": sum_faith / n,
            "answer_relevance": sum_kw / n,
        },
        "per_question": per_question,
    }

    output_path = output_path or (settings.eval_dir / "results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2))
    return summary
