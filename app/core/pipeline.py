"""End-to-end query pipeline.

  1. PHI redact the user question.
  2. Triage for emergencies / out-of-scope -> short-circuit if needed.
  3. Hybrid retrieve top-k context.
  4. Build prompt, call LLM.
  5. Grounding check on the answer.
  6. Audit log; return structured response.

The Answer object carries everything the UI/API needs: the text, the
citations, grounding score, and any safety flags.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any

from app.core.audit import log_event
from app.core.config import settings
from app.core.llm import get_llm
from app.core.prompt import SYSTEM_PROMPT, build_user_prompt
from app.retrieval.hybrid import get_retriever, RetrievedChunk
from app.safety.grounding import check_grounding, GroundingReport
from app.safety.phi import get_redactor
from app.safety.triage import triage, EMERGENCY_RESPONSE, OUT_OF_SCOPE_RESPONSE


@dataclass
class Citation:
    index: int
    source: str
    title: str
    section: str
    snippet: str
    chunk_id: str
    rerank_score: float | None = None


@dataclass
class Answer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    is_emergency: bool = False
    is_out_of_scope: bool = False
    grounding_score: float = 1.0
    unsupported_sentences: list[str] = field(default_factory=list)
    redaction_counts: dict[str, int] = field(default_factory=dict)
    provider: str = settings.llm_provider

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["citations"] = [asdict(c) for c in self.citations]
        return d


def _retrieved_to_citations(retrieved: list[RetrievedChunk]) -> list[Citation]:
    cites: list[Citation] = []
    for i, r in enumerate(retrieved, start=1):
        c = r.chunk
        cites.append(
            Citation(
                index=i,
                source=c.source,
                title=c.title,
                section=c.section,
                snippet=c.text[:400] + ("..." if len(c.text) > 400 else ""),
                chunk_id=c.chunk_id,
                rerank_score=r.rerank_score,
            )
        )
    return cites


def answer_question(question: str) -> Answer:
    if not question or not question.strip():
        return Answer(answer="Please enter a question.")

    # 1. PHI redaction
    redaction = (
        get_redactor().redact(question)
        if settings.enable_phi_redaction
        else None
    )
    safe_question = redaction.redacted_text if redaction else question
    redaction_counts = redaction.counts if redaction else {}

    # 2. Triage
    t = triage(safe_question)
    if t.is_emergency:
        log_event("emergency", {"category": t.emergency_category, "redactions": redaction_counts})
        return Answer(
            answer=EMERGENCY_RESPONSE,
            is_emergency=True,
            redaction_counts=redaction_counts,
        )
    if t.is_out_of_scope:
        log_event("out_of_scope", {"redactions": redaction_counts})
        return Answer(
            answer=OUT_OF_SCOPE_RESPONSE,
            is_out_of_scope=True,
            redaction_counts=redaction_counts,
        )

    # 3. Retrieve
    retriever = get_retriever()
    retrieved = retriever.search(safe_question)
    if not retrieved:
        return Answer(
            answer=(
                "I couldn't find anything relevant in the indexed sources. "
                "Try rephrasing the question, or add more documents to the corpus."
            ),
            redaction_counts=redaction_counts,
        )

    # 4. Generate
    llm = get_llm()
    user_prompt = build_user_prompt(safe_question, retrieved)
    raw_answer = llm.generate(SYSTEM_PROMPT, user_prompt).strip()

    # 5. Grounding
    report: GroundingReport = check_grounding(raw_answer, [r.chunk.text for r in retrieved])
    unsupported = [c.sentence for c in report.sentences if not c.supported]

    citations = _retrieved_to_citations(retrieved)
    log_event(
        "answer",
        {
            "redactions": redaction_counts,
            "n_retrieved": len(retrieved),
            "grounding_score": round(report.overall_score, 3),
            "unsupported_count": report.unsupported_count,
        },
    )

    return Answer(
        answer=raw_answer,
        citations=citations,
        grounding_score=round(report.overall_score, 3),
        unsupported_sentences=unsupported,
        redaction_counts=redaction_counts,
    )
