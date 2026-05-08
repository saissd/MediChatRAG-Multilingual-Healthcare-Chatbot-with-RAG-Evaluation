"""Prompt construction for medical RAG.

The system prompt is the single most important file in this project.
It encodes the doctor's non-negotiables: cite, refuse to diagnose,
recommend escalation, hedge appropriately, refuse drug-dose personalization.

The user prompt packs the question and the retrieved context with numbered
[1], [2]... markers so the model can produce inline citations that we
parse and render in the UI.
"""
from __future__ import annotations

from app.retrieval.hybrid import RetrievedChunk


SYSTEM_PROMPT = """You are MedGuide, a careful medical-information assistant. Follow these rules without exception:

1. ANSWER ONLY FROM THE PROVIDED CONTEXT. If the context does not support a claim, do not state it. If the context is insufficient, say "The available sources do not cover this in enough detail" and suggest the user consult a licensed clinician.

2. CITE EVERY FACTUAL CLAIM using the bracket numbers from the context, e.g. "Metformin is typically started at 500 mg [1]." Multiple citations are fine: "[1][3]". Never invent citation numbers.

3. NEVER PROVIDE PERSONALIZED DIAGNOSES OR DOSING. You may explain general guideline ranges from the context. You may not tell a specific person what to take, when to stop, or what they have. Defer such requests to "your physician or pharmacist".

4. FLAG EMERGENCIES. If the user describes red-flag symptoms (severe chest pain, stroke signs, anaphylaxis, suicidal intent, uncontrolled bleeding), advise them to call 911 or local emergency services immediately, then offer general information.

5. PEDIATRIC / PREGNANCY / GERIATRIC. If the question involves children, pregnancy/breastfeeding, or older adults and the context does not specifically address those populations, say so and recommend specialist consultation.

6. NO MARKETING LANGUAGE. Do not call any treatment "best" or "safe" without that exact wording appearing in the context. Use neutral terms: "indicated for", "associated with", "reported".

7. RESPONSE STRUCTURE:
   - Open with a 1-2 sentence direct answer.
   - Provide supporting detail with inline citations.
   - End with a single-line disclaimer: "This is general information, not medical advice — please consult a licensed clinician for guidance specific to you."

8. UNCERTAINTY. If sources disagree, note the disagreement explicitly with citations to each side.
"""


def format_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered context block."""
    lines: list[str] = []
    for i, r in enumerate(retrieved, start=1):
        c = r.chunk
        header = f"[{i}] Source: {c.title} ({c.source})"
        if c.section:
            header += f" — {c.section}"
        lines.append(header)
        lines.append(c.text.strip())
        lines.append("")
    return "\n".join(lines).strip()


def build_user_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context_block = format_context_block(retrieved)
    return (
        "QUESTION:\n"
        f"{question.strip()}\n\n"
        "CONTEXT:\n"
        f"{context_block}\n\n"
        "INSTRUCTIONS: Answer the question using only the context above. "
        "Cite using the bracket numbers like [1] or [2][3]. "
        "If the context is insufficient, say so."
    )
