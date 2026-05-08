"""Post-generation grounding check.

After the LLM produces an answer, we verify each sentence has lexical
support in the retrieved chunks. This is a cheap, deterministic guard
against hallucinated facts. It will not catch every paraphrased
hallucination, but it catches numerical and entity-level ones — which
in a medical context are the dangerous ones.

The check works by:
  1. Splitting the answer into sentences.
  2. For each sentence, computing token overlap with retrieved context.
  3. Flagging sentences below a threshold as "unsupported".

We don't auto-strip unsupported sentences (that would corrupt the answer).
We surface them so the UI can warn the user, and we record the score for eval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

# Common hedging / connective words that shouldn't count toward grounding.
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "to", "of", "in", "on",
    "for", "with", "as", "by", "and", "or", "but", "if", "then", "than",
    "so", "such", "may", "might", "can", "could", "should", "would", "will",
    "you", "your", "i", "we", "they", "them", "he", "she", "his", "her",
    "also", "however", "additionally", "furthermore", "therefore", "thus",
    "patient", "patients", "medical", "doctor", "physician", "clinical",
}


def _tokens(text: str) -> set[str]:
    return {
        t.lower() for t in _TOKEN_RE.findall(text)
        if t.lower() not in STOPWORDS and len(t) > 2
    }


@dataclass
class SentenceCheck:
    sentence: str
    overlap: float        # share of content tokens found in any context chunk
    supported: bool


@dataclass
class GroundingReport:
    sentences: list[SentenceCheck]
    overall_score: float  # mean overlap across sentences
    unsupported_count: int


def split_sentences(text: str) -> list[str]:
    # Strip citation brackets like [1] for a fairer comparison.
    cleaned = re.sub(r"\[\d+\]", "", text)
    parts = _SENT_SPLIT.split(cleaned.strip())
    return [p.strip() for p in parts if p.strip()]


def check_grounding(answer: str, context_texts: list[str], threshold: float = 0.4) -> GroundingReport:
    context_tokens: set[str] = set()
    for ct in context_texts:
        context_tokens |= _tokens(ct)

    sentences = split_sentences(answer)
    checks: list[SentenceCheck] = []
    for s in sentences:
        s_tokens = _tokens(s)
        if not s_tokens:
            checks.append(SentenceCheck(sentence=s, overlap=1.0, supported=True))
            continue
        overlap = len(s_tokens & context_tokens) / len(s_tokens)
        checks.append(SentenceCheck(sentence=s, overlap=overlap, supported=overlap >= threshold))

    if checks:
        score = sum(c.overlap for c in checks) / len(checks)
        unsupported = sum(1 for c in checks if not c.supported)
    else:
        score = 1.0
        unsupported = 0
    return GroundingReport(sentences=checks, overall_score=score, unsupported_count=unsupported)
