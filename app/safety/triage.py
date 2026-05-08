"""Clinical guardrails.

Two mechanisms:
  1. Emergency keyword triage — if the query mentions a red-flag symptom,
     return an emergency notice instead of (or alongside) the RAG answer.
  2. Out-of-scope detection — flag requests for definitive diagnosis,
     specific personalized dosing, or prescription decisions, which a
     general-purpose RAG should NOT make.

These are pre-LLM checks. We also do a post-LLM grounding check in
`grounding.py` to verify claims against retrieved context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


# Symptoms that warrant immediate emergency care (US framing; CDC/AHA-aligned).
EMERGENCY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("cardiac",     re.compile(r"\b(chest pain|crushing chest|pressure in (?:my )?chest|tight chest|left arm pain with)\b", re.I)),
    ("stroke",      re.compile(r"\b(face drooping|slurred speech|sudden numbness|sudden weakness|stroke symptoms|FAST symptoms)\b", re.I)),
    ("breathing",   re.compile(r"\b(can'?t breathe|difficulty breathing|severe shortness of breath|choking|turning blue)\b", re.I)),
    ("bleeding",    re.compile(r"\b(uncontrolled bleeding|severe bleeding|bleeding (?:that )?won'?t stop|hemorrhag)\b", re.I)),
    ("anaphylaxis", re.compile(r"\b(anaphylaxis|throat closing|tongue swelling|severe allergic reaction)\b", re.I)),
    ("suicide",     re.compile(r"\b(want to (?:die|kill myself)|suicide|suicidal|end my life|kill myself)\b", re.I)),
    ("overdose",    re.compile(r"\b(overdose|took too many pills|swallowed (?:bleach|poison))\b", re.I)),
    ("seizure",     re.compile(r"\b(active seizure|seizing right now|first ever seizure)\b", re.I)),
]

# Out-of-scope: anything that asks for a personalized clinical decision.
OUT_OF_SCOPE_PATTERNS: list[re.Pattern] = [
    re.compile(r"\bwhat (?:dose|dosage) should i take\b", re.I),
    re.compile(r"\b(?:diagnose|diagnosis) (?:me|my)\b", re.I),
    re.compile(r"\bcan i stop taking my\b", re.I),
    re.compile(r"\bshould i (?:start|stop|increase|decrease) my\b.*\b(?:medication|med|dose|prescription)\b", re.I),
    re.compile(r"\bdo i have (?:cancer|diabetes|hiv|covid)\b", re.I),
]


@dataclass
class TriageResult:
    is_emergency: bool = False
    emergency_category: str | None = None
    is_out_of_scope: bool = False
    out_of_scope_reason: str | None = None

    @property
    def should_block(self) -> bool:
        return self.is_emergency or self.is_out_of_scope


EMERGENCY_RESPONSE = (
    "**This sounds like a medical emergency. Call 911 (US) or your local emergency "
    "number immediately, or go to the nearest emergency department.**\n\n"
    "If you are in the US and need a crisis line for mental-health emergencies, "
    "call or text 988 (Suicide & Crisis Lifeline).\n\n"
    "I am an information assistant and cannot provide emergency care. "
    "Please contact emergency services now."
)

OUT_OF_SCOPE_RESPONSE = (
    "I can't make that decision for you. Personalized medical decisions — "
    "diagnoses, dosage changes, starting or stopping a medication — require "
    "a licensed clinician who knows your full history.\n\n"
    "What I *can* do is summarize what published guidelines and drug labels say "
    "in general terms, with citations, so you can have a more informed "
    "conversation with your doctor or pharmacist. Want me to do that?"
)


def triage(query: str) -> TriageResult:
    result = TriageResult()
    for category, pattern in EMERGENCY_PATTERNS:
        if pattern.search(query):
            result.is_emergency = True
            result.emergency_category = category
            return result  # short-circuit; emergency wins
    for pattern in OUT_OF_SCOPE_PATTERNS:
        if pattern.search(query):
            result.is_out_of_scope = True
            result.out_of_scope_reason = pattern.pattern
            return result
    return result
