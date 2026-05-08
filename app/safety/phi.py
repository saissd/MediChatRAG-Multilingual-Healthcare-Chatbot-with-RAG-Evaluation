"""PHI / PII redaction.

We are HIPAA-AWARE, not HIPAA-compliant. True compliance requires legal
agreements, audited infra, and breach procedures that no student project can
provide. What we DO is:
  - Detect common PHI categories (names with title, SSN, MRN, phone, email,
    addresses, dates of birth) before any text leaves the local process.
  - Replace matches with typed placeholders so the LLM still sees structure.
  - Log redaction events to an audit trail (without the original PHI).

Primary engine: Microsoft Presidio (if installed). Fallback: a regex pack
that catches the high-frequency cases. The fallback is intentionally
conservative — it favors over-redaction over leakage.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ----- regex fallback pack -----
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN",       re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE",     re.compile(r"(?:\+?1[-. ]?)?(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]?\d{4}\b")),
    ("EMAIL",     re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("MRN",       re.compile(r"\bMRN[:#]?\s*\d{4,10}\b", re.IGNORECASE)),
    ("DOB",       re.compile(r"\b(?:DOB|D\.O\.B\.|date of birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE)),
    ("DATE",      re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b")),
    ("ADDRESS",   re.compile(r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Drive|Dr|Lane|Ln)\b")),
    ("ZIP",       re.compile(r"\b\d{5}(?:-\d{4})?\b")),
    ("NAME",      re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Mr\.|Mrs\.|Ms\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")),
]


@dataclass
class RedactionResult:
    redacted_text: str
    original_length: int
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


class PHIRedactor:
    """Tries Presidio first; falls back to regex pack."""

    def __init__(self, prefer_presidio: bool = True) -> None:
        self._presidio_analyzer = None
        self._presidio_anonymizer = None
        if prefer_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_anonymizer import AnonymizerEngine
                self._presidio_analyzer = AnalyzerEngine()
                self._presidio_anonymizer = AnonymizerEngine()
            except ImportError:
                pass  # graceful fallback

    def redact(self, text: str) -> RedactionResult:
        if self._presidio_analyzer is not None:
            return self._presidio_redact(text)
        return self._regex_redact(text)

    def _presidio_redact(self, text: str) -> RedactionResult:
        results = self._presidio_analyzer.analyze(text=text, language="en")
        anonymized = self._presidio_anonymizer.anonymize(text=text, analyzer_results=results)
        counts: dict[str, int] = {}
        for r in results:
            counts[r.entity_type] = counts.get(r.entity_type, 0) + 1
        return RedactionResult(
            redacted_text=anonymized.text,
            original_length=len(text),
            counts=counts,
        )

    def _regex_redact(self, text: str) -> RedactionResult:
        out = text
        counts: dict[str, int] = {}
        for label, pattern in _PATTERNS:
            def _sub(m, _label=label):
                counts[_label] = counts.get(_label, 0) + 1
                return f"[REDACTED_{_label}]"
            out = pattern.sub(_sub, out)
        return RedactionResult(
            redacted_text=out,
            original_length=len(text),
            counts=counts,
        )


_redactor: PHIRedactor | None = None


def get_redactor() -> PHIRedactor:
    global _redactor
    if _redactor is None:
        _redactor = PHIRedactor()
    return _redactor
