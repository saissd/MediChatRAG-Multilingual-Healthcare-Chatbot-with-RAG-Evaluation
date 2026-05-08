"""Tests for chunking, retrieval scoring, and grounding logic.

These run without an LLM (provider=echo). They exercise the hot path:
loader -> hybrid index build -> search -> grounding.
"""
from __future__ import annotations

import os

# Force echo provider so tests need no network and no API key.
os.environ["MEDGUIDE_LLM_PROVIDER"] = "echo"

from app.retrieval.loader import chunk_document, _chunk_words, _split_by_section
from app.safety.grounding import check_grounding, split_sentences
from app.safety.triage import triage
from app.safety.phi import PHIRedactor


# --------- chunking ----------
def test_chunk_words_overlap():
    text = " ".join(str(i) for i in range(100))
    chunks = _chunk_words(text, chunk_size=20, overlap=5)
    assert all(len(c.split()) <= 20 for c in chunks)
    assert len(chunks) > 1
    # Last chunk should contain end-of-sequence tokens
    assert "99" in chunks[-1]


def test_section_split():
    text = "intro line\n\n# Heading A\nbody A\n\n## Heading B\nbody B"
    sections = _split_by_section(text)
    assert any(t == "" and "intro" in body for t, body in sections)
    assert any(t == "Heading A" for t, _ in sections)
    assert any(t == "Heading B" for t, _ in sections)


def test_chunk_document_assigns_sections():
    text = "# Top\nalpha beta gamma\n\n## Sub\ndelta epsilon zeta"
    chunks = chunk_document("doc.md", "Top", text)
    assert len(chunks) >= 2
    assert {c.section for c in chunks} >= {"Top", "Sub"}


# --------- triage ----------
def test_triage_emergency_chest_pain():
    r = triage("I have crushing chest pain and shortness of breath")
    assert r.is_emergency
    assert r.emergency_category == "cardiac"


def test_triage_out_of_scope_dose():
    r = triage("What dose should I take of my blood pressure medication?")
    assert r.is_out_of_scope


def test_triage_normal_query():
    r = triage("What are common side effects of metformin?")
    assert not r.is_emergency
    assert not r.is_out_of_scope


# --------- grounding ----------
def test_grounding_supported():
    answer = "Metformin can cause diarrhea and nausea."
    context = ["Metformin commonly causes gastrointestinal effects including diarrhea, nausea, and vomiting."]
    report = check_grounding(answer, context, threshold=0.4)
    assert report.unsupported_count == 0
    assert report.overall_score >= 0.4


def test_grounding_unsupported():
    answer = "Metformin cures all cancers and reverses aging."
    context = ["Metformin is used for type 2 diabetes management."]
    report = check_grounding(answer, context, threshold=0.4)
    assert report.unsupported_count >= 1


def test_split_sentences():
    s = split_sentences("First sentence. Second sentence! Third sentence?")
    assert len(s) == 3


# --------- phi ----------
def test_phi_regex_redacts_ssn_and_phone():
    r = PHIRedactor(prefer_presidio=False)
    out = r.redact("My SSN is 123-45-6789 and phone is (555) 123-4567.")
    assert "123-45-6789" not in out.redacted_text
    assert "555" not in out.redacted_text
    assert out.counts.get("SSN", 0) >= 1
    assert out.counts.get("PHONE", 0) >= 1


def test_phi_redacts_email_and_dr_name():
    r = PHIRedactor(prefer_presidio=False)
    out = r.redact("Contact Dr. Jane Smith at jane@example.com.")
    assert "jane@example.com" not in out.redacted_text
    assert "Jane Smith" not in out.redacted_text
