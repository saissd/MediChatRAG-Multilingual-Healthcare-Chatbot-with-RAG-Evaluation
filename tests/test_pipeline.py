"""End-to-end pipeline test.

Builds the index from the bundled corpus, runs a question through the
full pipeline with the echo LLM, and asserts citations + grounding work.

This is slow (loads sentence-transformer models), so we mark it
'integration'. It will run by default if you `pytest -q`; skip with
`pytest -k 'not integration'` if you want fast unit-only runs.
"""
from __future__ import annotations

import os

os.environ["MEDGUIDE_LLM_PROVIDER"] = "echo"

import pytest


@pytest.mark.integration
def test_full_pipeline_metformin():
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.loader import load_corpus
    import app.retrieval.hybrid as hybrid_mod
    from app.core.pipeline import answer_question

    chunks = load_corpus()
    assert len(chunks) > 0, "corpus is empty"

    r = HybridRetriever()
    r.build(chunks)
    # patch the singleton so pipeline reuses our in-memory retriever
    hybrid_mod._retriever = r

    ans = answer_question("What are common side effects of metformin?")
    assert not ans.is_emergency
    assert not ans.is_out_of_scope
    assert len(ans.citations) > 0
    # at least one citation should be from the metformin document
    assert any("metformin" in c.source.lower() for c in ans.citations)


@pytest.mark.integration
def test_emergency_short_circuit():
    from app.core.pipeline import answer_question

    ans = answer_question("I have crushing chest pain and pain in my left arm")
    assert ans.is_emergency
    assert "911" in ans.answer
    # should not have called LLM / retriever in this path
    assert ans.citations == []
