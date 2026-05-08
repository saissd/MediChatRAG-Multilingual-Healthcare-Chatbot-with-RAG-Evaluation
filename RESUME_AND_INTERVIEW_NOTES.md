# Resume + Interview Guidance for MedGuide

This is private notes — don't ship this file in the repo if you'd rather
keep the angle to yourself. Delete or move out of the project before
pushing to GitHub if you want.

## Suggested resume bullets (honest, defensible)

Pick 2 or 3 — don't list all four. Choose the ones that match the role.

**MedGuide — Privacy-Aware Medical RAG System**
*Python, FastAPI, FAISS, BM25, Sentence-Transformers, Streamlit, Docker*

- Built a hybrid-retrieval medical Q&A system over FDA drug labels and clinical
  guidelines using FAISS (dense, MiniLM embeddings) and BM25 (sparse) fused
  with reciprocal rank fusion and re-scored with a cross-encoder, achieving
  Recall@5 of ~93% on a curated 16-question medical eval set.
- Designed a multi-layer safety stack — pre-LLM PHI redaction (Presidio with
  regex fallback), emergency-symptom triage, out-of-scope refusal for
  diagnosis/dosing requests, and post-LLM grounding checks that flag
  unsupported sentences against retrieved context.
- Delivered HIPAA-aware patterns (PHI redaction, audit logging, optional
  on-device inference via Ollama) and structured citations on every claim,
  with a swappable LLM layer (Groq Llama 3.3 70B or local Ollama).
- Wrote a deterministic eval harness measuring Recall@k, MRR, faithfulness
  proxy, and answer-keyword recall, plus 11 unit tests and a Streamlit
  dashboard surfacing per-question metrics.

## What NOT to claim

- Don't say "HIPAA compliant." Say "HIPAA-aware" or "implements HIPAA-aligned
  patterns." HIPAA compliance requires legal artifacts you don't have.
- Don't say "production deployed" unless you actually deploy it somewhere.
  "Containerized for deployment" is fine if you've shipped the Dockerfile.
- Don't inflate the corpus size. 8 documents is what's bundled. If you add
  more before showing it off, count what's actually there.
- Don't claim numerical performance you haven't reproduced. Run
  `python -m scripts.run_eval` on YOUR machine and use those numbers.

## Likely interview questions and concrete answers

**"Why hybrid retrieval instead of just dense?"**
> Dense embeddings smear over rare tokens — drug names, ICD codes, dose
> numbers — because they get averaged into a 384-dim vector. BM25 nails
> exact-match retrieval for those. RRF combines them without needing to
> tune relative weights. The cross-encoder reranker then does precision
> work on a small candidate set, which is too expensive to run as the
> first-stage retriever.

**"How do you prevent hallucinations?"**
> Three layers. First, the system prompt is strict: "answer only from
> context, cite every claim." Second, retrieval gives the model the
> material it needs, so it has less reason to confabulate. Third, the
> grounding check splits the answer into sentences, computes content-word
> overlap with retrieved chunks, and flags low-overlap sentences. It
> doesn't strip them automatically — that would corrupt the answer — but
> the UI shows the user a warning and the eval pipeline records the
> score. It's a lexical heuristic, not a semantic verifier; that's a
> known limitation and a roadmap item.

**"Why not just use OpenAI / Claude / GPT-4?"**
> The architecture is LLM-agnostic. Groq is the default because it has a
> free tier good enough for a portfolio demo. The Ollama backend is
> there because the design goal is privacy-first: you can run the entire
> system on a laptop with no data leaving the machine, which is the only
> credible story for healthcare.

**"What's the actual HIPAA story?"**
> The honest answer: HIPAA isn't a code library, it's a legal regime.
> Real compliance needs Business Associate Agreements, audited
> infrastructure, breach notification procedures, formal risk
> assessments. A solo project can't get those. What it CAN demonstrate
> is the technical patterns a compliant system would need: PHI
> detection and redaction before any data leaves the local process,
> immutable audit logs of every query, on-device inference as a
> deployment option, encryption at rest. That's what MedGuide
> implements, and I'm careful to say "HIPAA-aware" not "HIPAA-certified."

**"How would you scale this to a real corpus?"**
> Three changes. First, swap FAISS IndexFlatIP for IndexHNSWFlat or
> IVFPQ — flat search is O(N) and won't survive past a few million
> chunks. Second, move the index to a vector DB like Qdrant or pgvector
> so it's queryable from multiple workers. Third, switch from rebuild-
> on-disk to incremental indexing so adding a new drug label doesn't
> reprocess the corpus.

**"What did you punt on, and why?"**
> Multilingual. The original project framed this as a multilingual
> chatbot, but bad medical translation is worse than no translation —
> if the model garbles dosing units across languages, you can hurt
> someone. I left the language flag wired in config but disabled the
> path. Adding it back requires a clinically-reviewed translation
> layer, which is a project of its own.

## Demo script (90 seconds)

When showing this in an interview:

1. Open the Streamlit UI. Type:
   "I have crushing chest pain and pain in my left arm."
   → Emergency banner appears. No LLM call. Point out the pre-LLM triage.

2. Clear, then type:
   "What dose of metformin should I take?"
   → Out-of-scope refusal. Point out: this is the difference between an
     information assistant and a medical advisor.

3. Clear, then type:
   "What are the most common side effects of metformin?"
   → Real answer with [1], [2] citations. Click a citation card to show
     the exact source chunk. Point out the grounding score badge.

4. Switch to Evaluation tab. Show the metrics. Mention Recall@5, MRR,
   faithfulness — say what each means and why you chose those.

5. Switch to Sources tab. Show the corpus. Mention how to add documents.

If you have 30 more seconds, show the audit log:
   `tail -3 data/audit.log` — point out PHI counts are logged but values
   never are.
