# MedGuide — Privacy-Aware Medical RAG

A hybrid-retrieval question-answering system over public medical guidelines
and FDA drug labels. Every answer is grounded in retrieved sources, every
factual claim carries an inline citation, and queries pass through PHI
redaction and clinical safety guardrails before they reach the LLM.

> **Honest scope.** MedGuide is **HIPAA-aware**, not HIPAA-certified.
> Real HIPAA compliance requires legal agreements (BAAs), audited
> infrastructure, and breach procedures that are outside the scope of a
> single open-source project. What MedGuide demonstrates is the *technical
> patterns* that a HIPAA-compliant system would need: PHI detection and
> redaction before LLM calls, audit logging, optional on-device inference,
> and grounded outputs.

## What's in the box

| Layer            | Component                                                |
|------------------|----------------------------------------------------------|
| Retrieval        | FAISS (dense) + BM25 (sparse) + RRF + cross-encoder rerank |
| Embeddings       | `sentence-transformers/all-MiniLM-L6-v2` (swappable)     |
| LLM              | Groq Llama 3.3 70B (free tier) · Ollama · echo (no-net)  |
| Safety           | PHI redaction · Emergency triage · Out-of-scope refusal · Post-hoc grounding check |
| Eval             | Recall@k · MRR · Faithfulness proxy · Answer-keyword recall |
| API / UI         | FastAPI · Streamlit chat with citation cards             |
| Corpus           | 8 seed documents (drug labels, condition overviews); add your own PDFs |

## Architecture

```
   user question
       │
       ▼
 ┌──────────────┐
 │ PHI Redactor │ ── audit log (categories, not values)
 └──────┬───────┘
        ▼
 ┌──────────────┐    yes    ┌────────────────────┐
 │ Triage check ├──────────►│ Emergency / refusal │
 └──────┬───────┘            └────────────────────┘
        ▼ no
 ┌────────────────────────────────────┐
 │ Hybrid Retrieval                   │
 │   FAISS top-12 ─┐                  │
 │   BM25  top-12 ─┴─► RRF ─► Rerank  │ → top-5 chunks
 └─────────────┬──────────────────────┘
               ▼
 ┌──────────────────────┐
 │ Prompt (system+user) │ — strict citation contract
 └────────┬─────────────┘
          ▼
 ┌──────────────────────┐
 │ LLM (Groq/Ollama)    │
 └────────┬─────────────┘
          ▼
 ┌──────────────────────┐
 │ Grounding check      │ — flags unsupported sentences
 └────────┬─────────────┘
          ▼
   answer + citations + safety flags
```

## Quickstart (local)

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the index from the bundled corpus
python -m scripts.build_index

# 3. Pick an LLM backend
#    Option A: Groq free tier — get a key at https://console.groq.com
cp .env.example .env  # then set GROQ_API_KEY
#    Option B: Ollama — fully offline
#       brew install ollama && ollama pull llama3.1:8b
#       export MEDGUIDE_LLM_PROVIDER=ollama
#    Option C: no LLM at all — pipeline still runs (deterministic stub)
#       export MEDGUIDE_LLM_PROVIDER=echo

# 4. Run the API
uvicorn app.api:app --reload

# 5. In another terminal, run the UI
streamlit run app/ui/streamlit_app.py
```

## Evaluation

```bash
python -m scripts.run_eval
# writes data/eval/results.json
```

Sample output (numbers vary slightly by environment):

```
=== MedGuide eval ===
  N questions: 16
  Recall@5:        93.75%
  Recall@10:       100.00%
  MRR@10:          0.812
  Faithfulness:    0.71
  Answer relev.:   0.78
```

The Streamlit "Evaluation" tab visualizes the same JSON.

## Adding your own documents

Drop `.txt`, `.md`, or `.pdf` files into `data/corpus/` and rebuild:

```bash
python -m scripts.build_index
```

Free, public-domain medical sources you can scrape into the corpus:

- MedlinePlus (NIH) — patient-friendly condition pages.
- DailyMed (NIH) — full FDA-approved drug labels.
- CDC clinical guidance documents.
- WHO disease and treatment fact sheets.
- ClinicalTrials.gov public summaries.

Always verify the license before redistributing material with the project.

## Safety design

| Risk                         | Mitigation                                                        |
|------------------------------|-------------------------------------------------------------------|
| PHI leaving the process      | Pre-LLM redaction (Presidio if installed, regex fallback)         |
| Hallucinated facts           | Strict prompt contract + post-hoc grounding score on every answer |
| Personalized clinical advice | Out-of-scope detector refuses dosing/diagnosis questions          |
| Missed emergencies           | Pre-LLM keyword triage routes to "call 911" with no model latency |
| Unbounded liability claims   | Mandatory disclaimer in every answer                              |

Limitations honestly: regex PHI is not perfect; the grounding check is
lexical, not semantic; the corpus is small; the LLM can still hallucinate
within retrieved context. The system surfaces a grounding score so the
user (and you, in eval) can see when to distrust an answer.

## Project layout

```
app/
  api.py                    FastAPI server
  core/
    config.py               env-driven settings
    llm.py                  Groq / Ollama / echo backends
    prompt.py               system prompt + context formatter
    pipeline.py             end-to-end orchestrator
    audit.py                JSONL audit log
  retrieval/
    loader.py               document loading + section-aware chunking
    hybrid.py               FAISS + BM25 + RRF + cross-encoder
  safety/
    phi.py                  PHI/PII redactor
    triage.py               emergency + out-of-scope classifier
    grounding.py            sentence-level support check
  eval/
    harness.py              recall@k, MRR, faithfulness proxy
  ui/
    streamlit_app.py        chat UI with citation cards + eval dashboard
data/
  corpus/                   bring-your-own-documents
  eval/questions.jsonl      curated medical eval set
scripts/
  build_index.py            run after corpus changes
  run_eval.py               run after pipeline changes
tests/                      pytest unit + integration
docker/                     container definitions
```

## Roadmap (debated and deferred, on purpose)

- **Multilingual.** Wired in config but disabled. Bad medical translation
  is worse than no translation. Add only with a clinically-reviewed
  language pack.
- **React/Next.js front-end.** Streamlit is fine for a portfolio demo;
  production would want a custom UI for citation interactions.
- **LLM-as-judge eval.** Current faithfulness uses lexical overlap.
  Adding RAGAS for proper LLM-graded faithfulness/relevance is a
  one-line `pip install` away — see `app/eval/harness.py` for the hook.
- **HIPAA-grade deployment.** Would need encrypted storage, SSO/audit
  on access, signed BAAs, and on-prem or HIPAA-eligible cloud.

## License

MIT for code. Corpus documents are summarized from public-domain US
government sources (NIH, FDA, CDC); verify and re-attribute for any
downstream use.
