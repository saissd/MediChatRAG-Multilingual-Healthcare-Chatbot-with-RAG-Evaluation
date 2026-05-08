"""FastAPI server. Exposes /ask and /healthz."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.core.pipeline import answer_question

app = FastAPI(
    title="MedGuide RAG API",
    description="Privacy-first hybrid-retrieval medical Q&A with citations and safety guardrails.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class CitationOut(BaseModel):
    index: int
    source: str
    title: str
    section: str
    snippet: str
    chunk_id: str
    rerank_score: float | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    is_emergency: bool
    is_out_of_scope: bool
    grounding_score: float
    unsupported_sentences: list[str]
    redaction_counts: dict[str, int]
    provider: str


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        result = answer_question(req.question)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Index not built. Run scripts/build_index.py. Details: {e}",
        )
    return AskResponse(**result.to_dict())
