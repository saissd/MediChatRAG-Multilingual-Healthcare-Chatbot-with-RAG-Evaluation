"""Load medical documents from disk and split into overlapping chunks.

Supports .txt, .md, and .pdf. Each chunk gets metadata: source filename,
chunk index, and original section heading where detectable. We also keep a
stable chunk_id so retrieval can produce reproducible citations.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List

from app.core.config import settings


@dataclass
class Chunk:
    chunk_id: str
    source: str            # filename, e.g. "fda_metformin.txt"
    title: str             # human-readable title
    text: str
    section: str = ""      # heading the chunk falls under, if any
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    # Lazy import so the rest of the system works without pypdf
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("pypdf required for PDF ingest. `pip install pypdf`.") from e
    reader = PdfReader(str(path))
    return "\n\n".join((p.extract_text() or "") for p in reader.pages)


def load_document(path: Path) -> tuple[str, str]:
    """Return (title, full_text) for a file. Title is first non-empty line or filename."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = _read_text_file(path)
    elif suffix == ".pdf":
        text = _read_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    # Title heuristic: first markdown H1 if present, else first non-empty line, else filename.
    title = path.stem.replace("_", " ").title()
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            title = s.lstrip("# ").strip()
            break
        if s:
            title = s[:120]
            break
    return title, text


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _split_by_section(text: str) -> list[tuple[str, str]]:
    """Split text by markdown headings. Returns list of (section_title, body)."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    # text before first heading
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            sections.append(("", pre))
    for i, m in enumerate(matches):
        title = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def _chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_document(source: str, title: str, text: str) -> list[Chunk]:
    """Split a document into Chunks. Section-aware so headings stay attached."""
    out: list[Chunk] = []
    idx = 0
    for section_title, body in _split_by_section(text):
        for piece in _chunk_words(body, settings.chunk_size, settings.chunk_overlap):
            cid_basis = f"{source}|{idx}|{piece[:64]}"
            chunk_id = hashlib.sha1(cid_basis.encode()).hexdigest()[:16]
            out.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=source,
                    title=title,
                    text=piece,
                    section=section_title,
                    chunk_index=idx,
                )
            )
            idx += 1
    return out


def load_corpus(corpus_dir: Path | None = None) -> list[Chunk]:
    """Load and chunk every supported file under corpus_dir."""
    corpus_dir = corpus_dir or settings.corpus_dir
    chunks: list[Chunk] = []
    if not corpus_dir.exists():
        return chunks
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        try:
            title, text = load_document(path)
        except Exception as e:  # pragma: no cover
            print(f"[corpus] skipping {path.name}: {e}")
            continue
        chunks.extend(chunk_document(path.name, title, text))
    return chunks
