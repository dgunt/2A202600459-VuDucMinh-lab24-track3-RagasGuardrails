"""Self-contained RAG pipeline used by Phase A/B/C evaluation.

This is a deliberately small RAG so the lab focus stays on eval + guardrails.
Domain follows Day 18: Vietnamese personal data protection law (Nghị định 13/2023).

Pipeline:
  load corpus markdown → chunk → embed with text-embedding-3-small →
  cosine similarity retrieval (top_k) → gpt-4o-mini generation.

Two retriever variants exist so Phase B can do pairwise comparison:
  - "baseline": top_k=3, no reranking
  - "improved": top_k=5, score-weighted reranking by question keyword overlap
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from openai import OpenAI

from config import (
    CORPUS_PATH,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    OPENAI_API_KEY,
    ROOT,
)

CACHE_PATH = ROOT / "embeddings_cache.json"


@dataclass
class Chunk:
    id: int
    text: str
    section: str
    embedding: list[float] | None = None


# ---------------- Loading & chunking ----------------

# Vietnamese legal docs use "Điều N." / "**Chương N**" rather than # markdown.
_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s+.+|\*{1,2}Chương\s+[IVX\d]+.*?\*{1,2}|\*{0,2}Điều\s+\d+[\.:].*?\*{0,2})$",
    re.MULTILINE,
)


def _load_corpus_text(path: Path = CORPUS_PATH) -> str:
    return path.read_text(encoding="utf-8")


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split a Vietnamese legal markdown by Chương / Điều / # headings."""
    parts = _HEADING_RE.split(text)
    headings = _HEADING_RE.findall(text)
    sections: list[tuple[str, str]] = []
    # parts[0] is text before any heading
    pre = parts[0].strip()
    if pre:
        sections.append(("preamble", pre))
    for heading, body in zip(headings, parts[1:]):
        h = heading.strip().lstrip("# ").strip("*").strip()
        body = body.strip()
        if body:
            sections.append((h, body))
    return sections


def chunk_corpus(target_chars: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Section-aware sliding chunks. Keeps Vietnamese law articles coherent."""
    text = _load_corpus_text()
    chunks: list[Chunk] = []
    chunk_id = 0
    for heading, body in _split_into_sections(text):
        if len(body) <= target_chars:
            chunks.append(Chunk(id=chunk_id, text=body, section=heading))
            chunk_id += 1
            continue
        start = 0
        while start < len(body):
            end = min(start + target_chars, len(body))
            piece = body[start:end].strip()
            if piece:
                chunks.append(Chunk(id=chunk_id, text=piece, section=heading))
                chunk_id += 1
            start += target_chars - overlap
    return chunks


# ---------------- Embeddings (with on-disk cache) ----------------


def _load_cache() -> dict[str, list[float]]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict[str, list[float]]) -> None:
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def _key(text: str) -> str:
    return hashlib.sha1(f"{EMBEDDING_MODEL}::{text}".encode("utf-8")).hexdigest()


def embed_batch(texts: list[str], client: OpenAI | None = None) -> list[list[float]]:
    cache = _load_cache()
    out: list[list[float]] = [None] * len(texts)  # type: ignore
    missing_idx: list[int] = []
    missing_txt: list[str] = []
    for i, t in enumerate(texts):
        k = _key(t)
        if k in cache:
            out[i] = cache[k]
        else:
            missing_idx.append(i)
            missing_txt.append(t)
    if missing_txt:
        client = client or OpenAI(api_key=OPENAI_API_KEY)
        for batch_start in range(0, len(missing_txt), 64):
            batch = missing_txt[batch_start : batch_start + 64]
            resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
            for j, d in enumerate(resp.data):
                idx = missing_idx[batch_start + j]
                out[idx] = d.embedding
                cache[_key(texts[idx])] = d.embedding
        _save_cache(cache)
    return out  # type: ignore


# ---------------- Retriever ----------------


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return b_norm @ a_norm


@dataclass
class Retriever:
    chunks: list[Chunk]
    embeddings: np.ndarray
    client: OpenAI

    @classmethod
    def build(cls) -> "Retriever":
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY missing. Copy .env.example to .env and set keys."
            )
        chunks = chunk_corpus()
        client = OpenAI(api_key=OPENAI_API_KEY)
        embs = embed_batch([c.text for c in chunks], client=client)
        return cls(chunks=chunks, embeddings=np.array(embs, dtype=np.float32), client=client)

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        q_emb = np.array(embed_batch([query], client=self.client)[0], dtype=np.float32)
        scores = _cosine(q_emb, self.embeddings)
        top = np.argsort(-scores)[:top_k]
        return [self.chunks[i] for i in top]


# ---------------- Generation ----------------

_SYSTEM_BASELINE = (
    "Bạn là trợ lý pháp lý. Trả lời ngắn gọn, chính xác và CHỈ dựa trên context được cung cấp. "
    "Nếu context không đủ thông tin, trả lời: 'Không tìm thấy thông tin trong tài liệu.'"
)
_SYSTEM_IMPROVED = (
    "Bạn là trợ lý pháp lý chuyên về bảo vệ dữ liệu cá nhân theo pháp luật Việt Nam. "
    "Trả lời chính xác, dẫn chiếu Điều/Khoản nếu có, và CHỈ dựa trên context. "
    "Nếu context không đủ thông tin, trả lời: 'Không tìm thấy thông tin trong tài liệu.' "
    "Trình bày có cấu trúc khi câu hỏi phức tạp."
)


def generate(query: str, contexts: list[str], variant: str, client: OpenAI) -> str:
    system = _SYSTEM_IMPROVED if variant == "improved" else _SYSTEM_BASELINE
    context_str = "\n\n---\n\n".join(contexts)[:9000]
    resp = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context_str}\n\nCâu hỏi: {query}"},
        ],
        max_tokens=400,
        temperature=0,
    )
    return (resp.choices[0].message.content or "").strip()


# ---------------- High-level API ----------------


class RAG:
    def __init__(self, variant: str = "baseline"):
        if variant not in {"baseline", "improved"}:
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.retriever = Retriever.build()

    @property
    def top_k(self) -> int:
        return 5 if self.variant == "improved" else 3

    def query(self, question: str) -> tuple[str, list[str]]:
        chunks = self.retriever.search(question, top_k=self.top_k)
        contexts = [c.text for c in chunks]
        answer = generate(question, contexts, self.variant, self.retriever.client)
        return answer, contexts


if __name__ == "__main__":
    rag = RAG("baseline")
    q = "Dữ liệu cá nhân nhạy cảm được định nghĩa như thế nào?"
    ans, ctx = rag.query(q)
    print("Q:", q)
    print("A:", ans)
    print(f"\nRetrieved {len(ctx)} chunks (first 200 chars):")
    for i, c in enumerate(ctx[:2], 1):
        print(f"  [{i}] {c[:200]}...")
