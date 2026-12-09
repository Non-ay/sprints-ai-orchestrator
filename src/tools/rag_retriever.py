"""ChromaDB ingestion and low-latency retrieval tool for Sprints curriculum docs.

Maps to the Sprints curriculum module on Document Ingestion, Chunking (500 tokens
with 50-token overlap), ChromaDB Vectorization, and Agentic RAG retrieval.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
EMBED_DIM = 128


def chunk_curriculum_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split curriculum text into overlapping token-approximated chunks.

    Uses whitespace/token-like units with explicit chunk_size (500) and
    chunk_overlap (50) so Sprints curriculum modules preserve boundary context.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    tokens = text.split()
    if not tokens:
        return []
    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(tokens):
            break
    return chunks


class LocalHashEmbeddingFunction:
    """Deterministic lightweight embedding function compatible with ChromaDB.

    Avoids external network latency during offline evaluation while keeping
    consistent vector dimensions across ingestion and retrieval.
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(item) for item in input]

    def embed_query(self, input: list[str] | str) -> list[list[float]]:
        items = [input] if isinstance(input, str) else input
        return [self._embed_one(item) for item in items]

    def embed_documents(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(item) for item in input]

    def name(self) -> str:
        return "sprints_local_hash_embedding_v1"


def ingest_curriculum_to_chroma(
    docs_dir: str | Path,
    persist_dir: str | Path = "./data/chroma_sprints",
    collection_name: str = "sprints_curriculum",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Ingest Sprints curriculum markdown/text files into ChromaDB."""
    import chromadb

    docs_path = Path(docs_dir)
    client = chromadb.PersistentClient(path=str(persist_dir))
    embed_fn = LocalHashEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,  # type: ignore[arg-type]
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    files = sorted(list(docs_path.glob("*.md")) + list(docs_path.glob("*.txt")))
    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8")
        chunks = chunk_curriculum_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{file_path.stem}_chunk_{idx}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({"source": file_path.name, "chunk_index": idx})

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "collection": collection_name,
        "files_ingested": len(files),
        "chunks_upserted": len(ids),
        "persist_dir": str(persist_dir),
    }


def retrieve_curriculum_context(
    query: str,
    persist_dir: str | Path = "./data/chroma_sprints",
    collection_name: str = "sprints_curriculum",
    top_k: int = 3,
    docs_dir: str | Path = "./data/curriculum_docs",
) -> dict[str, Any]:
    """Query ChromaDB for curriculum passages and measure latency in milliseconds."""
    import chromadb

    start_ns = time.perf_counter_ns()
    client = chromadb.PersistentClient(path=str(persist_dir))
    embed_fn = LocalHashEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,  # type: ignore[arg-type]
    )
    if collection.count() == 0 and Path(docs_dir).exists():
        ingest_curriculum_to_chroma(docs_dir=docs_dir, persist_dir=persist_dir, collection_name=collection_name)

    results = collection.query(query_texts=[query], n_results=top_k)
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return {
        "query": query,
        "documents": docs,
        "metadatas": metas,
        "latency_ms": round(elapsed_ms, 2),
        "within_1000ms_sla": elapsed_ms < 1000.0,
    }


@tool
def search_sprints_curriculum(query: str) -> str:
    """Search Sprints curriculum knowledge base in ChromaDB for a learner question."""
    payload = retrieve_curriculum_context(query=query)
    if not payload["documents"]:
        return "No matching Sprints curriculum chunks found."
    formatted = "
---
".join(
        f"[{m.get('source', 'curriculum')} | {payload['latency_ms']} ms]
{doc}"
        for doc, m in zip(payload["documents"], payload["metadatas"])
    )
    return formatted
