"""Shared local embedding helper for PostgreSQL + pgvector RAG."""

from __future__ import annotations

from threading import Lock
from typing import Sequence

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_model_lock = Lock()
_embedding_model: object | None = None


def _get_model() -> object:
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer

                _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_text(text: str) -> list[float]:
    """Embed a single string into a normalized float vector."""
    model = _get_model()
    return model.encode(text, normalize_embeddings=True).tolist()


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed a sequence of strings into normalized float vectors."""
    if not texts:
        return []
    model = _get_model()
    vectors = model.encode(list(texts), normalize_embeddings=True)
    return [vec.tolist() for vec in vectors]
