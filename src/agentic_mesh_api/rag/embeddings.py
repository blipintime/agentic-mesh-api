"""Remote embedding helper powered by LiteLLM (no local PyTorch/CUDA required)."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

DEFAULT_OPENAI_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini/gemini-embedding-001"
EMBEDDING_DIM = int(os.getenv("RAG_EMBEDDING_DIM", "384"))
EMBEDDING_MODEL_NAME = (
    os.getenv("RAG_EMBEDDING_MODEL", "").strip()
    or (
        DEFAULT_OPENAI_EMBEDDING_MODEL
        if os.getenv("OPENAI_API_KEY")
        else DEFAULT_GEMINI_EMBEDDING_MODEL
    )
)


def _resolve_model_name() -> str:
    configured = os.getenv("RAG_EMBEDDING_MODEL", "").strip()
    if configured:
        return configured
    if os.getenv("OPENAI_API_KEY"):
        return DEFAULT_OPENAI_EMBEDDING_MODEL
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return DEFAULT_GEMINI_EMBEDDING_MODEL
    raise ValueError(
        "Set RAG_EMBEDDING_MODEL or provide OPENAI_API_KEY / GEMINI_API_KEY for embeddings"
    )


def _normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return [float(x) for x in vector]
    return [float(x) / norm for x in vector]


def embed_text(text: str) -> list[float]:
    """Embed a single string into a normalized float vector via LiteLLM."""
    return embed_texts([text])[0]


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed a sequence of strings into normalized float vectors via LiteLLM."""
    if not texts:
        return []

    import litellm

    model = _resolve_model_name()
    response = litellm.embedding(
        model=model,
        input=list(texts),
        dimensions=EMBEDDING_DIM,
    )
    items = sorted(response["data"], key=lambda item: item.get("index", 0))
    return [_normalize(item["embedding"]) for item in items]
