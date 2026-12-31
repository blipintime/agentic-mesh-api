"""PostgreSQL + pgvector RAG support for Accounts Receivable collections."""

from agentic_mesh_api.rag.db import get_connection, get_dsn, init_db
from agentic_mesh_api.rag.embeddings import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, embed_text, embed_texts
from agentic_mesh_api.rag.retriever import extract_identifiers, retrieve_ar_context
from agentic_mesh_api.rag.seed import seed_db

__all__ = [
    "EMBEDDING_DIM",
    "EMBEDDING_MODEL_NAME",
    "embed_text",
    "embed_texts",
    "extract_identifiers",
    "get_connection",
    "get_dsn",
    "init_db",
    "retrieve_ar_context",
    "seed_db",
]
