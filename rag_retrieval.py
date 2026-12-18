import os
from threading import Lock

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

_model_lock = Lock()
_embedding_model: SentenceTransformer | None = None


def retrieve_documents(question: str, tenant_id: str) -> list[dict[str, str]]:
    global _embedding_model
    with _model_lock:
        if _embedding_model is None:
            _embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        query_vector = _embedding_model.encode(question, normalize_embeddings=True).tolist()

    client = QdrantClient(
        url=os.getenv("QDRANT_URL") or "http://localhost:6333",
        api_key=os.getenv("QDRANT_API_KEY") or None,
        timeout=10,
    )
    try:
        results = client.query_points(
            collection_name="company_documents",
            query=query_vector,
            query_filter=models.Filter(
                must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
            ),
            limit=5,
            with_payload=True,
        )
    finally:
        client.close()

    documents = []
    for point in results.points:
        payload = point.payload or {}
        text = payload.get("text")
        if isinstance(text, str) and text.strip():
            filename = payload.get("filename")
            documents.append({"filename": filename if isinstance(filename, str) else "", "text": text})
    return documents
