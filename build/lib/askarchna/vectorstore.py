"""Vector store factory: Chroma on local disk by default, Postgres + pgvector for hosting."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from .config import Settings
from .embeddings import get_embeddings


def get_vector_store(collection: str, settings: Settings | None = None,
                     embeddings: Embeddings | None = None) -> VectorStore:
    settings = settings or Settings()
    embeddings = embeddings or get_embeddings(settings)
    if settings.vector_store == "chroma":
        from langchain_chroma import Chroma

        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=str(settings.chroma_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
    if settings.vector_store == "pgvector":
        from langchain_postgres import PGVector

        from .db import get_engine

        if not settings.database_url:
            raise ValueError("Set DATABASE_URL to your Postgres address to use pgvector.")
        return PGVector(embeddings=embeddings, collection_name=collection,
                        connection=get_engine(settings.database_url), use_jsonb=True)
    raise ValueError(f"Unknown VECTOR_STORE={settings.vector_store!r}. Use chroma or pgvector.")
