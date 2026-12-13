"""Load the Markdown knowledge base, split it into chunks and index them in the vector store.

Layout: ``knowledge/<app>/<page>.md``. Each chunk keeps its app, file and heading trail as metadata,
so answers can cite "SpendZen · Pricing and plans › Business and SMB plans" and retrieval can be
filtered to one app.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from .config import APPS, Settings
from .vectorstore import get_vector_store

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def load_documents(knowledge_dir: Path, apps: list[str] | None = None) -> list[Document]:
    docs = []
    for app in apps or list(APPS):
        folder = knowledge_dir / app
        if not folder.is_dir():
            raise FileNotFoundError(f"No knowledge folder for {app!r} at {folder}")
        for path in sorted(folder.glob("*.md")):
            docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                                 metadata={"app": app, "source": f"{app}/{path.name}"}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 900, chunk_overlap: int = 120) -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS, strip_headers=False)
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for doc in docs:
        for section in header_splitter.split_text(doc.page_content):
            trail = [section.metadata[k] for k in ("h1", "h2", "h3") if k in section.metadata]
            for piece in size_splitter.split_text(section.page_content):
                meta = {**doc.metadata, "title": trail[0] if trail else doc.metadata["source"],
                        "section": " › ".join(trail)}
                # Prefix the heading trail so a chunk that lost its heading still says what it is about.
                text = piece if piece.lstrip().startswith("#") else f"{meta['section']}\n{piece}"
                meta["chunk_id"] = hashlib.sha1(f"{meta['source']}|{text}".encode()).hexdigest()[:16]
                chunks.append(Document(page_content=text, metadata=meta))
    return chunks


def build_index(settings: Settings | None = None, apps: list[str] | None = None) -> int:
    """(Re)build the knowledge-base collection. Returns the number of chunks indexed."""
    settings = settings or Settings()
    chunks = split_documents(load_documents(settings.knowledge_dir, apps),
                             settings.chunk_size, settings.chunk_overlap)
    store = get_vector_store(settings.collection, settings)
    # Rebuild from scratch so edited or deleted pages don't leave stale chunks behind.
    try:
        store.delete_collection()
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    store = get_vector_store(settings.collection, settings)
    ids = [c.metadata["chunk_id"] for c in chunks]
    store.add_documents(chunks, ids=ids)
    return len(chunks)
