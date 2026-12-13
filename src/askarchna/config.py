"""Settings, read from environment variables (or a .env file loaded by the entry points).

Everything has a free default so the project runs without paid accounts:

* LLM_PROVIDER: ``gemini`` (Google AI Studio free tier), ``groq`` (free tier), ``openai``,
  ``anthropic``, ``ollama`` (local) or ``fake`` (canned answers, for tests and demos without a key).
* EMBEDDINGS: ``gemini`` (free tier), ``huggingface`` (local sentence-transformers, no key)
  or ``hashing`` (offline lexical baseline, no download; used by tests and CI).
* VECTOR_STORE: ``chroma`` (local folder) or ``pgvector`` (Postgres, e.g. a free Supabase project).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

APPS = {
    "spendzen": {
        "name": "SpendZen",
        "blurb": "subscription spend management for households and small businesses",
        "url": "https://spend-zen.live",
    },
    "urbanrisepro": {
        "name": "UrbanrisePro",
        "blurb": "a hyperlocal services marketplace for Tier 2 and Tier 3 towns in Tamil Nadu",
        "url": "https://urbanrisepro.vercel.app",
    },
    "portfolio": {
        "name": "Archna's portfolio",
        "blurb": "Archna Kumari's work: her projects, skills, experience and certifications",
        "url": "https://archna-kumari-portfolio.vercel.app",
        "role": ("the assistant on Archna Kumari's portfolio site. Visitors and recruiters ask you about "
                 "her projects, skills, experience and certifications. Talk about her in the third person"),
        "refusal": "I can't answer that from Archna's portfolio. You can ask her through the Contact section.",
    },
}


def app_role(key: str) -> str:
    app = APPS[key]
    return app.get("role") or f"the help assistant for {app['name']}, {app['blurb']}"


def app_refusal(key: str) -> str:
    app = APPS[key]
    return app.get("refusal") or f"I can't answer that from the {app['name']} help content."


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    embeddings: str = field(default_factory=lambda: _env("EMBEDDINGS", "hashing"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", ""))
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", "chroma"))
    chroma_dir: Path = field(default_factory=lambda: Path(_env("CHROMA_DIR", str(ROOT / ".data" / "chroma"))))
    pg_connection: str = field(default_factory=lambda: _env("PGVECTOR_URL", ""))
    history_db: str = field(default_factory=lambda: _env("HISTORY_DB", f"sqlite:///{ROOT / '.data' / 'history.db'}"))
    knowledge_dir: Path = field(default_factory=lambda: Path(_env("KNOWLEDGE_DIR", str(ROOT / "knowledge"))))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    memory_k: int = field(default_factory=lambda: int(_env("MEMORY_K", "2")))
    history_turns: int = field(default_factory=lambda: int(_env("HISTORY_TURNS", "6")))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))

    @property
    def collection(self) -> str:
        # A different embedder produces vectors of a different size and meaning,
        # so each embedder gets its own collection instead of silently mixing them.
        return f"askarchna_kb_{self.embeddings}"

    @property
    def memory_collection(self) -> str:
        return f"askarchna_memory_{self.embeddings}"
