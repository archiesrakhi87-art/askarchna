"""Settings, read from environment variables (or a .env file loaded by the entry points).

Everything has a free default so the project runs without paid accounts:

* LLM_PROVIDER: ``gemini`` (Google AI Studio free tier), ``groq`` (free tier), ``openai``,
  ``anthropic``, ``ollama`` (local) or ``fake`` (canned answers, for tests and demos without a key).
* EMBEDDINGS: ``gemini`` (free tier), ``huggingface`` (local sentence-transformers, no key)
  or ``hashing`` (offline lexical baseline, no download; used by tests and CI).
* DATABASE_URL: a Postgres address (e.g. a free Supabase project). When set, the knowledge base, the
  long-term memory and the chat history all live in Postgres (pgvector), so the bot runs on a host with
  no disk, such as Vercel. Without it, everything is kept in a local ``.data`` folder (Chroma + SQLite).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "knowledge").is_dir() and (Path.cwd() / "knowledge").is_dir():
    ROOT = Path.cwd()  # installed as a package (e.g. on Vercel): the knowledge files sit in the working directory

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


def _has(*names: str) -> bool:
    return any(os.environ.get(n, "").strip() for n in names)


def _default_provider() -> str:
    if _has("GROQ_API_KEY"):
        return "groq"
    return "gemini"


def _default_embeddings() -> str:
    provider = _env("LLM_PROVIDER", _default_provider())
    if provider == "gemini" and _has("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        return "gemini"
    # Word matching plus WordLlama meaning: no key, no network, and better than word matching alone.
    try:
        import wordllama  # noqa: F401
    except ImportError:
        return "hashing"
    return "hybrid"


@dataclass
class Settings:
    # A Groq key wins when present, then Gemini. LLM_PROVIDER overrides both.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", _default_provider()))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    # Gemini embeddings when the bot runs on Gemini; otherwise hybrid (word matching plus WordLlama meaning).
    embeddings: str = field(default_factory=lambda: _env("EMBEDDINGS", _default_embeddings()))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", ""))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL_UNPOOLED", _env("DATABASE_URL", _env("POSTGRES_URL", _env("PGVECTOR_URL", "")))))
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", ""))
    chroma_dir: Path = field(default_factory=lambda: Path(_env("CHROMA_DIR", str(ROOT / ".data" / "chroma"))))
    history_db: str = field(default_factory=lambda: _env("HISTORY_DB", f"sqlite:///{ROOT / '.data' / 'history.db'}"))
    knowledge_dir: Path = field(default_factory=lambda: Path(_env("KNOWLEDGE_DIR", str(ROOT / "knowledge"))))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    memory_k: int = field(default_factory=lambda: int(_env("MEMORY_K", "2")))
    history_turns: int = field(default_factory=lambda: int(_env("HISTORY_TURNS", "6")))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "900")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))

    def __post_init__(self):
        if not self.vector_store:
            self.vector_store = "pgvector" if self.database_url else "chroma"

    @property
    def collection(self) -> str:
        # A different embedder produces vectors of a different size and meaning,
        # so each embedder gets its own collection instead of silently mixing them.
        return f"askarchna_kb_{self.embeddings}"

    @property
    def memory_collection(self) -> str:
        return f"askarchna_memory_{self.embeddings}"
