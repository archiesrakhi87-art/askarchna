"""Embedding model factory.

``hashing`` is a deliberately simple offline baseline: word and word-pair counts hashed into a fixed
number of dimensions, then L2-normalised. It needs no download and no key, so tests and CI can build a
real vector store. It only matches words, not meaning; use ``gemini`` or ``huggingface`` for real use.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
from langchain_core.embeddings import Embeddings

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9₹$]+(?:[.'][a-z0-9]+)*")
_STOP = frozenset(
    "a an the and or of to in on for is are was be can do does how what when where which who why with my i "
    "you your it its this that at by as from if me we our us there their them get".split()
)


class HashingEmbeddings(Embeddings):
    """Words and word pairs hashed into ``n_features`` slots, counted (log-damped), then L2-normalised.

    Pure numpy (no scikit-learn), so the hosted install stays small.
    """

    def __init__(self, n_features: int = 2**13):  # pgvector stores at most 16,000 dimensions
        self.n_features = n_features

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]
        # crude plural folding so "subscriptions" matches "subscription"
        return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words]

    def _slot(self, term: str) -> int:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.n_features

    def _vector(self, text: str) -> list[float]:
        words = self._tokens(text)
        terms = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        vec = np.zeros(self.n_features, dtype=np.float32)
        for term in terms:
            vec[self._slot(term)] += 1.0
        vec = np.log1p(vec)  # damp repeated words
        norm = float(np.linalg.norm(vec))
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or Settings()
    kind = settings.embeddings
    if kind == "hashing":
        return HashingEmbeddings()
    if kind == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=settings.embedding_model or "models/gemini-embedding-001")
    if kind == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model or "BAAI/bge-small-en-v1.5",
            encode_kwargs={"normalize_embeddings": True},
        )
    if kind == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model or "text-embedding-3-small")
    raise ValueError(f"Unknown EMBEDDINGS={kind!r}. Use hashing, gemini, huggingface or openai.")
