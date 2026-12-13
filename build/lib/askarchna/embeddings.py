"""Embedding model factory.

``hashing`` is a deliberately simple offline baseline: word and word-pair counts hashed into a fixed
number of dimensions, then L2-normalised. It needs no download and no key, so tests and CI can build a
real vector store. It only matches words, not meaning; use ``gemini`` or ``huggingface`` for real use.
"""

from __future__ import annotations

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
    def __init__(self, n_features: int = 2**13):  # pgvector stores at most 16,000 dimensions
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vec = HashingVectorizer(
            n_features=n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
            tokenizer=self._tokens,
            token_pattern=None,
            lowercase=False,
        )

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]
        # crude plural folding so "subscriptions" matches "subscription"
        return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        matrix = self._vec.transform(texts).toarray().astype(np.float32)
        return matrix.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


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
