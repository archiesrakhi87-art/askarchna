"""Embedding model factory.

``hashing`` is a deliberately simple offline baseline: word and word-pair counts hashed into a fixed
number of dimensions, then L2-normalised. It needs no download and no key, so tests and CI can build a
real vector store. It only matches words, not meaning; use ``gemini`` or ``huggingface`` for real use.
"""

from __future__ import annotations

import hashlib
import os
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


class WordLlamaEmbeddings(Embeddings):
    """Meaning-aware token embeddings from WordLlama, whose small model ships inside the pip package.

    No key, no download and no network call: about 0.15 s to load and a few milliseconds per question.
    """

    def __init__(self):
        import shutil
        import tempfile
        from pathlib import Path

        import wordllama
        from wordllama import WordLlama

        # WordLlama looks for its bundled files under the wrong folder name, so point its cache at a
        # copy laid out the way it expects; downloads stay off so it never reaches the network.
        pkg = Path(wordllama.__file__).parent
        cache = Path(tempfile.gettempdir()) / "askarchna-wordllama"
        for sub, name in (("tokenizers", "l2_supercat_tokenizer_config.json"), ("weights", "l2_supercat_256.safetensors")):
            dest = cache / sub / name
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(pkg / sub / name, dest)
        self._model = WordLlama.load(cache_dir=cache, disable_download=True)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._model.embed(texts, norm=True).astype(float).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


class HybridEmbeddings(Embeddings):
    """Exact-word matching and WordLlama meaning in one vector.

    Both halves are unit length, so the cosine of two hybrid vectors is a weighted sum of the word score
    and the meaning score: names and product terms still match exactly, and paraphrases match too.
    """

    def __init__(self, meaning_weight: float = 0.7):
        import math

        self._words = HashingEmbeddings()
        self._meaning = WordLlamaEmbeddings()
        self._a = math.sqrt(1 - meaning_weight)
        self._b = math.sqrt(meaning_weight)

    def _join(self, words: list[list[float]], meaning: list[list[float]]) -> list[list[float]]:
        return [[self._a * x for x in w] + [self._b * y for y in m] for w, m in zip(words, meaning)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._join(self._words.embed_documents(texts), self._meaning.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._join([self._words.embed_query(text)], [self._meaning.embed_query(text)])[0]


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or Settings()
    kind = settings.embeddings
    if kind == "hashing":
        return HashingEmbeddings()
    if kind == "hybrid":
        return HybridEmbeddings(float(os.environ.get("HYBRID_MEANING_WEIGHT", "0.7")))
    if kind == "wordllama":
        return WordLlamaEmbeddings()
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
    raise ValueError(f"Unknown EMBEDDINGS={kind!r}. Use hashing, hybrid, wordllama, gemini, huggingface or openai.")
