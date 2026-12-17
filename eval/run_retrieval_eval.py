"""Retrieval check: for each labelled question, is the right page in the top k? Reports hit@1, hit@k and MRR.

No LLM and no API key needed with EMBEDDINGS=hashing. Compare embedders by running with a different EMBEDDINGS.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from askarchna.assistant import named_sections, pin_named  # noqa: E402
from askarchna.config import Settings  # noqa: E402
from askarchna.ingest import build_index  # noqa: E402
from askarchna.vectorstore import get_vector_store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--no-rebuild", action="store_true")
    args = ap.parse_args()
    settings = Settings()
    if not args.no_rebuild:
        build_index(settings)
    store = get_vector_store(settings.collection, settings)
    named = named_sections(settings)  # the live bot puts a section the question names first
    rows = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line]
    hit1 = hitk = rr = 0.0
    misses = []
    for row in rows:
        docs = store.similarity_search(row["q"], k=args.k, filter={"app": row["app"]})
        docs = pin_named(row["q"], docs, named.get(row["app"], {}), args.k)[:args.k]  # score the top k only
        files = [d.metadata["source"] for d in docs]
        if files and files[0] == row["source"]:
            hit1 += 1
        if row["source"] in files:
            hitk += 1
            rr += 1 / (files.index(row["source"]) + 1)
        else:
            misses.append((row["q"], row["source"], files[:2]))
    n = len(rows)
    print(f"embeddings={settings.embeddings} questions={n} hit@1={hit1/n:.2f} hit@{args.k}={hitk/n:.2f} MRR={rr/n:.2f}")
    for q, want, got in misses:
        print(f"  miss: {q!r} wanted {want}, got {got}")


if __name__ == "__main__":
    main()
