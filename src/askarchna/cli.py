"""Command line: ``askarchna ingest``, ``askarchna ask``, ``askarchna chat``."""

from __future__ import annotations

import argparse
import uuid

from .config import APPS, Settings


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> None:
    _load_env()
    parser = argparse.ArgumentParser(prog="askarchna")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="(re)build the knowledge-base index")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("app", choices=sorted(APPS))
    ask.add_argument("question")
    chat = sub.add_parser("chat", help="interactive chat with memory")
    chat.add_argument("app", choices=sorted(APPS))
    chat.add_argument("--session", default=None)
    args = parser.parse_args(argv)

    settings = Settings()
    if args.cmd == "ingest":
        from .ingest import ensure_index, split_documents, load_documents

        ensure_index(settings, force=True)
        n = len(split_documents(load_documents(settings.knowledge_dir), settings.chunk_size, settings.chunk_overlap))
        print(f"Indexed {n} chunks into {settings.vector_store}:{settings.collection} "
              f"(embeddings: {settings.embeddings})")
        return

    from .assistant import AppAssistant

    bot = AppAssistant(settings)
    if args.cmd == "ask":
        _print(bot.ask(args.app, f"cli-{uuid.uuid4().hex[:8]}", args.question))
        return
    session = args.session or f"cli-{uuid.uuid4().hex[:8]}"
    print(f"Chatting with the {APPS[args.app]['name']} assistant (session {session}). Ctrl-D to quit.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if q:
            _print(bot.ask(args.app, session, q))


def _print(reply) -> None:
    print(f"\n{reply.answer}")
    for s in reply.cited_sources:
        print(f"  [{s.number}] {s.section} ({s.file})")
    if reply.invalid_citations:
        print(f"  warning: answer cited sources that don't exist: {reply.invalid_citations}")


if __name__ == "__main__":
    main()
