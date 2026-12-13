"""Postgres helpers for hosting: one connection setup shared by the vector store and the chat memory.

Works with a Supabase project through its connection pooler. Prepared statements are turned off so
the same code runs behind a transaction-mode pooler too.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from urllib.parse import quote


def schema() -> str:
    """DATABASE_SCHEMA keeps AskArchna's tables in their own schema when it shares a database with an app."""
    name = os.environ.get("DATABASE_SCHEMA", "").strip()
    if name and not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", name):
        raise ValueError("DATABASE_SCHEMA must be lower-case letters, digits and underscores")
    return name


def sqlalchemy_url(url: str) -> str:
    """postgres://... or postgresql://... -> postgresql+psycopg://... (psycopg 3 driver)."""
    for prefix in ("postgresql+psycopg://", "postgresql://", "postgres://"):
        if url.startswith(prefix):
            out = "postgresql+psycopg://" + url[len(prefix):]
            if schema() and "search_path" not in out:
                path = quote(f"-csearch_path={schema()},public,extensions", safe="")
                out += ("&" if "?" in out else "?") + "options=" + path
            return out
    raise ValueError("DATABASE_URL must start with postgresql:// or postgres://")


def libpq_url(url: str) -> str:
    """The same address in the plain form psycopg expects."""
    return "postgresql://" + sqlalchemy_url(url)[len("postgresql+psycopg://"):]


@lru_cache(maxsize=4)
def get_engine(url: str):
    from sqlalchemy import create_engine

    # Small pool: a serverless function instance serves one request at a time.
    engine = create_engine(sqlalchemy_url(url), pool_size=2, max_overflow=2, pool_pre_ping=True,
                           pool_recycle=300, connect_args={"prepare_threshold": None})
    if schema():
        with engine.begin() as conn:
            conn.exec_driver_sql(f'CREATE SCHEMA IF NOT EXISTS "{schema()}"')
    return engine


def get_meta(url: str, key: str) -> str | None:
    from sqlalchemy import text

    with get_engine(url).begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS askarchna_meta (key text PRIMARY KEY, value text NOT NULL)"))
        return conn.execute(text("SELECT value FROM askarchna_meta WHERE key = :k"), {"k": key}).scalar()


def set_meta(url: str, key: str, value: str) -> None:
    from sqlalchemy import text

    with get_engine(url).begin() as conn:
        conn.execute(text("INSERT INTO askarchna_meta (key, value) VALUES (:k, :v) "
                          "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value"), {"k": key, "v": value})


def ping(url: str) -> bool:
    from sqlalchemy import text

    with get_engine(url).connect() as conn:
        return conn.execute(text("SELECT 1")).scalar() == 1


def delete_session_memories(url: str, collection: str, session: str) -> None:
    from sqlalchemy import text

    with get_engine(url).begin() as conn:
        conn.execute(text(
            "DELETE FROM langchain_pg_embedding WHERE cmetadata->>'session' = :s AND collection_id = "
            "(SELECT uuid FROM langchain_pg_collection WHERE name = :c)"), {"s": session, "c": collection})


class AdvisoryLock:
    """Session-level Postgres lock so two cold starts don't build the index at the same time."""

    def __init__(self, url: str, key: int = 7_734_210):
        self.url, self.key, self.conn = url, key, None

    def __enter__(self):
        from sqlalchemy import text

        self.conn = get_engine(self.url).connect()
        self.conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": self.key})
        self.conn.commit()
        return self

    def __exit__(self, *exc):
        from sqlalchemy import text

        self.conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": self.key})
        self.conn.commit()
        self.conn.close()
