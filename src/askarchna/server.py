"""HTTP API so the chatbot can be embedded in SpendZen and UrbanrisePro (and reused by the voicebot).

Run: ``uvicorn askarchna.server:app --reload`` then POST /chat {"app": "spendzen", "session_id": "...", "message": "..."}
"""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import APPS

log = logging.getLogger("askarchna")

app = FastAPI(title="AskArchna", version="0.1.0")
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"], allow_headers=["*"])


class ChatIn(BaseModel):
    app: str
    session_id: str = Field(min_length=4, max_length=64)
    message: str = Field(min_length=1, max_length=1000)


class SourceOut(BaseModel):
    number: int
    section: str
    file: str


class ChatOut(BaseModel):
    answer: str
    sources: list[SourceOut]
    abstained: bool


# Small per-visitor limit so a public chat button can't use up the free LLM quota.
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_10_MIN", "20"))
_hits: dict[str, deque] = defaultdict(deque)


def _allow(client: str) -> bool:
    now, window = time.monotonic(), _hits[client]
    while window and now - window[0] > 600:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        return False
    window.append(now)
    return True


@lru_cache(maxsize=1)
def _bot():
    from .assistant import AppAssistant
    from .config import Settings
    from .ingest import ensure_index

    settings = Settings()
    # A fresh host, or a deploy that changed the knowledge pages: (re)build the index first.
    ensure_index(settings)
    return AppAssistant(settings)


@app.get("/health")
def health(db: bool = False) -> dict:
    """Liveness check. ``?db=1`` also touches the database, which the daily cron uses so a free
    Supabase project counts as active and isn't paused."""
    out = {"ok": True, "apps": sorted(APPS)}
    if db:
        from .config import Settings
        from .db import ping

        settings = Settings()
        if not settings.database_url:
            out["db"] = "not configured"
        else:
            try:
                out["db"] = ping(settings.database_url)
            except Exception as exc:  # report the kind of failure, never the address or password
                out["db"] = False
                out["db_error"] = _db_reason(exc)
    return out


_DB_REASONS = (
    ("password authentication failed", "wrong database password"),
    ("tenant or user not found", "wrong user name for the Supabase pooler"),
    ("could not translate host name", "database host not found"),
    ("name or service not known", "database host not found"),
    ("network is unreachable", "network unreachable (use the Session pooler address, not the direct one)"),
    ("timeout", "database connection timed out"),
    ("must start with postgresql", "DATABASE_URL must start with postgresql://"),
    ("invalid dsn", "DATABASE_URL is not a valid address"),
    ("invalid uri", "DATABASE_URL is not a valid address"),
)


def _db_reason(exc: Exception) -> str:
    text = str(exc).lower()
    for needle, reason in _DB_REASONS:
        if needle in text:
            return reason
    return type(exc).__name__


_CHAT_REASONS = (
    ("api key not valid", "the Gemini key was rejected (check GOOGLE_API_KEY)"),
    ("api_key_invalid", "the Gemini key was rejected (check GOOGLE_API_KEY)"),
    ("permission_denied", "the Gemini key is not allowed to use this model"),
    ("api key", "no Gemini key found (add GOOGLE_API_KEY)"),
    ("google_api_key", "no Gemini key found (add GOOGLE_API_KEY)"),
    ("credentials", "no Gemini key found (add GOOGLE_API_KEY)"),
    ("resource_exhausted", "the free Gemini quota is used up for now"),
    ("429", "the free Gemini quota is used up for now"),
    ("not found for api version", "the Gemini model name is not available"),
    ("is not found", "the Gemini model name is not available"),
)


def _chat_reason(exc: Exception) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    for needle, reason in _CHAT_REASONS:
        if needle in text:
            return "The assistant is not available right now: " + reason
    if isinstance(exc, ModuleNotFoundError) and exc.name:
        return f"The assistant is not available right now: the server is missing the {exc.name} package."
    db = _db_reason(exc)
    if db != type(exc).__name__:
        return "The assistant is not available right now: " + db
    return f"The assistant is not available right now ({type(exc).__name__})."


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request) -> ChatOut:
    client = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?")
    if not _allow(client):
        raise HTTPException(429, "Too many questions in a short time. Please try again in a few minutes.")
    if body.app not in APPS:
        raise HTTPException(400, f"app must be one of {sorted(APPS)}")
    try:
        reply = _bot().ask(body.app, body.session_id, body.message)
    except HTTPException:
        raise
    except Exception as exc:  # log the details for the owner, show visitors a short, safe reason
        log.exception("chat failed")
        _bot.cache_clear()
        raise HTTPException(503, _chat_reason(exc)) from None
    return ChatOut(answer=reply.answer, abstained=reply.abstained,
                   sources=[SourceOut(number=s.number, section=s.section, file=s.file) for s in reply.cited_sources])
