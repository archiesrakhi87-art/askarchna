"""HTTP API so the chatbot can be embedded in SpendZen and UrbanrisePro (and reused by the voicebot).

Run: ``uvicorn askarchna.server:app --reload`` then POST /chat {"app": "spendzen", "session_id": "...", "message": "..."}
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import APPS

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
        out["db"] = ping(settings.database_url) if settings.database_url else "not configured"
    return out


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request) -> ChatOut:
    client = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?")
    if not _allow(client):
        raise HTTPException(429, "Too many questions in a short time. Please try again in a few minutes.")
    if body.app not in APPS:
        raise HTTPException(400, f"app must be one of {sorted(APPS)}")
    reply = _bot().ask(body.app, body.session_id, body.message)
    return ChatOut(answer=reply.answer, abstained=reply.abstained,
                   sources=[SourceOut(number=s.number, section=s.section, file=s.file) for s in reply.cited_sources])
