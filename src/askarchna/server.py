"""HTTP API so the chatbot can be embedded in SpendZen and UrbanrisePro (and reused by the voicebot).

Run: ``uvicorn askarchna.server:app --reload`` then POST /chat {"app": "spendzen", "session_id": "...", "message": "..."}
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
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


@lru_cache(maxsize=1)
def _bot():
    from .assistant import AppAssistant

    return AppAssistant()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "apps": sorted(APPS)}


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn) -> ChatOut:
    if body.app not in APPS:
        raise HTTPException(400, f"app must be one of {sorted(APPS)}")
    reply = _bot().ask(body.app, body.session_id, body.message)
    return ChatOut(answer=reply.answer, abstained=reply.abstained,
                   sources=[SourceOut(number=s.number, section=s.section, file=s.file) for s in reply.cited_sources])
