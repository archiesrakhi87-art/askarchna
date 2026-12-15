"""Speech-to-text for the voicebot: Whisper on Groq turns a short recording into the question text.

The voicebot is a thin layer around the same RAG graph as the chat:

    browser mic (MediaRecorder) ─► POST /voice ─► Whisper on Groq ─► the same RAG answer ─► spoken by the browser

It reuses GROQ_API_KEY, so it needs no new account. STT_MODEL picks the Whisper model
(default ``whisper-large-v3-turbo``).
"""

from __future__ import annotations

import os

DEFAULT_STT_MODEL = "whisper-large-v3-turbo"

# Recording formats browsers produce, mapped to a file name Whisper accepts.
EXTENSIONS = {
    "audio/webm": "webm",   # Chrome, Edge, Firefox
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "mp4",     # Safari
    "video/mp4": "mp4",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/flac": "flac",
}

# Names Whisper would otherwise misspell. Whisper's prompt is a spelling hint, not an instruction.
VOCABULARY = ("AskArchna, Archna Kumari, SpendZen, UrbanrisePro, Kalpakkam, LangChain, LangGraph, "
              "RAG, pgvector, Supabase, Groq, n8n, Dell Boomi, UKG, Kronos.")


def extension_for(content_type: str) -> str | None:
    """'audio/webm;codecs=opus' -> 'webm'. None when the type isn't a recording Whisper takes."""
    main = (content_type or "").split(";", 1)[0].strip().lower()
    return EXTENSIONS.get(main)


def transcribe(audio: bytes, content_type: str, language: str | None = None) -> str:
    """Return what was said, as plain text. Raises on a missing key or a provider error."""
    ext = extension_for(content_type)
    if not ext:
        raise ValueError(f"unsupported audio type {content_type!r}")
    from groq import Groq  # installed with langchain-groq

    # A short, bounded wait: a stuck call should end in a clear error, not a spinner that never stops.
    client = Groq(timeout=float(os.environ.get("STT_TIMEOUT", "20")), max_retries=1)  # reads GROQ_API_KEY
    kwargs = {"language": language} if language else {}
    result = client.audio.transcriptions.create(
        file=(f"question.{ext}", audio),
        model=os.environ.get("STT_MODEL", "").strip() or DEFAULT_STT_MODEL,
        prompt=VOCABULARY,
        temperature=0.0,
        response_format="json",
        **kwargs,
    )
    return (getattr(result, "text", "") or "").strip()
