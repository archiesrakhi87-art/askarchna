"""Text-to-speech for the voicebot: Deepgram's Aura-2 voice reads the answer aloud.

Only the bot's own answers are spoken (POST /voice, or POST /chat with "speak": true), so there is no
open endpoint that would let anyone spend the Deepgram credit on text of their choosing.

Set DEEPGRAM_API_KEY to switch it on. Without the key (or if Deepgram fails), /voice returns no audio
and the widget falls back to the browser's own voice, so the voicebot keeps talking either way.
TTS_VOICE picks the voice (default ``aura-2-thalia-en``; see Deepgram's voice list).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

DEEPGRAM_SPEAK_URL = "https://api.deepgram.com/v1/speak"
DEFAULT_VOICE = "aura-2-thalia-en"
MAX_CHARS = 2000  # Deepgram's limit per request for Aura-2


def enabled() -> bool:
    return bool(os.environ.get("DEEPGRAM_API_KEY", "").strip())


def speakable(answer: str) -> str:
    """Drop citation marks like [2] so they aren't read out, and tidy the spacing."""
    text = re.sub(r"\s*\[\d+\]", "", answer or "")
    return re.sub(r"\s+", " ", text).strip()


def synthesize(text: str, timeout: float = 10.0) -> bytes:
    """Return MP3 audio for the text. Raises when there is no key, the text is too long, or Deepgram fails."""
    key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set")
    if not text or len(text) > MAX_CHARS:
        raise ValueError(f"text must be 1 to {MAX_CHARS} characters")
    voice = os.environ.get("TTS_VOICE", "").strip() or DEFAULT_VOICE
    request = urllib.request.Request(
        f"{DEEPGRAM_SPEAK_URL}?model={urllib.request.quote(voice)}",
        data=json.dumps({"text": text}).encode(),
        headers={"Authorization": f"Token {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()
