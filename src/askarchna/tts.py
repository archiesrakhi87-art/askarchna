"""Text-to-speech for the voicebot: Deepgram's Aura-2 voice reads the answer aloud.

Only the bot's own answers are spoken. POST /chat (with "speak": true) and POST /voice return an
``audio_url`` whose token is signed by the server for that one answer and runs out after a few minutes,
so GET /speak can't be used to spend the Deepgram credit on text of anyone's choosing. GET /speak
streams the MP3 as Deepgram makes it, so the browser starts playing within a second or so.

Set DEEPGRAM_API_KEY to switch it on. Without the key (or if Deepgram fails), /voice returns no audio
and the widget falls back to the browser's own voice, so the voicebot keeps talking either way.
TTS_VOICE picks the voice (default ``aura-2-thalia-en``; see Deepgram's voice list).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
import urllib.request
from collections.abc import Iterator

DEEPGRAM_SPEAK_URL = "https://api.deepgram.com/v1/speak"
DEFAULT_VOICE = "aura-2-thalia-en"
MAX_CHARS = 2000  # Deepgram's limit per request for Aura-2


def enabled() -> bool:
    return bool(os.environ.get("DEEPGRAM_API_KEY", "").strip())


def speakable(answer: str) -> str:
    """Drop citation marks like [2] so they aren't read out, and tidy the spacing."""
    text = re.sub(r"\s*\[\d+\]", "", answer or "").replace("*", "")
    return re.sub(r"\s+", " ", text).strip()


TOKEN_SECONDS = 600


def _secret() -> bytes:
    explicit = os.environ.get("SPEAK_SECRET", "").strip()
    if explicit:
        return explicit.encode()
    # Derived from the Deepgram key, so nothing extra to set up; the key itself never leaves the server.
    return hmac.new(os.environ.get("DEEPGRAM_API_KEY", "").encode(), b"askarchna-speak", hashlib.sha256).digest()


def sign(text: str, now: float | None = None) -> str:
    """A token that lets GET /speak read exactly this text aloud for the next few minutes."""
    body = json.dumps({"t": text, "e": int((time.time() if now is None else now) + TOKEN_SECONDS)}, separators=(",", ":")).encode()
    payload = base64.urlsafe_b64encode(body).decode().rstrip("=")
    mac = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{mac}"


def verify(token: str, now: float | None = None) -> str | None:
    """The text a valid, unexpired token carries; None for anything else."""
    try:
        payload, mac = token.rsplit(".", 1)
        good = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(mac, good):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if data["e"] < (time.time() if now is None else now):
            return None
        return str(data["t"])
    except Exception:  # noqa: BLE001 - any malformed token is simply invalid
        return None


def _request(text: str) -> urllib.request.Request:
    key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set")
    if not text or len(text) > MAX_CHARS:
        raise ValueError(f"text must be 1 to {MAX_CHARS} characters")
    voice = os.environ.get("TTS_VOICE", "").strip() or DEFAULT_VOICE
    return urllib.request.Request(
        f"{DEEPGRAM_SPEAK_URL}?model={urllib.request.quote(voice)}",
        data=json.dumps({"text": text}).encode(),
        headers={"Authorization": f"Token {key}", "Content-Type": "application/json"},
        method="POST",
    )


def stream(text: str, timeout: float = 10.0) -> Iterator[bytes]:
    """Yield the MP3 in pieces as Deepgram sends them. The connection is opened before the first piece."""
    response = urllib.request.urlopen(_request(text), timeout=timeout)

    def pieces() -> Iterator[bytes]:
        with response:
            while chunk := response.read(8192):
                yield chunk
    return pieces()


def synthesize(text: str, timeout: float = 10.0) -> bytes:
    """Return MP3 audio for the text. Raises when there is no key, the text is too long, or Deepgram fails."""
    with urllib.request.urlopen(_request(text), timeout=timeout) as response:
        return response.read()
