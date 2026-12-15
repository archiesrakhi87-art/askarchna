"""HTTP API so the chatbot can be embedded in SpendZen and UrbanrisePro, and spoken to through the voicebot.

Run: ``uvicorn askarchna.server:app --reload`` then POST /chat {"app": "spendzen", "session_id": "...", "message": "..."}
Voice: POST /voice?app=portfolio&session_id=... with the raw recording as the body (Content-Type audio/webm).
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import APPS

log = logging.getLogger("askarchna")
if not log.handlers:  # show the voice stage timings in the Vercel logs
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)

app = FastAPI(title="AskArchna", version="0.1.0")
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"], allow_headers=["*"])


class ChatIn(BaseModel):
    app: str
    session_id: str = Field(min_length=4, max_length=64)
    message: str = Field(min_length=1, max_length=1000)
    # The voicebot sends what the browser heard and asks for the answer read aloud too.
    speak: bool = False


class SourceOut(BaseModel):
    number: int
    section: str
    file: str


class ChatOut(BaseModel):
    answer: str
    sources: list[SourceOut]
    abstained: bool
    # A link (on this API) that streams Deepgram reading the answer, only when asked for.
    # None means "use the browser's own voice".
    audio_url: str | None = None
    audio_type: str | None = None
    timings: dict[str, int] | None = None  # milliseconds per step, to see where the time goes
    retrieved: list[str] | None = None  # pages the search found, cited or not, to check retrieval live
    searched_for: str | None = None  # the question after follow-ups are rewritten to stand alone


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


def _clean(exc: Exception) -> str:
    """A short, key-free summary of a provider error for the owner's health check."""
    text = re.sub(r"AIza[\w\-]{10,}", "[key]", f"{type(exc).__name__}: {exc}")
    text = re.sub(r"https?://\S+", "[link]", text)
    return " ".join(text.split())[:300]


_llm_check: dict = {"at": -1e9, "result": {}}


def _check_llm() -> dict:
    """Owner check: one tiny embedding and one tiny answer. Cached a minute so it can't drain the quota."""
    if time.monotonic() - _llm_check["at"] < 60:
        return _llm_check["result"]
    _llm_check["at"] = time.monotonic()
    _llm_check["result"] = result = _run_llm_check()
    return result


def _run_llm_check() -> dict:
    from .config import Settings
    from .embeddings import get_embeddings
    from .llm import get_llm

    settings, out = Settings(), {}
    out["provider"], out["embeddings"] = settings.llm_provider, settings.embeddings
    try:
        out["embed_ok"] = len(get_embeddings(settings).embed_query("hello")) > 0
    except Exception as exc:
        out["embed_ok"], out["embed_error"] = False, _clean(exc)
    try:
        get_llm(settings).invoke("Reply with the word ok.")
        out["llm_ok"] = True
    except Exception as exc:
        out["llm_ok"], out["llm_error"] = False, _clean(exc)
    return out


@app.get("/health")
def health(request: Request, db: bool = False, llm: bool = False, voice: bool = False, warm: bool = False) -> dict:
    """Liveness check. ``?db=1`` also touches the database, which the daily cron uses so a free
    Supabase project counts as active and isn't paused. ``?voice=1`` checks the voicebot's
    speech-to-text and text-to-speech with a built-in recording (rate-limited like a question)."""
    out = {"ok": True, "apps": sorted(APPS)}
    if warm:
        # The widget calls this when the chat opens, so a cold start happens while the visitor is still
        # reading or typing instead of after their first question.
        started = time.monotonic()
        try:
            _bot()
            out["warm_ms"] = round((time.monotonic() - started) * 1000)
        except Exception:  # noqa: BLE001 - the first question reports the real reason
            _bot.cache_clear()
            out["warm"] = False
    from . import tts
    out["voice"] = "deepgram" if tts.enabled() else "browser"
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
    if llm:
        out.update(_check_llm())
    if voice:
        if not _allow(_client(request)):
            raise HTTPException(429, "Too many checks in a short time. Please try again in a few minutes.")
        out.update(_check_voice())
    return out


def _check_voice() -> dict:
    """Time each outside call the voicebot makes, and report a short reason when one fails."""
    from . import stt, tts
    from .voice_check import SAMPLE, SAMPLE_TYPE

    out: dict = {}
    start = time.monotonic()
    try:
        out["stt_text"] = stt.transcribe(SAMPLE, SAMPLE_TYPE, "en")
        out["stt_ok"] = True
    except Exception as exc:
        out["stt_ok"] = False
        out["stt_error"] = _chat_reason(exc)
    out["stt_ms"] = round((time.monotonic() - start) * 1000)
    if tts.enabled():
        start = time.monotonic()
        try:
            out["tts_bytes"] = len(tts.synthesize("Hello, this is AskArchna."))
            out["tts_ok"] = True
        except Exception as exc:
            out["tts_ok"] = False
            out["tts_error"] = _clean(exc)
        out["tts_ms"] = round((time.monotonic() - start) * 1000)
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
    ("invalid api key", "the AI key was rejected (check GROQ_API_KEY or GOOGLE_API_KEY)"),
    ("api key", "no AI key found (add GROQ_API_KEY or GOOGLE_API_KEY)"),
    ("groq_api_key", "no AI key found (add GROQ_API_KEY or GOOGLE_API_KEY)"),
    ("google_api_key", "no AI key found (add GROQ_API_KEY or GOOGLE_API_KEY)"),
    ("credentials", "no AI key found (add GROQ_API_KEY or GOOGLE_API_KEY)"),
    ("rate limit", "the free AI quota is used up for now"),
    ("connection error", "the AI service could not be reached"),
    ("credits are depleted", "the Gemini key's Google project has no prepaid credits left (use a free-tier key)"),
    ("resource_exhausted", "the free AI quota is used up for now"),
    ("quota", "the free AI quota is used up for now"),
    ("not found for api version", "the Gemini model name is not available"),
    ("is not found", "the Gemini model name is not available"),
)


def _quota_detail(text: str) -> str:
    """Which model and limit Google named, if any. These are public names, never keys."""
    bits = []
    for label, pat in (("model", r"model[\"']?\s*[:=]\s*[\"']?([\w.\-/]+)"),
                       ("metric", r"metric[\"']?\s*[:=]\s*[\"']?([\w.\-/]+)"),
                       ("limit", r"limit[\"']?\s*[:=]\s*[\"']?(\d+)")):
        m = re.search(pat, text)
        if m:
            bits.append(f"{label} {m.group(1)}")
    return f" ({', '.join(bits)})" if bits else ""


def _chat_reason(exc: Exception) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    for needle, reason in _CHAT_REASONS:
        if needle in text:
            extra = _quota_detail(text) if "quota" in reason else ""
            return "The assistant is not available right now: " + reason + extra
    if isinstance(exc, ModuleNotFoundError) and exc.name:
        return f"The assistant is not available right now: the server is missing the {exc.name} package."
    db = _db_reason(exc)
    if db != type(exc).__name__:
        return "The assistant is not available right now: " + db
    return f"The assistant is not available right now ({type(exc).__name__})."


def _client(request: Request) -> str:
    return request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?")


def _save_turn(bot, app_key: str, session_id: str, message: str, answer: str) -> None:
    try:
        bot.save_turn(app_key, session_id, message, answer)
    except Exception:  # noqa: BLE001 - the visitor already has the answer; just log it
        log.exception("saving the turn to long-term memory failed")


def _answer(app_key: str, session_id: str, message: str, spoken: bool = False,
            background: BackgroundTasks | None = None) -> ChatOut:
    """The one RAG path that both the chat box and the voicebot use.

    With background tasks, the long-term memory write runs after the reply is sent, so it adds no wait.
    """
    stage = "while building the index"
    try:
        bot = _bot()
        stage = "while answering"
        reply = bot.ask(app_key, session_id, message, spoken=spoken, save_memory=background is None)
        if background is not None:
            background.add_task(_save_turn, bot, app_key, session_id, message, reply.answer)
    except Exception as exc:  # log the details for the owner, show visitors a short, safe reason
        log.exception("chat failed %s", stage)
        _bot.cache_clear()
        raise HTTPException(503, f"{_chat_reason(exc)} [{stage}]") from None
    return ChatOut(answer=reply.answer, abstained=reply.abstained, timings=dict(reply.timings or {}),
                   sources=[SourceOut(number=s.number, section=s.section, file=s.file) for s in reply.cited_sources],
                   retrieved=[f"{s.file} > {s.section}" for s in reply.sources],
                   searched_for=reply.standalone_question)


def _spoken(reply: ChatOut) -> ChatOut:
    """Attach a short-lived link that reads the bot's own answer aloud. Without Deepgram, the browser speaks."""
    from . import tts

    text = tts.speakable(reply.answer)[: tts.MAX_CHARS]
    if tts.enabled() and text:
        reply.audio_url, reply.audio_type = "/speak?t=" + tts.sign(text), "audio/mpeg"
    return reply


@app.get("/speak", include_in_schema=False)
def speak(t: str, request: Request):
    """Stream Deepgram's reading of an answer this server just gave (see tts.sign)."""
    from fastapi.responses import StreamingResponse

    from . import tts

    text = tts.verify(t)
    if text is None:
        raise HTTPException(403, "This spoken answer has expired. Please ask again.")
    if not _allow("speak:" + _client(request)):
        raise HTTPException(429, "Too many spoken answers in a short time. Please try again in a few minutes.")
    try:
        pieces = tts.stream(text)
    except Exception as exc:  # the widget falls back to the browser's voice
        log.warning("text-to-speech failed: %s", _clean(exc))
        raise HTTPException(503, "The voice isn't available right now.") from None
    return StreamingResponse(pieces, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request, background: BackgroundTasks) -> ChatOut:
    if not _allow(_client(request)):
        raise HTTPException(429, "Too many questions in a short time. Please try again in a few minutes.")
    if body.app not in APPS:
        raise HTTPException(400, f"app must be one of {sorted(APPS)}")
    reply = _answer(body.app, body.session_id, body.message, spoken=body.speak, background=background)
    return _spoken(reply) if body.speak else reply


class VoiceOut(ChatOut):
    transcript: str


# Vercel caps a request body at 4.5 MB; a 30 second voice note is about 0.2 MB.
VOICE_MAX_BYTES = int(os.environ.get("VOICE_MAX_BYTES", str(4_000_000)))


@app.post("/voice", response_model=VoiceOut)
async def voice(request: Request, background: BackgroundTasks,
                app_key: str = Query(alias="app"),
                session_id: str = Query(min_length=4, max_length=64),
                lang: str | None = Query(default=None, pattern=r"^[a-z]{2}$")) -> VoiceOut:
    """Voicebot: the body is the raw recording (Content-Type audio/webm, audio/mp4, ...).

    Whisper turns it into text, then it is answered exactly like a typed question, in the same
    session, so voice and typed questions share one memory. Deepgram reads the answer aloud when
    DEEPGRAM_API_KEY is set; otherwise (or if it fails) the browser speaks it with its own voice.
    """
    from . import stt

    if not _allow(_client(request)):
        raise HTTPException(429, "Too many questions in a short time. Please try again in a few minutes.")
    if app_key not in APPS:
        raise HTTPException(400, f"app must be one of {sorted(APPS)}")
    content_type = request.headers.get("content-type", "")
    if not stt.extension_for(content_type):
        raise HTTPException(415, "Send the recording as audio (for example audio/webm or audio/mp4).")
    audio = await request.body()
    if not audio:
        raise HTTPException(400, "The recording was empty.")
    if len(audio) > VOICE_MAX_BYTES:
        raise HTTPException(413, "That recording is too long. Please ask in under 30 seconds.")
    started = time.monotonic()
    log.info("voice: %d bytes of %s", len(audio), content_type)
    try:
        transcript = await run_in_threadpool(stt.transcribe, audio, content_type, lang)
    except Exception as exc:
        log.exception("transcription failed")
        raise HTTPException(503, f"{_chat_reason(exc)} [while listening]") from None
    transcript = transcript[:1000]
    log.info("voice: heard %d characters after %d ms", len(transcript), (time.monotonic() - started) * 1000)
    if not transcript:
        raise HTTPException(422, "I couldn't hear a question in that recording. Please try again.")
    listen_ms = round((time.monotonic() - started) * 1000)
    reply = await run_in_threadpool(_answer, app_key, session_id, transcript, True, background)
    log.info("voice: answered after %d ms", (time.monotonic() - started) * 1000)
    reply = _spoken(reply)
    reply.timings = {"listen": listen_ms, **(reply.timings or {})}
    log.info("voice: done after %d ms (timings %s)", (time.monotonic() - started) * 1000, reply.timings)
    return VoiceOut(transcript=transcript, **reply.model_dump())

_VOICE_TEST_PAGE = """<!doctype html><meta charset="utf-8"><title>AskArchna voice test</title>
<body style="font:15px system-ui;margin:24px">
<p>Sends a built-in spoken question to <code>POST /voice</code> from this same site and shows what comes back.</p>
<button id="go">Run voice test</button> <button id="text">Run text-and-speak test</button><pre id="out"></pre>
<script>
document.getElementById("text").onclick = async function () {
  var out = document.getElementById("out"), t0 = performance.now();
  out.textContent = "Sending...";
  try {
    var r = await fetch("/chat", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({app: "portfolio", session_id: new URLSearchParams(location.search).get("sid") || ("voicetest" + Date.now()), message: new URLSearchParams(location.search).get("q") || "What is AskArchna built with?", speak: !new URLSearchParams(location.search).has("text")})});
    var body = await r.json(), t1 = performance.now(), extra = "";
    if (body.audio_url) {
      var s = await fetch(body.audio_url), reader = s.body.getReader(), first = 0, size = 0, part;
      while (!(part = await reader.read()).done) { if (!first) first = performance.now(); size += part.value.length; }
      extra = "\\nvoice: HTTP " + s.status + ", first sound after " + Math.round(first - t1) + " ms, all " + size + " bytes after " + Math.round(performance.now() - t1) + " ms";
      body.audio_url = body.audio_url.length + " characters";
    }
    out.textContent = "HTTP " + r.status + " after " + Math.round(t1 - t0) + " ms" + extra + "\\n" + JSON.stringify(body, null, 2);
  } catch (e) { out.textContent = "Failed after " + Math.round(performance.now() - t0) + " ms: " + e; }
};
document.getElementById("go").onclick = async function () {
  var out = document.getElementById("out"), t0 = performance.now();
  out.textContent = "Sending...";
  try {
    var audio = await (await fetch("/voice-sample")).blob();
    var r = await fetch("/voice?app=portfolio&session_id=voicetest" + Date.now() + "&lang=en",
      {method: "POST", headers: {"Content-Type": "audio/webm"}, body: audio});
    var body = await r.json(), t1 = performance.now(), extra = "";
    if (body.audio_url) {
      var s = await fetch(body.audio_url), reader = s.body.getReader(), first = 0, size = 0, part;
      while (!(part = await reader.read()).done) { if (!first) first = performance.now(); size += part.value.length; }
      extra = "\\nvoice: HTTP " + s.status + ", first sound after " + Math.round(first - t1) + " ms, all " + size + " bytes after " + Math.round(performance.now() - t1) + " ms";
      body.audio_url = body.audio_url.length + " characters";
    }
    out.textContent = "HTTP " + r.status + " after " + Math.round(t1 - t0) + " ms" + extra + "\\n" + JSON.stringify(body, null, 2);
  } catch (e) { out.textContent = "Failed after " + Math.round(performance.now() - t0) + " ms: " + e; }
};
</script>"""


@app.get("/voice-test", include_in_schema=False)
def voice_test_page():
    """A same-site page for checking the live /voice upload path end to end."""
    from fastapi.responses import HTMLResponse

    return HTMLResponse(_VOICE_TEST_PAGE)


@app.get("/voice-sample", include_in_schema=False)
def voice_sample():
    from fastapi.responses import Response

    from .voice_check import SAMPLE, SAMPLE_TYPE

    return Response(SAMPLE, media_type=SAMPLE_TYPE)
