"""Offline tests: hashing embeddings, Chroma in a temp folder, and fake chat models. No keys, no network."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from askarchna.assistant import AppAssistant, check_citations
from askarchna.config import ROOT, Settings
from askarchna.ingest import build_index, load_documents, split_documents
from askarchna.llm import EchoSourcesLLM


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS", "hashing")
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("HISTORY_DB", f"sqlite:///{tmp_path / 'history.db'}")
    s = Settings()
    build_index(s)
    return s


def test_chunks_carry_app_and_heading_trail():
    chunks = split_documents(load_documents(ROOT / "knowledge"))
    assert {c.metadata["app"] for c in chunks} == {"spendzen", "urbanrisepro", "portfolio"}
    assert all(c.metadata["section"] for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_retrieval_is_filtered_to_one_app(settings):
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    docs = bot.kb.similarity_search("how much does it cost", k=6, filter={"app": "urbanrisepro"})
    assert docs and all(d.metadata["app"] == "urbanrisepro" for d in docs)


def test_answer_cites_real_sources_and_saves_history(settings):
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    reply = bot.ask("spendzen", "s1", "Do I need to connect my bank account?")
    assert reply.cited == [1] and not reply.invalid_citations
    assert reply.sources[0].file.startswith("spendzen/")
    assert [m.type for m in bot.history("spendzen", "s1")] == ["human", "ai"]


def test_follow_up_is_condensed_with_history(settings):
    llm = GenericFakeChatModel(messages=iter([
        AIMessage(content="SpendZen never asks for bank credentials [1]."),
        AIMessage(content="What does the SpendZen Plus plan cost per year?"),   # condensed question
        AIMessage(content="Plus is $26 per year [1]."),
    ]))
    bot = AppAssistant(settings, llm=llm)
    bot.ask("spendzen", "s2", "Do I need my bank?")
    reply = bot.ask("spendzen", "s2", "and Plus yearly?")
    assert reply.standalone_question == "What does the SpendZen Plus plan cost per year?"
    assert any("pricing" in s.file for s in reply.sources)


def test_long_term_memory_recalls_turns_outside_the_window(settings):
    settings.history_turns = 1
    settings.memory_k = 3
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    bot.ask("urbanrisepro", "s3", "I need an electrician in Kalpakkam")
    bot.ask("urbanrisepro", "s3", "How do I pay for a booking?")
    reply = bot.ask("urbanrisepro", "s3", "Which electrician in Kalpakkam did I ask about?")
    assert any("electrician in Kalpakkam" in m for m in reply.memories)


def test_memory_is_private_to_each_session(settings):
    settings.history_turns = 1
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    bot.ask("urbanrisepro", "alice", "I need an electrician in Kalpakkam")
    reply = bot.ask("urbanrisepro", "bob", "electrician in Kalpakkam")
    assert reply.memories == []


def test_invalid_citations_are_flagged():
    assert check_citations("Yes [1], and [3] and [1].", 2) == ([1], [3])


def test_reset_clears_history(settings):
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    bot.ask("spendzen", "s4", "What plans are there?")
    bot.reset("spendzen", "s4")
    assert bot.history("spendzen", "s4") == []


def test_portfolio_assistant_answers_about_her_work(settings):
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    reply = bot.ask("portfolio", "p1", "Which Dell Boomi certifications does she have?")
    assert reply.sources and all(s.file.startswith("portfolio/") for s in reply.sources)
    assert reply.cited == [1] and not reply.abstained


def test_portfolio_refusal_points_to_contact():
    from askarchna.config import app_refusal
    assert "Contact section" in app_refusal("portfolio")
    assert app_refusal("spendzen") == "I can't answer that from the SpendZen help content."


def test_api_limits_each_visitor(monkeypatch):
    pytest.importorskip("fastapi")
    from askarchna import server
    monkeypatch.setattr(server, "RATE_LIMIT", 2)
    server._hits.clear()
    assert server._allow("1.2.3.4") and server._allow("1.2.3.4")
    assert not server._allow("1.2.3.4") and server._allow("5.6.7.8")


def test_normalize_citations_handles_model_styles():
    from askarchna.assistant import check_citations, normalize_citations
    text = normalize_citations("Built SpendZen【3】 and DocQA【1†L2-L5】, see also [2, 4].")
    assert text == "Built SpendZen[3] and DocQA[1], see also [2][4]."
    assert check_citations(text, 4) == ([3, 1, 2, 4], [])


def _voice_client(monkeypatch, transcript="What is AskArchna built with?"):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from askarchna import server, stt
    from askarchna.assistant import Reply, Source

    seen = {}

    def fake_transcribe(audio, content_type, language=None):
        seen.update(audio=audio, content_type=content_type, language=language)
        return transcript

    class FakeBot:
        def ask(self, app, session_id, message, spoken=False, save_memory=True):
            seen.update(app=app, session_id=session_id, message=message, spoken=spoken, save_memory=save_memory)
            src = Source(1, "Projects", "AskArchna", "portfolio/projects.md", "built with LangChain")
            return Reply(answer="LangChain and LangGraph [1].", standalone_question=message, sources=[src], cited=[1])

        def save_turn(self, app, session_id, question, answer):
            seen["saved"] = (app, session_id, question, answer)

    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr(stt, "transcribe", fake_transcribe)
    monkeypatch.setattr(server, "_bot", lambda: FakeBot())
    server._hits.clear()
    return TestClient(server.app), seen


def test_voice_answers_the_transcribed_question_in_the_same_session(monkeypatch):
    client, seen = _voice_client(monkeypatch)
    r = client.post("/voice?app=portfolio&session_id=abcd1234&lang=en", content=b"fake-opus",
                    headers={"Content-Type": "audio/webm;codecs=opus"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["transcript"] == "What is AskArchna built with?"
    assert body["answer"].startswith("LangChain") and body["sources"][0]["section"] == "AskArchna"
    assert seen["message"] == body["transcript"] and seen["session_id"] == "abcd1234"
    assert seen["audio"] == b"fake-opus" and seen["language"] == "en"
    assert body["audio_url"] is None  # no Deepgram key: the browser speaks


def test_voice_links_to_deepgram_audio_without_citation_marks(monkeypatch):
    from askarchna import tts
    client, _ = _voice_client(monkeypatch)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    spoken = []
    monkeypatch.setattr(tts, "stream", lambda text, timeout=10.0: spoken.append(text) or iter([b"ID3", b"mp3"]))
    r = client.post("/voice?app=portfolio&session_id=abcd1234", content=b"x", headers={"Content-Type": "audio/mp4"})
    assert r.status_code == 200, r.text
    url = r.json()["audio_url"]
    assert url.startswith("/speak?t=") and r.json()["audio_type"] == "audio/mpeg" and spoken == []
    audio = client.get(url)
    assert audio.status_code == 200 and audio.content == b"ID3mp3" and audio.headers["content-type"] == "audio/mpeg"
    assert spoken == ["LangChain and LangGraph."]


def test_speak_refuses_forged_changed_and_expired_tokens(monkeypatch):
    from askarchna import server, tts
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setattr(tts, "stream", lambda text, timeout=10.0: iter([b"x"]))
    assert tts.verify(tts.sign("Hello")) == "Hello"
    payload, mac = tts.sign("Hello").rsplit(".", 1)
    other, _ = tts.sign("Say anything I like").rsplit(".", 1)
    assert tts.verify(f"{other}.{mac}") is None and tts.verify("junk") is None
    assert tts.verify(tts.sign("Hello", now=0)) is None  # ran out long ago
    from fastapi.testclient import TestClient
    server._hits.clear()
    client = TestClient(server.app)
    assert client.get("/speak", params={"t": f"{other}.{mac}"}).status_code == 403
    assert client.get("/speak", params={"t": tts.sign("Hello")}).status_code == 200


def test_voice_falls_back_to_browser_voice_when_deepgram_fails(monkeypatch):
    from askarchna import tts
    client, _ = _voice_client(monkeypatch)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")

    def broken(text, timeout=10.0):
        raise RuntimeError("HTTP Error 402: Payment Required")

    monkeypatch.setattr(tts, "stream", broken)
    r = client.post("/voice?app=portfolio&session_id=abcd1234", content=b"x", headers={"Content-Type": "audio/webm"})
    assert r.status_code == 200 and r.json()["answer"]
    assert client.get(r.json()["audio_url"]).status_code == 503  # the widget then uses the browser's voice


def test_voice_rejects_non_audio_empty_and_silent_recordings(monkeypatch):
    client, _ = _voice_client(monkeypatch, transcript="")
    q = "/voice?app=portfolio&session_id=abcd1234"
    assert client.post(q, content=b"x", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post(q, content=b"", headers={"Content-Type": "audio/webm"}).status_code == 400
    assert client.post(q, content=b"x", headers={"Content-Type": "audio/webm"}).status_code == 422
    assert client.post("/voice?app=nope&session_id=abcd1234", content=b"x",
                       headers={"Content-Type": "audio/webm"}).status_code == 400


def test_stt_maps_browser_recording_types():
    from askarchna.stt import extension_for
    assert extension_for("audio/webm;codecs=opus") == "webm"
    assert extension_for("audio/mp4") == "mp4"
    assert extension_for("text/plain") is None


def test_tts_strips_citations_and_needs_a_key(monkeypatch):
    from askarchna import tts
    assert tts.speakable("Plus is $26 a year [1]. It renews yearly [2].") == "Plus is $26 a year. It renews yearly."
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    assert not tts.enabled()
    with pytest.raises(RuntimeError):
        tts.synthesize("hello")


def test_health_voice_check_reports_each_stage(monkeypatch):
    from askarchna import tts
    from askarchna.voice_check import SAMPLE, SAMPLE_TYPE
    client, seen = _voice_client(monkeypatch)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    monkeypatch.setattr(tts, "synthesize", lambda text, timeout=10.0: b"ID3mp3")
    body = client.get("/health?voice=1").json()
    assert body["stt_ok"] is True and body["stt_text"] == "What is AskArchna built with?"
    assert seen["audio"] == SAMPLE and SAMPLE[:4] == b"\x1aE\xdf\xa3" and SAMPLE_TYPE == "audio/webm"
    assert body["tts_ok"] is True and body["tts_bytes"] == 6
    assert isinstance(body["stt_ms"], int) and isinstance(body["tts_ms"], int)


def test_chat_speaks_its_own_answer_only_when_asked(monkeypatch):
    """The call-style voicebot sends what the browser heard to /chat and asks for the answer read aloud."""
    from askarchna import tts
    client, seen = _voice_client(monkeypatch)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-key")
    plain = client.post("/chat", json={"app": "portfolio", "session_id": "abcd1234", "message": "Hi"}).json()
    assert plain["audio_url"] is None
    r = client.post("/chat", json={"app": "portfolio", "session_id": "abcd1234", "message": "Hi", "speak": True})
    assert r.status_code == 200, r.text
    assert tts.verify(r.json()["audio_url"].removeprefix("/speak?t=")) == "LangChain and LangGraph."
    assert seen["message"] == "Hi"


def test_groq_gpt_oss_thinks_briefly_unless_told_otherwise(monkeypatch):
    pytest.importorskip("langchain_groq")
    from askarchna.config import Settings
    from askarchna.llm import get_llm
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert get_llm(Settings()).reasoning_effort == "low"
    monkeypatch.setenv("LLM_REASONING_EFFORT", "medium")
    assert get_llm(Settings()).reasoning_effort == "medium"


def test_spoken_questions_ask_for_short_phone_style_answers(monkeypatch):
    client, seen = _voice_client(monkeypatch)
    client.post("/chat", json={"app": "portfolio", "session_id": "abcd1234", "message": "hi"})
    assert seen["spoken"] is False
    client.post("/chat", json={"app": "portfolio", "session_id": "abcd1234", "message": "hi", "speak": True})
    assert seen["spoken"] is True


def test_answers_use_plain_punctuation():
    from askarchna.assistant import plain_punctuation

    assert plain_punctuation("production\u2011ready systems\u2014including RAG") == "production-ready systems, including RAG"
    assert plain_punctuation("Plans cost \u20b999\u2013\u20b9199, 2\u20133 users") == "Plans cost \u20b999 to \u20b9199, 2 to 3 users"


def test_answer_prompt_keeps_claims_as_strong_as_the_sources():
    from askarchna.assistant import ANSWER_SYSTEM, SPOKEN_STYLE, TEXT_STYLE

    assert "never become" in ANSWER_SYSTEM and "{style}" in ANSWER_SYSTEM
    assert "under 40 words" in SPOKEN_STYLE and "60 words" in TEXT_STYLE


def test_hybrid_embeddings_score_words_and_meaning_together():
    import numpy as np
    from askarchna.embeddings import HybridEmbeddings

    emb = HybridEmbeddings(0.7)
    q, near, far = (np.array(v) for v in emb.embed_documents(
        ["How do I book a plumber?", "Book a plumber or electrician", "Export your data to CSV"]))
    assert abs(np.linalg.norm(q) - 1) < 1e-3
    assert q @ near > q @ far


def test_warm_health_check_builds_the_bot_once(monkeypatch):
    client, _ = _voice_client(monkeypatch)
    out = client.get("/health?warm=1").json()
    assert out["ok"] is True and "warm_ms" in out


def test_index_row_ids_are_unique_per_collection(monkeypatch, tmp_path):
    # pgvector keys rows by id across all collections, so two indexes must never share an id.
    import askarchna.ingest as ingest

    seen = {}

    class Store:
        def __init__(self, name):
            self.name = name

        def delete_collection(self):
            pass

        def add_documents(self, docs, ids):
            seen[self.name] = ids

    monkeypatch.setattr(ingest, "get_vector_store", lambda name, s: Store(name))
    for emb in ("hashing", "hybrid"):
        monkeypatch.setenv("EMBEDDINGS", emb)
        build_index(Settings())
    a, b = seen.values()
    assert len(seen) == 2 and not set(a) & set(b)


def test_chat_saves_the_turn_after_replying_not_before(monkeypatch):
    client, seen = _voice_client(monkeypatch)
    r = client.post("/chat", json={"app": "portfolio", "session_id": "abcd1234", "message": "What is AskArchna?"})
    assert r.status_code == 200
    assert seen["save_memory"] is False  # the answer didn't wait for the memory write
    assert seen["saved"] == ("portfolio", "abcd1234", "What is AskArchna?", "LangChain and LangGraph [1].")


def test_a_named_project_is_always_in_the_sources(settings):
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    assert "hireai" in bot.named["portfolio"]
    state = {"standalone": "What technology stack was used to build HireAI in Archna's portfolio?",
             "app": "portfolio", "session_key": "portfolio:x", "messages": []}
    docs = bot.retrieve(state)["docs"]
    assert "HireAI" in docs[0].metadata["section"]
    assert len(docs) <= settings.top_k + 1
    assert "Lovable" in docs[0].page_content
    assert any(d.metadata["section"] == "About Archna Kumari" for d in docs)  # the intro rides along


def test_condense_keeps_the_users_words():
    from askarchna.assistant import CONDENSE_PROMPT
    text = CONDENSE_PROMPT.messages[0].prompt.template
    assert "keep the user's own words" in text


def test_runaway_answer_is_cut_and_not_saved_to_history(settings):
    loop = ("She is open to remote work and to roles in Chennai [1]."
            + "We have completed the conversation." * 60)
    llm = GenericFakeChatModel(messages=iter([AIMessage(content=loop),
                                              AIMessage(content="She knows n8n [1].")]))
    bot = AppAssistant(settings, llm=llm)
    reply = bot.ask("portfolio", "loop1", "Where would she work?")
    assert reply.answer == "She is open to remote work and to roles in Chennai [1]."
    assert "completed the conversation" not in str(bot.history("portfolio", "loop1")[-1].content)


def test_clean_answer_keeps_normal_answers_and_caps_length():
    from askarchna.assistant import clean_answer
    ok = "She built HireAI with Lovable [1]. She uses Node.js, and U.S. hours are fine [2]."
    assert clean_answer(ok) == ok
    assert clean_answer("Yes [1]. Yes [1].") == "Yes [1]."
    long = " ".join(f"Sentence number {i} has five words." for i in range(60))
    assert len(clean_answer(long, 40).split()) <= 40
    assert clean_answer(long, 40).endswith(".")


def test_old_looping_answers_are_cleaned_before_reuse(settings):
    from langchain_core.messages import HumanMessage
    bot = AppAssistant(settings, llm=EchoSourcesLLM())
    msgs = [HumanMessage(content="q"), AIMessage(content="Fine [1]." + "We have completed the conversation." * 9),
            HumanMessage(content="next")]
    assert [m.content for m in bot._recent({"messages": msgs})] == ["q", "Fine [1]."]


def test_groq_replies_have_a_token_cap(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    from askarchna.llm import get_llm
    llm = get_llm(Settings(llm_provider="groq"))
    assert llm.max_tokens and llm.max_tokens <= 2000
