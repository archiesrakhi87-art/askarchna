# AskArchna: a RAG assistant for SpendZen, UrbanrisePro and my portfolio

Built by **Archna Kumari** (Chennai, India), AI automation and GenAI developer.

A help assistant for two apps I built, and for my portfolio site:

* **[SpendZen](https://spend-zen.live)**: subscription spend management for households and small businesses, without bank linking.
* **[UrbanrisePro](https://urbanrisepro.vercel.app)**: a hyperlocal services marketplace for Tier 2 and Tier 3 towns in Tamil Nadu.
* **[Portfolio](https://archna-kumari-portfolio.vercel.app)**: visitors and recruiters ask about my projects, skills and experience through a chat widget.

Ask "How much is the Plus plan?", "How do I book a plumber?" or "Who is a well rated electrician in Kalpakkam?" and it answers from each app's own help content, cites the passages it used, says so when it doesn't know, and remembers the conversation.

```
knowledge/<app>/*.md ─► heading-aware chunks ─► embeddings ─► vector store (Chroma or pgvector)
                                                                    │  filtered to one app
question ─► LangGraph:  condense follow-up ─► retrieve ─► generate (cited [n]) ─► reply, then remember
               ▲              │                  ▲                                │
               │   short-term memory:            │  long-term memory: past        │
               └── checkpointed chat (SQLite) ───┴─ exchanges in a vector store ◄─┘
```

The long-term memory write runs as a background task after the reply is sent, so the visitor never waits for it;
a follow-up still sees the turn at once through the checkpointed chat history.

## What it demonstrates

| Piece | Where | Notes |
|---|---|---|
| Knowledge base | `knowledge/` | Written from each app's source code: features, plans and prices, privacy, roles, booking and KYC flows, and UrbanrisePro's demo providers (fictional seed data) |
| Ingestion | `src/askarchna/ingest.py` | LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter`; each chunk keeps its app, file and heading trail; stable ids; full rebuild so edits never leave stale chunks |
| Embeddings | `src/askarchna/embeddings.py` | Hybrid by default (word matching plus WordLlama's small meaning model, bundled in the pip package, so no key or download), or Gemini (free tier), any Hugging Face model, or the word-matching baseline |
| Vector store | `src/askarchna/vectorstore.py` | Chroma on disk, or Postgres + pgvector (e.g. a free Supabase project) for hosting |
| RAG graph | `src/askarchna/assistant.py` | LangGraph `StateGraph`: condense the follow-up with chat history, retrieve with a metadata filter per app, answer only from numbered sources, validate every citation, abstain with a fixed sentence when the answer isn't there |
| Memory | `src/askarchna/assistant.py` | Short-term: messages per session, persisted by a LangGraph SQLite checkpointer. Long-term: each finished exchange is embedded into a separate vector-store collection, scoped to the session, and recalled by similarity once it has left the recent window |
| LLM | `src/askarchna/llm.py` | Gemini, Groq, OpenAI, Anthropic or a local Ollama model, switched by one environment variable |
| Chat UI | `streamlit_app.py` | App switcher, example questions, sources and recalled memories under each answer |
| HTTP API | `src/askarchna/server.py` | FastAPI `POST /chat`, so the bot can sit inside both apps, and `POST /voice` for spoken questions |
| Voicebot | `src/askarchna/stt.py`, `widget/` | Speech-to-text with Whisper on Groq, the same RAG graph and memory, and the answer read aloud by the browser's own voice |
| Evaluation | `eval/` | 24 labelled questions; hit@1, hit@k and MRR for retrieval |
| Tests | `tests/` | 8 offline tests with fake chat models: app filtering, citations, follow-up rewriting, long-term recall, memory kept private per session, reset |

Prompt-injection hygiene: retrieved text and recalled memories are passed as data, and the prompt tells the model to ignore instructions inside them.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[local,ui,api,dev]"
cp .env.example .env          # add a free GOOGLE_API_KEY from Google AI Studio
askarchna ingest                 # build the vector index
askarchna chat spendzen          # chat in the terminal
streamlit run streamlit_app.py
uvicorn askarchna.server:app     # HTTP API
pytest                        # offline, no key needed
```

No key yet? `LLM_PROVIDER=fake EMBEDDINGS=hashing` runs the whole pipeline offline: retrieval, memory and the UI work, and the "answer" is the top source quoted back.

## Results

Retrieval on the 32 labelled questions, `python eval/run_retrieval_eval.py` (CI runs both offline rows on every push):

| Embeddings | hit@1 | hit@4 | MRR |
|---|---|---|---|
| hashing (word matching only, the old default) | 0.69 | 0.94 | 0.78 |
| hybrid: word matching plus WordLlama meaning, 0.7 weight on meaning (the default now) | 0.75 | 0.97 | 0.84 |
| gemini-embedding-001 | not measured yet | | |

## Deploy the API for free (Vercel + Supabase)

The API runs as one Python function on Vercel's free Hobby plan (`main.py` exposes the FastAPI app), so it answers in seconds instead of waking a sleeping server. Knowledge chunks, long-term memories (pgvector) and LangGraph chat checkpoints live in a free Supabase Postgres database, so nothing depends on local disk.

1. Create a free Supabase project. In Connect, copy the **Session pooler** connection string.
2. Import this repo in Vercel (framework preset: Other).
3. Add environment variables in Vercel: optionally `DEEPGRAM_API_KEY` for the voicebot's voice, then `GROQ_API_KEY` (free at console.groq.com) or `GOOGLE_API_KEY` (Google AI Studio), `DATABASE_URL` (the Supabase string) and `ALLOWED_ORIGINS` (the sites that embed the widget). `vercel.json` runs the function in Tokyo (`hnd1`), next to the database; change `regions` if your database lives elsewhere. To share an existing app's database, also set `DATABASE_SCHEMA=askarchna` so every AskArchna table lives in its own schema. With only a Groq key, the bot answers with Groq and searches with the hybrid embeddings (no key needed); with a Gemini key it uses Gemini for both. Neon from the Vercel Marketplace works too: its `DATABASE_URL_UNPOOLED` is used when present.
4. Deploy. The first request builds the index into Postgres once (an advisory lock stops parallel builds); later requests reuse it until the knowledge files change.

`vercel.json` runs a daily cron on `/health?db=1`, which touches the database so a quiet Supabase project isn't paused. Each visitor gets 20 questions per 10 minutes (`RATE_LIMIT_PER_10_MIN`). Hosted dependencies install to about 260 MB, under Vercel's 500 MB Python limit; Chroma, SQLite history and the offline embeddings are in the `local` extra.

## Chat widget for a website

`widget/askarchna-widget.js` adds an "AskArchna" chat button to any static page. It calls `POST /chat` and renders answers as plain text with their sources:

```html
<script src="askarchna-widget.js" data-api="https://YOUR-API-HOST" data-app="portfolio" defer></script>
```

Set `ALLOWED_ORIGINS` on the API to the site's address so the browser allows the call.

## Voicebot

Voice is a thin layer around the same RAG, not a second bot:

```
tap Speak ─► MediaRecorder (≤ 30 s) ─► POST /voice ─► Whisper on Groq (speech-to-text)
                                                      │
                     spoken by the browser ◄─ answer + sources ◄─ the same LangGraph RAG, same session memory
```

* **Speech-to-text:** `whisper-large-v3-turbo` on Groq (`STT_MODEL` to change it), using the same `GROQ_API_KEY` as the chat. A short vocabulary hint helps it spell names like SpendZen and UrbanrisePro.
* **Text-to-speech:** Deepgram's Aura-2 voice (`DEEPGRAM_API_KEY`, voice set by `TTS_VOICE`, default `aura-2-thalia-en`). Only the bot's own answers are spoken, inside `/voice`, so there is no open text-to-speech endpoint for anyone to spend the credit on. Without the key, or if Deepgram fails, the browser's own `speechSynthesis` reads the answer instead, sentence by sentence. Citation marks are stripped before speaking either way.
* **Why Whisper rather than the browser's own speech recognition:** browser recognition is missing in Firefox and Edge, while a recording works everywhere.
* Voice and typed questions share one session, so "and how much is the yearly plan?" works after a spoken question. Both count toward the same per-visitor limit.
* `POST /voice?app=portfolio&session_id=...&lang=en` takes the raw recording as the body (`Content-Type: audio/webm` or `audio/mp4`) and returns `{transcript, answer, sources, abstained, audio, audio_type}` (`audio` is base64 MP3, or null for the browser voice). `/health` shows `"voice": "deepgram"` or `"browser"`.

## Roadmap

* Measure Gemini embeddings against the baseline, and add answer-quality checks with an LLM judge
* Embed the chat widget in SpendZen and UrbanrisePro too
* Streaming the spoken answer sentence by sentence, so long answers start talking sooner
* Tamil answers for UrbanrisePro, which already has a Tamil interface

## Notes on the content

SpendZen prices come from the plan catalog in the app's latest database migration. The landing page in the same code still shows older prices, so the live site may differ; editing `knowledge/spendzen/pricing.md` and re-running `askarchna ingest` updates the bot.
