# Archna Kumari's projects

## SpendZen: AI-powered subscription spend manager (live)

A web app that lets businesses and households track recurring spend without linking a bank account.

- AI receipt import: Gemini pulls vendor, cost, billing cycle and renewal date out of emails, using structured function-calling output with a confidence score.
- Eight user roles enforced with Postgres row-level security, plus an approval workflow, audit log and plan-based billing with Paddle webhook sync.
- Renewal reminders and price-increase alerts from a secured daily cron job.
- A two-workflow n8n marketing pipeline: GPT writes ad concepts and a 5-scene script, JSON2Video renders the video, and a Google Sheets approval step posts it to LinkedIn through the REST API.
- Tech: React, TypeScript, Tailwind, Supabase, Postgres row-level security, Gemini API, n8n, Vercel.

## DocQA: citation-grounded RAG with an evaluation harness

Ask questions about the FastAPI documentation and get answers that cite the exact passages they came from. The point is the measurement, not the chat box.

- Heading-aware chunking of 61 FastAPI doc pages into 735 chunks; BM25 and dense retrieval fused with Reciprocal Rank Fusion, and an optional cross-encoder or Claude reranker.
- Code checks every citation, flags invented sources and declines questions the docs can't answer.
- Scores each stage with recall@k, MRR and nDCG on 36 labelled questions, and grades answers for correctness and faithfulness with an LLM judge. BM25 reached 0.75 recall@10. Hybrid search did not beat BM25 with the offline embedder, and the README reports that honestly.
- 18 offline tests. Tech: Python, Claude API, BM25, embeddings, RRF, LLM-as-judge, pytest.

## HireAI: AI hiring and candidate screening (live)

Turns job applications into structured hiring decisions, so recruiters can screen candidates faster and more consistently.

- Resume summary: AI pulls out each candidate's experience, skills and fit in seconds.
- AI match score: a 0 to 100 score with strengths, gaps and risk flags for every applicant.
- Interview questions generated for each candidate.
- A public jobs board where candidates browse roles and apply, with automatic emails to applicants.
- Tech: LLM screening, structured scoring, email automation, built with Lovable.

## UrbanrisePro: hyperlocal services marketplace for Tamil Nadu (in progress)

A mobile-first board that connects residents of Tier 2 and 3 towns with verified local electricians, plumbers and cleaners, in English and Tamil.

- Resident, provider and admin roles: booking workflow, reviews, disputes, a KYC verification queue and a metrics dashboard.
- OpenAPI-first REST API (Express, PostgreSQL, Drizzle ORM, Zod) with generated React Query hooks.
- OTP phone login, and KYC documents stored privately behind short-lived signed URLs.
- Tech: React 19, TypeScript, Express, PostgreSQL, Drizzle, Zod, i18next.

## Sampurna Ramcharitmanas: AI reels pipeline (in progress)

An AI content pipeline for a devotional Instagram and Facebook page that retells the Ramcharitmanas verse by verse.

- Turns each verse into a 45-second Hindi reel or carousel with the exact verse on screen (Gita Press text), images matched to its meaning and an ElevenLabs voiceover, with English subtitles.
- A Google Sheets control panel tracks every verse, script, caption, hashtag, video link and status.
- A person checks every verse, and nothing posts until it is approved from Telegram or the sheet.
- Tech: n8n, Claude, ElevenLabs, OpenRouter, Google Sheets, Telegram, Meta Business Suite.

## n8n AI and integration workflows

Smaller automations that each solve one job end to end:

- AI video pipeline: a new sheet row has GPT-4o-mini write a video prompt, calls the Replicate (Kling) API, waits for the render and writes the link back.
- Embeddings pipeline: turns a PDF FAQ from Google Drive into OpenAI embeddings stored in a Supabase vector store.
- YouTube chapter generator: a Claude agent with a structured JSON output parser builds chapter timestamps from captions and updates the video through the YouTube API.
- Daily job-search workflow: self-hosted, scores new job posts against her resume, logs matches to a Google Sheet and emails a daily report, within free-tier limits.
- Form-to-Slack alerts with conditional routing.
- Workflow exports are available on request.

## AskArchna: RAG assistant for SpendZen, UrbanrisePro and this portfolio (live)

The assistant you are talking to, live since December 2026 as the chat button on this portfolio. A retrieval-augmented chatbot that answers from each app's own help content, cites its sources and remembers the conversation.

- Built with LangChain and LangGraph: the graph rewrites follow-up questions using chat history, retrieves from a vector store filtered to one app, answers only from numbered sources and validates every citation.
- Vector store: PostgreSQL with pgvector on Supabase, rebuilt automatically when the content changes. The LLM provider switches with one setting and runs on Groq today.
- Memory: recent turns are checkpointed per session in Postgres; older exchanges are stored in a vector-store collection and recalled when relevant.
- Deployed as a FastAPI service on Vercel (serverless Python), with health checks, a CORS allow-list and a per-visitor rate limit. GitHub Actions runs the tests and a retrieval evaluation on 32 labelled questions on every push (hit@4 0.94 with the offline baseline embeddings).
- Next: a voicebot on the same endpoint, and the chat button inside SpendZen and UrbanrisePro.
