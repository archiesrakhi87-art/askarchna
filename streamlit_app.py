"""Streamlit chat UI: pick an app, chat with memory, see the sources behind every answer."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from askarchna.config import APPS, Settings  # noqa: E402

st.set_page_config(page_title="AskArchna: ask about SpendZen, UrbanrisePro and my work", page_icon="💬")

# Streamlit Community Cloud keeps keys in st.secrets; copy them into the environment for LangChain.
try:
    import os

    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

EXAMPLES = {
    "spendzen": ["Do I need to link my bank?", "How much is the Plus plan?", "What happens if I hit the free limit?"],
    "urbanrisepro": ["How do I book a plumber?", "Who is a well rated electrician in Kalpakkam?",
                     "What can I do if the provider didn't show up?"],
    "portfolio": ["What has Archna built with GenAI?", "Which certifications does she have?",
                  "Is she open to remote roles?"],
}


@st.cache_resource(show_spinner="Loading the knowledge base…")
def load_bot():
    from askarchna.assistant import AppAssistant
    from askarchna.ingest import build_index
    from askarchna.vectorstore import get_vector_store

    settings = Settings()
    # First run on a fresh host: build the index before the assistant opens the collection.
    if settings.vector_store == "chroma" and not get_vector_store(settings.collection, settings).get(limit=1)["ids"]:
        build_index(settings)
    return AppAssistant(settings)


with st.sidebar:
    st.header("AskArchna")
    app_key = st.radio("Ask about", list(APPS), format_func=lambda k: APPS[k]["name"])
    st.caption(f"{APPS[app_key]['name']}: {APPS[app_key]['blurb']}.")
    if st.button("New conversation"):
        st.session_state.session_id = uuid.uuid4().hex[:12]
    st.divider()
    st.caption("RAG with LangChain: answers come only from each app's help content, with numbered sources. "
               "It remembers this conversation (recent turns plus a vector-store memory of older ones).")

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]

bot = load_bot()
st.title(f"{APPS[app_key]['name']} assistant")

for msg in bot.history(app_key, st.session_state.session_id):
    with st.chat_message("user" if msg.type == "human" else "assistant"):
        st.markdown(msg.content)

if not bot.history(app_key, st.session_state.session_id):
    st.write("Try one of these:")
    cols = st.columns(len(EXAMPLES[app_key]))
    for col, example in zip(cols, EXAMPLES[app_key]):
        if col.button(example, use_container_width=True):
            st.session_state.pending = example

question = st.chat_input(f"Ask about {APPS[app_key]['name']}") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Thinking…"):
        reply = bot.ask(app_key, st.session_state.session_id, question)
        st.markdown(reply.answer)
        if reply.cited_sources:
            with st.expander("Sources"):
                for s in reply.cited_sources:
                    st.markdown(f"**[{s.number}] {s.section}**  \n`{s.file}`")
                    st.caption(s.text[:600])
        if reply.memories:
            with st.expander("Recalled from earlier in the conversation"):
                for m in reply.memories:
                    st.caption(m)
