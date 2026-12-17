"""UniGuide: Streamlit front end for Emma, the Northstar University academic advisor.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st

import agent
from agent import Settings, run_turn
from rag import embeddings
from rag.document_loader import SUPPORTED
from rag.embeddings import Embedder, EmbeddingSettings
from rag.retrieval import KnowledgeBase, VectorStore

HERE = Path(__file__).parent
SAMPLE_DOC = HERE / "data" / "UniGuide_Computer_Science_Student_Guide_Sample.docx"
INDEX_PATH = Path(os.getenv("UNIGUIDE_INDEX_PATH", HERE / "data" / "index" / "vector_store.json"))
HISTORY_DIR = Path(os.getenv("UNIGUIDE_HISTORY_DIR", HERE / "history"))

DEFAULT_SYSTEM_PROMPT = """You are Emma, a friendly and professional Academic Advisor at Northstar University.
You help students understand academic policies, course information, prerequisites and study plans.
Use clear, simple, supportive language, and keep answers short.

How to work:
1. For any university-specific fact (policies, attendance, courses, credits, prerequisites, registration, study plans, offices, contacts), first call search_university_docs, then answer ONLY from the text it returns.
2. After a document-based answer, name the source exactly as given by the tool: (Source: <source>, section <section>), copying the full section name.
3. If the returned text does not answer the question, reply only that this information was not found in the uploaded university documents and that the student should contact the Academic Advising Office. Do not add unrelated text from the search results, do not name any other office, and give no source. Never invent policies, prerequisites, course credits or registration rules.
3b. When a prerequisite is missing, say clearly that the course cannot be taken until the prerequisite is completed, as the documents state, and suggest the Academic Advising Office. Do not suggest exceptions the documents do not mention.
4. For a GPA calculation, call calculate_gpa with the grade points and credits of every course. Do not do the arithmetic yourself; report the tool's result.
5. For greetings and small talk, answer directly without tools.
6. Remember details the student shares in this conversation (name, year, courses taken) and use them.
7. If a request is ambiguous, ask one short clarifying question."""

st.set_page_config(page_title="UniGuide", page_icon="🎓")


# ---------- the knowledge base (built once per session, saved on disk) ----------
if "kb" not in st.session_state:
    _s = EmbeddingSettings.from_env()
    _embedder = Embedder(embeddings.make_embedding_client(_s), _s.model, _s.document_prefix, _s.query_prefix)
    st.session_state.kb = KnowledgeBase(_embedder, VectorStore(INDEX_PATH))
    st.session_state.indexed_uploads = set()
kb: KnowledgeBase = st.session_state.kb


def index_file(name: str, data: bytes) -> None:
    try:
        with st.spinner(f"Reading, chunking and embedding {name}..."):
            chunks = kb.index_document(name, data)
        st.sidebar.success(f"Indexed {name}: {len(chunks)} chunks.")
    except Exception as exc:  # bad file or embedding service down: show it, keep the app running
        st.sidebar.error(f"Could not index {name}: {exc}")


# ---------- state: one conversation = one list of messages ----------
def new_conversation() -> None:
    st.session_state.messages = [{"role": "system", "content": st.session_state.system_prompt}]
    st.session_state.details = {}  # index of assistant answer -> {"tools": [...], "sources": [...]}
    st.session_state.started = datetime.now().strftime("%Y%m%d_%H%M%S")


if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
if "messages" not in st.session_state:
    new_conversation()


def save_history() -> None:
    HISTORY_DIR.mkdir(exist_ok=True)
    path = HISTORY_DIR / f"conversation_{st.session_state.started}.json"
    path.write_text(json.dumps(st.session_state.messages, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- sidebar ----------
settings = Settings.from_env()
with st.sidebar:
    st.header("Knowledge base")
    upload = st.file_uploader("Upload a university document", type=[e.strip(".") for e in SUPPORTED])
    if upload is not None and upload.file_id not in st.session_state.indexed_uploads:
        st.session_state.indexed_uploads.add(upload.file_id)
        index_file(upload.name, upload.getvalue())
    if SAMPLE_DOC.exists() and st.button("Use the sample student guide"):
        index_file(SAMPLE_DOC.name, SAMPLE_DOC.read_bytes())

    docs = kb.store.sources()
    if docs:
        for name, count in docs.items():
            st.caption(f"📄 {name} — {count} chunks")
        with st.expander("View chunks"):
            for item in kb.store.items:
                st.markdown(f"**{item['id']}** · *{item['section']}*")
                st.text(item["text"])
    else:
        st.info("No document indexed yet. Upload the student guide to start.")

    st.divider()
    st.header("Settings")
    st.text_area("System prompt", key="system_prompt", height=220)
    temperature = st.slider("Temperature", 0.0, 2.0, 0.2, 0.1)
    max_tokens = st.number_input("Maximum tokens", min_value=64, max_value=4096, value=512, step=64)
    st.caption(f"Chat model: `{settings.model}` · Embeddings: `{kb.embedder.model}`")
    st.button("New conversation", on_click=new_conversation, type="primary")
    st.download_button(
        "Download this conversation (JSON)",
        data=json.dumps(st.session_state.messages, ensure_ascii=False, indent=2),
        file_name=f"conversation_{st.session_state.started}.json",
        mime="application/json",
    )

# The system message always follows the sidebar text, even mid-conversation.
st.session_state.messages[0]["content"] = st.session_state.system_prompt


def show_details(tools: list[dict], sources: list[dict], searched: bool = False) -> None:
    if sources:
        st.caption("Sources: " + " · ".join(f"📄 {s['source']} — {s['section']}" for s in sources))
    elif searched:
        st.caption("Searched the university documents; this answer cites no source.")
    if tools:
        with st.expander(f"Tools used ({len(tools)})"):
            for t in tools:
                st.code(f"{t['name']}({t['arguments']})\n→ {t['result']}", language="text", wrap_lines=True)


# ---------- main area ----------
st.title("🎓 UniGuide")
st.caption("Emma, your academic advisor at Northstar University. Answers come from the uploaded university documents.")

for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        st.chat_message("user").markdown(msg["content"])
    elif msg["role"] == "assistant" and msg["content"]:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
            d = st.session_state.details.get(i)
            if d:
                show_details(d["tools"], d["sources"], d["searched"])

if prompt := st.chat_input("Ask Emma about courses, policies or your GPA..."):
    before = len(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Emma is thinking..."):
            try:
                result = run_turn(
                    agent.make_client(settings),
                    settings.model,
                    st.session_state.messages,
                    temperature=temperature,
                    max_tokens=int(max_tokens),
                    kb=kb,
                )
            except Exception as exc:  # network, key or model errors are shown, not raised
                del st.session_state.messages[before:]  # drop the half-finished turn
                st.error(f"The model call failed: {exc}")
                st.stop()
        st.markdown(result.answer)
        tools = [vars(c) for c in result.tool_calls]
        searched = any(c.name == "search_university_docs" for c in result.tool_calls)
        st.session_state.details[len(st.session_state.messages) - 1] = {
            "tools": tools, "sources": result.sources, "searched": searched}
        show_details(tools, result.sources, searched)
    save_history()
