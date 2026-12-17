"""Tests for the Streamlit app, driven by Streamlit's AppTest with fake clients."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import agent
from fakes import FailingClient, FakeClient, FakeEmbeddings, response, tool_call
from rag import embeddings

APP = str(Path(__file__).resolve().parent.parent / "app.py")
SAMPLE_NAME = "UniGuide_Computer_Science_Student_Guide_Sample.docx"


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    def _run(client, embed_client=None):
        monkeypatch.setattr(agent, "make_client", lambda settings: client)
        monkeypatch.setattr(embeddings, "make_embedding_client", lambda settings: embed_client or FakeEmbeddings())
        monkeypatch.setenv("UNIGUIDE_INDEX_PATH", str(tmp_path / "index" / "store.json"))
        monkeypatch.setenv("UNIGUIDE_HISTORY_DIR", str(tmp_path / "history"))
        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        assert not at.exception
        return at

    return _run


def _load_sample(at):
    next(b for b in at.sidebar.button if b.label == "Use the sample student guide").click().run()
    assert not at.exception


def test_sidebar_has_the_required_controls(run_app):
    at = run_app(FakeClient([]))
    assert [w.label for w in at.sidebar.text_area] == ["System prompt"]
    assert [w.label for w in at.sidebar.slider] == ["Temperature"]
    assert [w.label for w in at.sidebar.number_input] == ["Maximum tokens"]
    assert "New conversation" in [b.label for b in at.sidebar.button]
    assert at.sidebar.text_area[0].value.startswith("You are Emma")


def test_indexing_the_sample_document(run_app):
    at = run_app(FakeClient([]))
    _load_sample(at)
    assert any("Indexed" in s.value and SAMPLE_NAME in s.value for s in at.sidebar.success)
    assert any(f"{SAMPLE_NAME} — 17 chunks" in c.value for c in at.sidebar.caption)


def test_embedding_service_down_shows_an_error(run_app):
    at = run_app(FakeClient([]), embed_client=FailingClient("embedding server offline"))
    _load_sample(at)
    assert at.sidebar.error and "embedding server offline" in at.sidebar.error[0].value


def test_rag_answer_shows_its_sources(run_app):
    client = FakeClient([
        response(tool_calls=[tool_call("s1", "search_university_docs", '{"query": "attendance requirement"}')]),
        response("At least 75% of lectures and practical sessions. (Source: guide, section 2. Attendance Policy)"),
    ])
    at = run_app(client)
    _load_sample(at)
    at.chat_input[0].set_value("What is the minimum attendance requirement?").run()
    assert not at.exception
    assert any(m.value.startswith("At least 75% of lectures") for m in at.markdown)
    assert any(c.value.startswith("Sources:") and "2. Attendance Policy" in c.value for c in at.caption)
    assert at.expander and any("Tools used (1)" in e.label for e in at.expander)


def test_not_found_answer_shows_no_source(run_app):
    client = FakeClient([
        response(tool_calls=[tool_call("s1", "search_university_docs", '{"query": "scholarship policy"}')]),
        response("I could not find this in the uploaded university documents. Please contact the Academic Advising Office."),
    ])
    at = run_app(client)
    _load_sample(at)
    at.chat_input[0].set_value("What is the university's scholarship policy?").run()
    captions = [c.value for c in at.caption]
    assert not any(c.startswith("Sources:") for c in captions)
    assert "Searched the university documents; this answer cites no source." in captions


def test_sidebar_settings_and_whole_history_reach_the_model(run_app):
    client = FakeClient([response("Hi Sara!"), response("You are Sara, a second-year student.")])
    at = run_app(client)
    at.sidebar.slider[0].set_value(0.7)
    at.sidebar.number_input[0].set_value(256)
    at.chat_input[0].set_value("Hello, my name is Sara. I am a second-year student.").run()
    at.chat_input[0].set_value("What do you know about me?").run()
    second = client.sent[1]
    assert second["temperature"] == 0.7 and second["max_tokens"] == 256
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "user"]
    assert "Sara" in second["messages"][1]["content"] and second["messages"][0]["content"].startswith("You are Emma")


def test_history_saved_and_new_conversation_clears_it(run_app, tmp_path):
    at = run_app(FakeClient([response("Hello!")]))
    at.chat_input[0].set_value("Hi").run()
    saved = json.loads(next((tmp_path / "history").glob("conversation_*.json")).read_text(encoding="utf-8"))
    assert [m["role"] for m in saved] == ["system", "user", "assistant"]
    next(b for b in at.sidebar.button if b.label == "New conversation").click().run()
    assert [m["role"] for m in at.session_state.messages] == ["system"]


def test_model_failure_shows_an_error_and_keeps_history_clean(run_app):
    at = run_app(FailingClient("connection refused"))
    at.chat_input[0].set_value("Hi").run()
    assert not at.exception and "connection refused" in at.error[0].value
    assert [m["role"] for m in at.session_state.messages] == ["system"]
