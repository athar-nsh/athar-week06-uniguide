"""Tests for the tool loop with fake clients, so no API key or network is needed."""

import json
from pathlib import Path

import pytest

from agent import cited_sources, run_turn
from fakes import FailingClient, FakeClient, FakeEmbeddings, response, tool_call
from rag.embeddings import Embedder
from rag.retrieval import KnowledgeBase, VectorStore

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "UniGuide_Computer_Science_Student_Guide_Sample.docx"


@pytest.fixture
def kb():
    base = KnowledgeBase(Embedder(FakeEmbeddings(), "fake"), VectorStore())
    base.index_document(SAMPLE.name, SAMPLE.read_bytes())
    return base


def _start(question):
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": question}]


def test_greeting_needs_no_tool(kb):
    client = FakeClient([response("Hi Sara! Nice to meet you.")])
    messages = _start("Hello, my name is Sara.")
    result = run_turn(client, "m", messages, temperature=0.2, max_tokens=100, kb=kb)
    assert result.answer.startswith("Hi Sara") and not result.tool_calls and not result.sources
    sent = client.sent[0]
    assert sent["temperature"] == 0.2 and sent["max_tokens"] == 100 and len(sent["tools"]) == 2


def test_search_results_go_back_to_the_model_and_sources_are_kept(kb):
    client = FakeClient([
        response(tool_calls=[tool_call("s1", "search_university_docs", '{"query": "minimum attendance requirement"}')]),
        response("At least 75%. (Source: guide, section 2. Attendance Policy)"),
    ])
    messages = _start("What is the minimum attendance requirement?")
    result = run_turn(client, "m", messages, temperature=0, max_tokens=200, kb=kb)

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
    tool_msg = messages[3]
    assert tool_msg["tool_call_id"] == "s1" and "75%" in tool_msg["content"]
    assert client.sent[1]["messages"][-1] == tool_msg  # the model saw the retrieved chunks
    assert {"source": SAMPLE.name, "section": "2. Attendance Policy"} in result.sources


def test_gpa_tool_through_the_loop(kb):
    args = '{"courses": [{"grade_points": 3.7, "credits": 3}, {"grade_points": 3.0, "credits": 3}]}'
    client = FakeClient([response(tool_calls=[tool_call("g1", "calculate_gpa", args)]), response("Your GPA is 3.35.")])
    result = run_turn(client, "m", _start("Calculate my GPA"), temperature=0, max_tokens=100, kb=kb)
    assert json.loads(result.tool_calls[0].result)["gpa"] == 3.35 and not result.sources


def test_both_tools_in_one_turn_and_no_duplicate_sources(kb):
    client = FakeClient([
        response(tool_calls=[
            tool_call("a", "search_university_docs", '{"query": "Machine Learning prerequisites"}'),
            tool_call("b", "search_university_docs", '{"query": "Machine Learning prerequisites"}'),
            tool_call("c", "calculate_gpa", '{"courses": [{"grade_points": 4, "credits": 3}]}'),
        ]),
        response("Done."),
    ])
    result = run_turn(client, "m", _start("q"), temperature=0, max_tokens=100, kb=kb)
    assert [r.name for r in result.tool_calls] == ["search_university_docs", "search_university_docs", "calculate_gpa"]
    assert result.retrieved and len(result.retrieved) == len({(s["source"], s["section"]) for s in result.retrieved})
    assert result.sources == []  # "Done." cites no section


def test_sources_are_only_the_sections_the_answer_cites():
    retrieved = [{"source": "g", "section": "2. Attendance Policy"},
                 {"source": "g", "section": "7. Frequently Asked Questions"},
                 {"source": "g", "section": "5. Sample Semester Plan > Semester 2"}]
    assert cited_sources("75%. (Source: g, section 2. Attendance Policy)", retrieved) == retrieved[:1]
    assert cited_sources("See the semester 2 plan and the FAQ.", retrieved) == retrieved[2:]
    assert cited_sources("This was not found in the uploaded documents.", retrieved) == []


def test_invalid_tool_input_goes_back_to_the_model(kb):
    client = FakeClient([
        response(tool_calls=[tool_call("x", "calculate_gpa", '{"courses": [{"grade_points": 9, "credits": 3}]}')]),
        response("A grade point must be between 0 and 4."),
    ])
    result = run_turn(client, "m", _start("GPA with 9?"), temperature=0, max_tokens=100, kb=kb)
    assert '"error"' in client.sent[1]["messages"][-1]["content"]
    assert result.answer.startswith("A grade point")


def test_loop_stops_after_max_steps(kb):
    looping = [response(tool_calls=[tool_call(f"c{i}", "search_university_docs", '{"query": "x"}')]) for i in range(3)]
    messages = _start("q")
    result = run_turn(FakeClient(looping), "m", messages, temperature=0, max_tokens=50, kb=kb, max_steps=3)
    assert result.steps == 3 and "stopped" in result.answer and messages[-1]["role"] == "assistant"


def test_model_failure_is_raised_to_the_caller(kb):
    with pytest.raises(ConnectionError):
        run_turn(FailingClient(), "m", _start("q"), temperature=0, max_tokens=10, kb=kb)
