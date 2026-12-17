"""Tests for the two tools and the dispatcher."""

import json
from pathlib import Path

from fakes import FakeEmbeddings
from rag.embeddings import Embedder
from rag.retrieval import KnowledgeBase, VectorStore
from tools import TOOL_NAMES, TOOL_SCHEMAS, calculate_gpa, run_tool, search_university_docs

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "UniGuide_Computer_Science_Student_Guide_Sample.docx"


def _kb():
    kb = KnowledgeBase(Embedder(FakeEmbeddings(), "fake"), VectorStore())
    kb.index_document(SAMPLE.name, SAMPLE.read_bytes())
    return kb


# ---- calculate_gpa ----
def test_gpa_example_from_the_guide():
    res = calculate_gpa([{"grade_points": 3.7, "credits": 3}, {"grade_points": 3.0, "credits": 3}])
    assert res["gpa"] == 3.35 and res["total_credits"] == 6 and res["total_grade_points"] == 20.1
    assert res["working"] == "((3.7 × 3) + (3.0 × 3)) ÷ 6 = 3.35"


def test_gpa_weights_by_credits():
    assert calculate_gpa([{"grade_points": 4, "credits": 4}, {"grade_points": 2, "credits": 1}])["gpa"] == 3.6


def test_gpa_refuses_bad_input():
    bad = [
        [],
        [{"grade_points": 4.5, "credits": 3}],
        [{"grade_points": 3, "credits": 0}],
        [{"grade_points": True, "credits": 3}],
        [{"grade_points": "A", "credits": 3}],
        [{"credits": 3}],
        ["3.7"],
        "3.7, 3",
    ]
    for courses in bad:
        assert "error" in calculate_gpa(courses), courses


# ---- search_university_docs ----
def test_search_returns_chunks_with_source_and_section():
    res = search_university_docs(_kb(), "minimum attendance requirement")
    assert res["found"] is True
    top = res["results"][0]
    assert top["source"] == SAMPLE.name and top["section"] and "score" in top
    assert any("75%" in r["text"] for r in res["results"])


def test_search_without_a_document_or_query():
    assert search_university_docs(None, "attendance")["found"] is False
    assert search_university_docs(KnowledgeBase(Embedder(FakeEmbeddings(), "f"), VectorStore()), "x")["found"] is False
    assert "error" in search_university_docs(_kb(), "  ")


# ---- schemas and dispatcher ----
def test_schemas_name_description_and_parameters():
    assert TOOL_NAMES == ["search_university_docs", "calculate_gpa"]
    for s in TOOL_SCHEMAS:
        f = s["function"]
        assert f["description"] and f["parameters"]["type"] == "object" and f["parameters"]["required"]


def test_run_tool_handles_bad_calls():
    for name, args in [("calculate_gpa", "not json"), ("calculate_gpa", "[1]"),
                       ("calculate_gpa", '{"wrong": 1}'), ("delete_files", "{}")]:
        assert "error" in json.loads(run_tool(name, args)), (name, args)


def test_run_tool_passes_the_knowledge_base_to_search():
    res = json.loads(run_tool("search_university_docs", '{"query": "Database Systems credits"}', _kb()))
    assert res["found"] and any("Database Systems" in r["text"] for r in res["results"])
