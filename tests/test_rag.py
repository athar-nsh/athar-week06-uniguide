"""Tests for the RAG pipeline: loading, chunking, embeddings, storage and retrieval."""

import io
import zipfile
from pathlib import Path

import pytest

from fakes import FakeEmbeddings
from rag.chunking import chunk_blocks, split_text
from rag.document_loader import load_document
from rag.embeddings import Embedder
from rag.retrieval import KnowledgeBase, VectorStore

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "UniGuide_Computer_Science_Student_Guide_Sample.docx"
NAME = SAMPLE.name


@pytest.fixture
def blocks():
    return load_document(NAME, SAMPLE.read_bytes())


@pytest.fixture
def kb(tmp_path):
    base = KnowledgeBase(Embedder(FakeEmbeddings(), "fake"), VectorStore(tmp_path / "store.json"))
    base.index_document(NAME, SAMPLE.read_bytes())
    return base


# ---- step 1: extraction ----
def test_docx_headings_paragraphs_and_line_breaks(blocks):
    headings = [b["text"] for b in blocks if b["type"] == "heading"]
    assert headings[:3] == ["1. Program Overview", "2. Attendance Policy", "3. Course Registration Rules"]
    overview = next(b for b in blocks if b["type"] == "paragraph" and b["text"].startswith("Program:"))
    assert "Total credits required for graduation: 120 credits" in overview["text"].split("\n")


def test_docx_table_rows_keep_their_column_names(blocks):
    rows = [b["text"] for b in blocks if b["type"] == "table_row"]
    assert len(rows) == 7
    ml = next(r for r in rows if "Machine Learning" in r)
    assert "Code: CS301" in ml and "Credits: 3" in ml and "Prerequisites: CS102 and STAT201" in ml


def test_text_and_markdown_files():
    blocks = load_document("notes.md", b"# Fees\nTuition is due in September.\n\nLate fees apply.")
    assert blocks == [
        {"type": "heading", "level": 1, "text": "Fees"},
        {"type": "paragraph", "text": "Tuition is due in September."},
        {"type": "paragraph", "text": "Late fees apply."},
    ]


def test_unsupported_and_broken_files():
    with pytest.raises(ValueError, match="unsupported"):
        load_document("guide.pdf", b"%PDF")
    with pytest.raises(zipfile.BadZipFile):
        load_document("guide.docx", b"not a zip")


# ---- step 2: chunking ----
def test_chunks_carry_source_and_section(blocks):
    chunks = chunk_blocks(blocks, NAME)
    attendance = [c for c in chunks if c["section"] == "2. Attendance Policy"]
    assert len(attendance) == 1 and "75%" in attendance[0]["text"]
    assert all(c["source"] == NAME and c["id"].startswith(NAME + "#") for c in chunks)
    assert any(c["section"] == "5. Sample Semester Plan > Semester 2" for c in chunks)
    assert sum(1 for c in chunks if c["text"].startswith("Code: ")) == 7  # one chunk per course


def test_split_text_respects_size_and_overlaps_whole_pieces():
    lines = [f"Line number {i} of a long section." for i in range(40)]
    chunks = split_text("\n".join(lines), chunk_size=200, overlap=60)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert right.split("\n")[0] in left.split("\n")  # the next chunk starts with a whole line of the previous
    assert all(line in "\n".join(chunks).split("\n") for line in lines)  # nothing lost


# ---- step 3: embeddings ----
def test_embedder_normalises_keeps_order_and_adds_prefixes():
    client = FakeEmbeddings()
    embedder = Embedder(client, "fake", document_prefix="search_document: ", query_prefix="search_query: ")
    vectors = embedder.embed_documents(["attendance policy", "machine learning"])
    assert abs(sum(x * x for x in vectors[0]) - 1) < 1e-9
    assert vectors[0] != vectors[1]  # order kept although the fake returns items reversed
    embedder.embed_query("attendance")
    assert client.calls[0][0].startswith("search_document: ") and client.calls[1] == ["search_query: attendance"]


# ---- steps 4 and 5: storage and retrieval ----
@pytest.mark.parametrize("question, expected", [
    ("What is the minimum attendance requirement?", "75%"),
    ("prerequisites for Machine Learning", "CS102 and STAT201"),
    ("How many credits is Database Systems?", "Course: Database Systems; Credits: 3"),
])
def test_retrieval_finds_the_right_chunk(kb, question, expected):
    results = kb.search(question, k=3)
    assert any(expected in r["text"] for r in results)
    assert all({"source", "section", "text", "score"} <= set(r) and "vector" not in r for r in results)


def test_store_is_saved_and_reloaded(kb, tmp_path):
    again = VectorStore(tmp_path / "store.json")
    assert again.sources() == kb.store.sources() and len(again.items) == len(kb.store.items)


def test_reindexing_a_file_replaces_its_chunks(kb):
    count = len(kb.store.items)
    kb.index_document(NAME, SAMPLE.read_bytes())
    assert len(kb.store.items) == count


def test_mmr_skips_near_duplicates():
    store = VectorStore()
    store.items = [
        {"id": "a", "source": "s", "section": "x", "text": "a", "vector": [1.0, 0.0]},
        {"id": "b", "source": "s", "section": "x", "text": "b", "vector": [1.0, 0.0]},   # copy of a
        {"id": "c", "source": "s", "section": "y", "text": "c", "vector": [0.8, 0.6]},
    ]
    assert [r["id"] for r in store.search([1.0, 0.0], k=2, mmr_lambda=1.0)] == ["a", "b"]  # plain top-k
    # MMR, lambda 0.3: b = 0.3*1.0 - 0.7*1.0 = -0.40 ; c = 0.3*0.8 - 0.7*0.8 = -0.32 -> c wins
    assert [r["id"] for r in store.search([1.0, 0.0], k=2, mmr_lambda=0.3)] == ["a", "c"]


def test_min_score_filters_weak_matches(kb):
    assert kb.search("What is the minimum attendance requirement?", min_score=1.01) == []


def _tiny_docx(paragraphs):
    xml = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           + "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs) + "</w:body></w:document>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_docx_without_styles_still_works():
    assert load_document("t.docx", _tiny_docx(["One.", "Two."])) == [
        {"type": "paragraph", "text": "One."}, {"type": "paragraph", "text": "Two."}]
