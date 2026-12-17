# Test log

Command: `python -m pytest -q`

## Run 1 — Linux, Python 3.13 (2026-12-17)

**Status: passed (39/39).**

## Run 2 — Windows 11, Python 3.14.0, project folder on the PC (2026-12-17)

**Status: passed (39/39).** Fresh `.venv` from `requirements-dev.txt`.

## What the 39 tests cover

| File | Tests | What they check |
|---|---|---|
| `tests/test_rag.py` | 15 | DOCX headings, line breaks and table rows (with column names); TXT/Markdown; unsupported and broken files; chunks keep source and section, one chunk per course row; size limit and whole-piece overlap; embeddings are normalised, kept in order and prefixed; retrieval finds the right chunk for three brief questions; store saved and reloaded; re-indexing replaces chunks; MMR skips a near-duplicate; `min_score` |
| `tests/test_tools.py` | 8 | GPA example from the guide (3.35, exact), weighting by credits, 8 kinds of bad input; search returns chunks with source/section, handles no document and empty query; schemas; bad tool calls; the knowledge base reaches the search tool |
| `tests/test_agent.py` | 8 | Greeting without tools; search result sent back to the model; GPA through the loop; both tools in one turn; only cited sections become sources; invalid input sent back to the model; step limit; model failure raised |
| `tests/test_app.py` | 8 | Sidebar controls and Emma's prompt; indexing the sample (17 chunks); embedding service down shows an error; RAG answer shows its source and tool trace; not-found answer shows no source; sidebar values and whole history reach the model; history saved and New conversation clears it; model failure shows an error and keeps history clean |

The fake clients replace only the network calls (`tests/fakes.py`). The fake embedding model is a bag-of-words vector, so the retrieval tests run the real store, scoring and MMR code. Whether a real model answers well is checked separately in [REAL_MODEL_CHECK.md](REAL_MODEL_CHECK.md).
