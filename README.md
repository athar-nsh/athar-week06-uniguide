# UniGuide — Academic Advisor Agent

ITI Athar · Weeks 5–6 project. A Streamlit app in which **Emma**, an academic advisor at the fictional Northstar University, answers students from the university's documents (RAG), calculates GPAs with a tool, and remembers the conversation.

Everything an agent framework would normally do is written here in plain Python: the message list, the tool loop, document extraction, chunking, the vector store, retrieval and the RAG context. The `openai` client library is used only to send chat and embedding requests.

## Requirements checklist

| Brief | Where |
|---|---|
| Streamlit chat; history as a list of `system` / `user` / `assistant` (and `tool`) messages, sent with every request | `app.py`, `agent.run_turn()` |
| **New conversation** button clears the history | `app.py` → `new_conversation()` |
| Sidebar: system prompt, temperature, maximum output tokens | `app.py`, sidebar |
| Tool `search_university_docs` (name, description, parameters) | `tools.py` |
| Tool `calculate_gpa` (name, description, parameters) | `tools.py` |
| The agent decides: answer directly, search, or calculate | tool schemas + Emma's prompt; the loop in `agent.py` |
| Upload a DOCX (TXT/Markdown also supported) | sidebar uploader → `KnowledgeBase.index_document()` |
| Text extraction | `rag/document_loader.py` (standard library only) |
| Chunking with metadata (document name, section) | `rag/chunking.py` |
| Embeddings | `rag/embeddings.py` |
| Storage of vectors, text and metadata | `rag/retrieval.py` → `VectorStore` (JSON file) |
| Retrieval: embed the query, compare vectors, return the best chunks | `VectorStore.search()` (cosine + MMR) |
| Grounded answer from the retrieved chunks only | Emma's prompt + the rule returned with the search results |
| Sources shown (document and section) | under each answer in `app.py`; cited inline by Emma |
| Persona: Emma, never invents policies, says when something is not found | `DEFAULT_SYSTEM_PROMPT` in `app.py` |
| No agent/RAG frameworks; no hard-coded keys (`.env.example`); no `eval()` | whole project |

## Files

| File | What it holds |
|---|---|
| `app.py` | Streamlit interface: knowledge-base panel, settings, chat, sources, tool trace |
| `agent.py` | Settings from `.env`, the model call and the tool loop (`run_turn`), cited sources |
| `tools.py` | The two tools, their JSON schemas and `run_tool()` |
| `rag/document_loader.py` | Reads `.docx` (headings, paragraphs, tables) and `.txt` / `.md` |
| `rag/chunking.py` | Section-aware chunks; recursive splitting with overlap for long sections |
| `rag/embeddings.py` | Embedding requests, in batches, normalised vectors |
| `rag/retrieval.py` | `VectorStore` (save/load, cosine, MMR) and `KnowledgeBase` (index + search) |
| `data/UniGuide_Computer_Science_Student_Guide_Sample.docx` | The sample document from the brief (initial knowledge base) |
| `tests/` | 39 checks, with fake model clients (no key needed) |
| `DEMO.md`, `screenshots/` | Short demonstration: how the agent picks a tool and how RAG retrieves chunks |
| `TEST_LOG.md`, `REAL_MODEL_CHECK.md` | Test runs, and the seven brief questions run against real models |

## How it works

```
 Upload DOCX ─► extract blocks ─► chunk by section ─► embed each chunk ─► store (text + metadata + vector)
                (headings,        (+ split long ones                       data/index/vector_store.json
                 paragraphs,       with overlap)
                 table rows)

 Student ─► messages list ─► model + 2 tool schemas
                                   │
             ┌─────────────────────┼───────────────────────┐
        text answer      search_university_docs        calculate_gpa
        (greeting,        embed query → cosine →       Σ(points × credits)
         follow-up)       MMR top 3 chunks              ÷ Σ credits
                                   │                        │
                                   └── results added as "tool" messages ──► model again ──► answer + sources
```

**RAG pipeline, step by step**

1. **Extraction.** A `.docx` is a zip file. `document_loader.py` reads `word/document.xml` and `word/styles.xml` with `zipfile` and `xml.etree`. It keeps headings as their own blocks and turns each table row into labelled text, for example `Code: CS301; Course: Machine Learning; Credits: 3; Prerequisites: CS102 and STAT201`.
2. **Chunking.** Blocks are grouped under their heading, so every chunk knows its section (`2. Attendance Policy`, `5. Sample Semester Plan > Semester 2`). Each course row is one chunk, because one row is one fact. Sections longer than 500 characters are split on paragraphs, then lines, then sentences, then words. The next chunk starts with the last whole lines of the previous one, up to 100 characters, so nothing is cut in the middle. The sample guide gives 17 chunks.
3. **Embeddings.** Each chunk is embedded together with its section name. With `nomic-embed-text`, documents and queries get the prefixes the model was trained with.
4. **Storage.** Text, metadata and vector go into one JSON file. Uploading the same file again replaces its chunks.
5. **Retrieval.** The question is embedded and compared with every stored vector by cosine similarity. Vectors are normalised, so this is a dot product. The best 10 are re-ranked with MMR (Maximal Marginal Relevance), and 3 are returned: each pick balances similarity to the question against similarity to chunks already picked.
6. **Grounded answer.** The chunks go back to the model as a `tool` message, together with the rule "answer only from these results; if they do not answer the question, say so and refer to the Academic Advising Office".
7. **Sources.** The app shows, under the answer, the retrieved sections that the answer cites.

The class notebook (`rag_pipeline.ipynb`) builds the same pipeline with LangChain and Chroma, which this brief does not allow. The table shows what replaces each library step:

| Notebook (library) | Here (own code) |
|---|---|
| `PyPDFLoader` | `load_docx()` / `load_text()` |
| `RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)` | `split_text()` + section grouping in `chunk_blocks()` |
| `OpenAIEmbeddings` | `Embedder` (any OpenAI-compatible `/embeddings` endpoint) |
| `Chroma.from_documents(...)` | `VectorStore` (JSON) |
| `as_retriever(search_type="mmr", k=3)` | `VectorStore.search(k=3, mmr_lambda=0.7)` |
| `@tool` + `create_agent` | `TOOL_SCHEMAS` + `run_turn()` |

## Run it

**1. Install** (Python 3.10 or newer)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Models.** With [Ollama](https://ollama.com), free and local:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

**3. Settings.** Copy `.env.example` to `.env`. Option A, Ollama, works without changes. For OpenAI or another provider, fill in Option B. The `.env` file is in `.gitignore`.

**4. Start**

```bash
streamlit run app.py
```

In the sidebar, upload `data/UniGuide_Computer_Science_Student_Guide_Sample.docx` or click **Use the sample student guide**. Then ask Emma a question. **View chunks** shows exactly what was indexed.

## Try these questions (from the brief)

| Question | Expected |
|---|---|
| What is the minimum attendance requirement? | search → 75%, with source |
| What are the prerequisites for Machine Learning? | search → CS102 and STAT201 |
| How many credits is Database Systems? | search → 3 credits |
| Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course. | GPA tool → 3.35 |
| Can I register for Machine Learning if I have not passed Statistics? | search → Statistics is a prerequisite |
| What is the university's scholarship policy? | not found in the document, Academic Advising Office |
| Hello, my name is Sara. I am a second-year student. | no tool; remembered later in the conversation |

All seven gave the expected answer in 3 of 3 runs with `qwen2.5:7b` and `nomic-embed-text`. See [REAL_MODEL_CHECK.md](REAL_MODEL_CHECK.md), which also lists the problems found on the way and how they were fixed.

## Screenshots

**1. Document upload** — the guide is read, chunked and embedded; *View chunks* shows what was indexed.

![Document upload](screenshots/1_document_upload.png)

**2. RAG answer with its source**

![RAG answer with source](screenshots/2_rag_answer_with_source.png)

**3. GPA calculation with the tool**

![GPA calculation](screenshots/3_gpa_calculation.png)

**4. Remembered context** — Emma recalls the name and year given earlier in the conversation.

![Remembered context](screenshots/4_remembered_context.png)

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

There are 39 checks in four files: the RAG pipeline, the tools, the loop and the app. The fake clients replace only the network calls; see [TEST_LOG.md](TEST_LOG.md).

## Safety

- API keys only in `.env` (ignored by git). `.env.example` holds variable names only.
- No `eval()`. GPA input is validated: numbers only, grade points 0–4, credits above 0, at most 20 courses. Arithmetic uses `Decimal`.
- A bad tool call returns an error to the model and never crashes the app. A model or embedding failure is shown in the app, and the half-finished turn is removed from the history.
- Northstar University and its guide are fictional sample data from the brief.

## Credits

Tool schemas follow the OpenAI Chat Completions "tools" format. MMR follows Carbonell and Goldstein (1998), *The use of MMR, diversity-based reranking for reordering documents and producing summaries*. `nomic-embed-text` task prefixes follow the model's documentation. The chat loop is extended from my Week 5 project ([athar-week05-agent-chat](https://github.com/athar-nsh/athar-week05-agent-chat)).

## License

MIT, see [LICENSE](LICENSE). Cite with [CITATION.cff](CITATION.cff).
