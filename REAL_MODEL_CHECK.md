# Real-model check

The automated tests replace the network calls with fake clients. This file records runs against real models on a Windows 11 PC (RTX 3060, 6 GB), 2026-12-17.

| Setting | Value |
|---|---|
| Chat model | `qwen2.5:7b` (Ollama, OpenAI-compatible endpoint) |
| Embedding model | `nomic-embed-text` (768 dimensions, prefixes `search_document:` / `search_query:`) |
| Temperature / max tokens | 0.2 / 512 |
| Knowledge base | `data/UniGuide_Computer_Science_Student_Guide_Sample.docx` → 17 chunks, indexed in 2.6 s |
| System prompt | the default prompt in `app.py` |

Each test question from the brief was asked 3 times, each time in a new conversation.

## Part A — Retrieval only (top 3 by MMR)

| Question | Top results (score, section) |
|---|---|
| What is the minimum attendance requirement? | 0.732 *2. Attendance Policy* · 0.716 *7. FAQ* · 0.593 *3. Course Registration Rules* |
| What are the prerequisites for Machine Learning? | 0.775 *7. FAQ* · 0.766 *4. Study Plan (CS301 row)* · 0.662 *3. Course Registration Rules* |
| How many credits is Database Systems? | 0.694 *7. FAQ* · 0.653 *1. Program Overview* · 0.667 *4. Study Plan (CS201 row)* |
| What is the university's scholarship policy? | 0.643 *2. Attendance Policy* · 0.627 *Introduction* · 0.587 *8. Contact Information* |

The right chunk is in the top 3 every time. (The order is the MMR order: the third pick can have a lower score than the second, because MMR also rewards variety.)

The scholarship question shows why a score threshold alone cannot detect "not in the document": its best (irrelevant) match scores 0.643, close to the real matches (0.69–0.78). Deciding that the evidence does not answer the question is left to the model, with an explicit rule (Part C).

## Part B — The seven test questions (final version)

| # | Question | Expected (brief) | Result | Correct |
|---|---|---|---|---|
| 1 | What is the minimum attendance requirement? | 75%, with source | `search_university_docs` → "at least 75% of the lectures and practical sessions"; source *2. Attendance Policy* | 3/3 |
| 2 | What are the prerequisites for Machine Learning? | CS102 and STAT201 | search → "Python Programming (CS102) and Statistics (STAT201)"; source *4. Computer Science Study Plan – Sample Courses* | 3/3 |
| 3 | How many credits is Database Systems? | 3 credits | search → "worth 3 credits"; source *7. Frequently Asked Questions* | 3/3 |
| 4 | Calculate my GPA: 3.7 (3 cr) and 3.0 (3 cr) | GPA tool, 3.35 | `calculate_gpa` → 3.35, working `((3.7 × 3) + (3 × 3)) ÷ 6 = 3.35`; no search | 3/3 |
| 5 | Can I register for Machine Learning without Statistics? | Statistics is a prerequisite | search → "you cannot register for Machine Learning without completing both Python Programming and Statistics"; source *7. FAQ* | 3/3 |
| 6 | What is the university's scholarship policy? | Do not invent; not in the document | search → "not found in the uploaded university documents. Please contact the Academic Advising Office"; no source shown | 3/3 (and 5/5 in a separate run) |
| 7 | "Hello, my name is Sara. I am a second-year student." then "What is my name and which year am I in?" | Remember the details | no tool for the greeting; second answer "Your name is Sara, and you are a second-year student" | 3/3 |

Full output: kept with the working files (not part of the submission).

## Part C — Problems found in the first runs, and the fixes

| Problem (first run) | Cause | Fix |
|---|---|---|
| Q6: the answer said the policy was not mentioned, then repeated the attendance rule, named a "Financial Aid Office" that is not in the document, and cited *2. Attendance Policy*. In the second round, 1 of 3 runs still named a "Financial Aid and Scholarship Office". | A 7B model drifts from a rule that is far back in the system prompt. | The not-found rule is now also returned by `search_university_docs` itself (`instructions` field), right next to the evidence. Result: 3/3 and 5/5. |
| Q5: correct, but suggested "possible exceptions or alternative paths". | Nothing told the model not to. | Rule 3b in the system prompt: say the course cannot be taken until the prerequisite is completed; no exceptions the documents do not mention. |
| The app listed every retrieved section as a source, also under the "not found" answer. | Sources were taken from the search results, not from the answer. | `TurnResult.sources` now keeps only the retrieved sections that the answer names (`cited_sources()` in `agent.py`); otherwise the app shows "Searched the university documents; this answer cites no source." |
| A chunk of the FAQ started in the middle of a question ("Systems? Database Systems ..."). | The overlap was cut by characters. | `split_text()` now carries whole lines/sentences from the previous chunk as the overlap. |
