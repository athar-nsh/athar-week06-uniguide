# Short demonstration

This page follows two questions through the code: one that needs the document (RAG) and one that needs the GPA tool. To repeat it, start the app, index the sample guide, ask the question, and open **Tools used** under the answer.

## 1. How the agent selects and executes a tool

The program contains no `if "GPA" in question` rule. The model makes the choice, and the code carries it out.

1. `run_turn()` in `agent.py` sends the whole message list and two tool schemas (`TOOL_SCHEMAS` in `tools.py`). Each schema has a name, a description that says when to use the tool, and its parameters.
2. The model replies in one of two ways: with text, which ends the turn, or with a **tool call**, which is a tool name and JSON arguments.
3. `run_tool()` parses the JSON, calls the matching Python function and returns the result as JSON. An invalid call returns an error message instead of raising an exception.
4. The result is added to the list as a `tool` message with the same `tool_call_id`, and the list is sent again. The loop stops at a text answer, or after 5 rounds.

**Example: GPA**

| Step | Content |
|---|---|
| Student | Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course. |
| Model asks for | `calculate_gpa({"courses":[{"credits":3,"grade_points":3.7},{"credits":3,"grade_points":3}]})` |
| Python returns | `gpa: 3.35`, working `((3.7 × 3) + (3 × 3)) ÷ 6 = 3.35` |
| Model answers | Your GPA is 3.35. |

The number is computed by Python, not by the model. For "Hello, my name is Sara", the model returns text at once and no tool runs.

## 2. How RAG retrieves document chunks

**Before any question (once per document):** the DOCX is read into headings, paragraphs and table rows → grouped into 17 chunks, each with its document name and section → each chunk becomes a 768-number vector → text, metadata and vectors are saved in one JSON file.

**For each question:**

| Step | Example: "What is the minimum attendance requirement?" |
|---|---|
| 1. The model writes a search query | `search_university_docs({"query":"minimum attendance requirement","top_k":3})` |
| 2. The query becomes a vector | same embedding model as the chunks |
| 3. It is compared with all 17 chunks | cosine similarity |
| 4. Three chunks are picked with MMR | *2. Attendance Policy*, *7. Frequently Asked Questions*, *3. Course Registration Rules* |
| 5. The chunks go back to the model | as a `tool` message, with the rule "answer only from this text" |
| 6. The model answers and cites | "at least 75% of the lectures and practical sessions", section *2. Attendance Policy* |

## 3. When the document has no answer

"What is the university's scholarship policy?" also triggers a search, and the search still returns the three closest chunks, because similarity is always relative. None of them answers the question. Emma therefore says the information was not found and refers the student to the Academic Advising Office, and the app shows no source.

## 4. Memory

The model itself keeps nothing between requests. The app keeps the message list in `st.session_state` and sends all of it every time, so Sara's name and year are still there for the next question. **New conversation** replaces the list with a fresh one that holds only the system prompt.
