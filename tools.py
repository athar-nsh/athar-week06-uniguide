"""The two tools Emma can call.

Each tool has:
  1. a JSON schema (name, description, parameters) sent to the model, so it
     knows the tool exists and how to call it;
  2. a plain Python function that does the work.

run_tool() is the single entry point used by the agent loop. Bad JSON, an
unknown tool or wrong arguments become an error message for the model, so
a bad tool call never crashes the conversation.
"""

from __future__ import annotations

import json
import os
from decimal import Decimal, InvalidOperation

MAX_GRADE_POINTS = Decimal("4.0")   # the sample guide uses a 4.0 scale
MAX_COURSES = 20
TOP_K = int(os.getenv("RAG_TOP_K", "3"))
MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.0"))
GROUNDING_RULE = (
    "Answer only from the text in results. If it does not answer the question, say that the "
    "information was not found in the uploaded university documents and refer the student to the "
    "Academic Advising Office. In that case do not name any other office and do not give a source."
)


# ---------------------------------------------------------------------------
# Tool 1: search_university_docs (the RAG tool)
# ---------------------------------------------------------------------------

def search_university_docs(kb, query: str, top_k: int = TOP_K) -> dict:
    """Return the chunks of the uploaded documents that are most relevant to the query."""
    if kb is None or kb.is_empty():
        return {"found": False, "message": "No university document has been uploaded yet."}
    query = (query or "").strip()
    if not query:
        return {"error": "query must not be empty"}
    top_k = max(1, min(int(top_k), 8))
    results = kb.search(query, k=top_k, min_score=MIN_SCORE)
    if not results:
        return {"found": False, "message": "No relevant text was found in the uploaded documents."}
    return {
        "found": True,
        # Repeated next to the evidence because small models follow a rule
        # better when it sits right before the text they answer from.
        "instructions": GROUNDING_RULE,
        "results": [
            {"source": r["source"], "section": r["section"], "text": r["text"], "score": round(r["score"], 3)}
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# Tool 2: calculate_gpa
# ---------------------------------------------------------------------------

def _number(value, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a number, got {value!r}") from None


def calculate_gpa(courses: list) -> dict:
    """GPA = sum(grade points x credits) / total credits, as in section 6 of the guide.

    Decimal is used instead of float so 3.7 x 3 is exactly 11.1.
    """
    if not isinstance(courses, list) or not courses:
        return {"error": "courses must be a non-empty list of {grade_points, credits}"}
    if len(courses) > MAX_COURSES:
        return {"error": f"at most {MAX_COURSES} courses"}

    points_total = Decimal(0)
    credits_total = Decimal(0)
    terms = []
    try:
        for i, course in enumerate(courses, start=1):
            if not isinstance(course, dict):
                raise ValueError(f"course {i} must be an object with grade_points and credits")
            gp = _number(course.get("grade_points"), f"course {i} grade_points")
            cr = _number(course.get("credits"), f"course {i} credits")
            if not Decimal(0) <= gp <= MAX_GRADE_POINTS:
                raise ValueError(f"course {i} grade_points must be between 0 and {MAX_GRADE_POINTS}")
            if cr <= 0 or cr > 30:
                raise ValueError(f"course {i} credits must be more than 0 and at most 30")
            points_total += gp * cr
            credits_total += cr
            terms.append(f"({gp} × {cr})")
    except ValueError as exc:
        return {"error": str(exc)}

    gpa = (points_total / credits_total).quantize(Decimal("0.01"))
    return {
        "gpa": float(gpa),
        "total_grade_points": float(points_total),
        "total_credits": float(credits_total),
        "working": f"({' + '.join(terms)}) ÷ {credits_total} = {gpa}",
    }


# ---------------------------------------------------------------------------
# Schemas sent to the model (OpenAI-compatible "tools" format)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_university_docs",
            "description": (
                "Search the uploaded Northstar University documents (student guide, policies, "
                "courses, credits, prerequisites, registration rules, contacts). Returns the most "
                "relevant text chunks with their document name and section. Use it for any "
                "university-specific question. Do not use it for greetings or GPA arithmetic."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, in English, e.g. 'prerequisites for Machine Learning'",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "How many chunks to return (1-8, default 3)",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_gpa",
            "description": (
                "Calculate a GPA on a 4.0 scale: sum of (grade points x credits) divided by "
                "total credits. Use it whenever the student asks for a GPA calculation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "courses": {
                        "type": "array",
                        "description": "One item per course",
                        "items": {
                            "type": "object",
                            "properties": {
                                "grade_points": {"type": "number", "description": "Grade points, 0 to 4.0"},
                                "credits": {"type": "number", "description": "Credit hours of the course"},
                            },
                            "required": ["grade_points", "credits"],
                        },
                    }
                },
                "required": ["courses"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SCHEMAS]


def run_tool(name: str, arguments_json: str, kb=None) -> str:
    """Run one tool call from the model and return its result as a JSON string."""
    try:
        args = json.loads(arguments_json or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        if name == "search_university_docs":
            result = search_university_docs(kb, **args)
        elif name == "calculate_gpa":
            result = calculate_gpa(**args)
        else:
            result = {"error": f"unknown tool '{name}'"}
    except (json.JSONDecodeError, ValueError) as exc:
        result = {"error": f"bad arguments: {exc}"}
    except TypeError as exc:
        result = {"error": f"wrong arguments for {name}: {exc}"}
    return json.dumps(result, ensure_ascii=False)
