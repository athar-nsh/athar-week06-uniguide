"""The model call and the tool loop, written by hand (no agent framework).

One student turn:
  1. Send the whole message list (system, user, assistant, tool) and the two tool schemas.
  2. If the model answers with text, the turn is done.
  3. If it asks for tools, run each one, add the results to the list as
     "tool" messages, and go back to step 1. The model then writes its
     answer from the tool results (for search, from the retrieved chunks).
  4. Stop after MAX_STEPS rounds, so a confused model cannot loop forever.

Every section returned by the search is kept in `retrieved`; `sources` is
the part of it that the answer cites, which the app shows under the answer.

The openai client library is used only to send the request; it works with
any OpenAI-compatible server (Ollama, OpenAI, Groq...) via LLM_BASE_URL.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOL_SCHEMAS, run_tool

MAX_STEPS = 5


@dataclass
class Settings:
    """Chat model settings read from .env (never hard-coded)."""

    api_key: str
    base_url: str | None
    model: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            api_key=os.getenv("LLM_API_KEY", "ollama"),
            base_url=os.getenv("LLM_BASE_URL") or None,
            model=os.getenv("LLM_MODEL", "qwen2.5:7b"),
        )


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(api_key=settings.api_key, base_url=settings.base_url)


@dataclass
class ToolCallRecord:
    name: str
    arguments: str
    result: str


@dataclass
class TurnResult:
    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)  # every section the search returned, no repeats
    steps: int = 0

    @property
    def sources(self) -> list[dict]:
        """The retrieved sections that the answer actually cites (by section name)."""
        return cited_sources(self.answer, self.retrieved)


def cited_sources(answer: str, retrieved: list[dict]) -> list[dict]:
    """Keep a retrieved section if its name appears in the answer.

    The section name is compared without its number ("Attendance Policy" for
    "2. Attendance Policy"), so "section 2. Attendance Policy" and
    "the Attendance Policy section" both count.
    """
    text = answer.lower()
    cited = []
    for s in retrieved:
        last = s["section"].split(" > ")[-1]
        title = re.sub(r"^\d+(\.\d+)*\.?\s*", "", last).lower()
        if title and title in text:
            cited.append(s)
    return cited


def _assistant_message_to_dict(message) -> dict:
    """Turn the library's message object into a plain dict we can store and resend."""
    entry: dict = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        entry["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ]
    return entry


def _sources_from(result_json: str) -> list[dict]:
    try:
        result = json.loads(result_json)
    except json.JSONDecodeError:
        return []
    return [{"source": r["source"], "section": r["section"]} for r in result.get("results", [])]


def run_turn(client, model: str, messages: list[dict], temperature: float, max_tokens: int,
             kb=None, max_steps: int = MAX_STEPS) -> TurnResult:
    """Answer the last user message. Appends every new message to `messages` in place."""
    records: list[ToolCallRecord] = []
    retrieved: list[dict] = []

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message
        messages.append(_assistant_message_to_dict(message))

        if not message.tool_calls:
            return TurnResult(message.content or "", records, retrieved, step)

        for call in message.tool_calls:
            result = run_tool(call.function.name, call.function.arguments, kb)
            records.append(ToolCallRecord(call.function.name, call.function.arguments, result))
            for s in _sources_from(result):
                if s not in retrieved:
                    retrieved.append(s)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    answer = "I stopped after several tool calls without reaching an answer. Please rephrase the question."
    messages.append({"role": "assistant", "content": answer})
    return TurnResult(answer, records, retrieved, max_steps)
