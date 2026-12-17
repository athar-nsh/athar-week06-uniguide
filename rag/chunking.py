"""Step 2 of the RAG pipeline: split the document into chunks with metadata.

Two ideas are combined:

1. Section-aware grouping. Blocks are grouped under the heading they belong
   to, so every chunk carries its section ("2. Attendance Policy",
   "5. Sample Semester Plan > Semester 1"). That is the source shown to the
   student. Each table row becomes its own chunk, because one row (one
   course) is one fact.

2. Recursive splitting with overlap, for sections longer than `chunk_size`.
   The text is split on the largest separator that works: paragraphs first,
   then lines, then sentences, then words. Neighbouring chunks share up to
   `overlap` characters, so a sentence cut at the edge still appears whole
   in one of them. (This is the idea behind the class notebook's
   RecursiveCharacterTextSplitter, written here without the library.)
"""

from __future__ import annotations

import re

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Cut text into pieces no longer than chunk_size, on the largest separator possible."""
    if len(text) <= chunk_size:
        return [text]
    if not separators:  # no separator left: cut by characters
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    sep, rest = separators[0], separators[1:]
    pieces = [p for p in text.split(sep) if p.strip()]
    if len(pieces) == 1:
        return _split(text, chunk_size, rest)
    out: list[str] = []
    for i, piece in enumerate(pieces):
        piece = piece + (sep.rstrip() if sep.strip() and i < len(pieces) - 1 else "")
        out.extend(_split(piece.strip(), chunk_size, rest))
    return out


def split_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into chunks of at most chunk_size characters.

    Small pieces (lines or sentences) are packed together until the next one
    would not fit. The next chunk then starts with the last whole pieces of
    the previous chunk, up to `overlap` characters, so no piece is ever cut
    in the middle.
    """
    pieces = _split(text.strip(), chunk_size, SEPARATORS)
    chunks: list[list[str]] = []
    current: list[str] = []

    def size(parts: list[str]) -> int:
        return sum(len(p) for p in parts) + max(len(parts) - 1, 0)

    for piece in pieces:
        if current and size(current + [piece]) > chunk_size:
            chunks.append(current)
            carried: list[str] = []
            for previous in reversed(current):  # whole pieces from the end, within `overlap`
                if size([previous] + carried) > overlap or size([previous] + carried + [piece]) > chunk_size:
                    break
                carried.insert(0, previous)
            current = carried
        current.append(piece)
    if current:
        chunks.append(current)
    return ["\n".join(parts) for parts in chunks]


def chunk_blocks(blocks: list[dict], source: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Group blocks by section and return chunks with their metadata.

    Each chunk: {"id", "source", "section", "text"}. The id is
    "<source>#<number>", so a chunk can always be traced back.
    """
    chunks: list[dict] = []
    path: list[str] = []          # current heading path, e.g. ["5. Sample Semester Plan", "Semester 1"]
    buffer: list[str] = []        # paragraphs of the current section

    def section_name() -> str:
        return " > ".join(path) if path else "Introduction"

    def add(text: str) -> None:
        chunks.append({
            "id": f"{source}#{len(chunks) + 1}",
            "source": source,
            "section": section_name(),
            "text": text,
        })

    def flush() -> None:
        if buffer:
            for piece in split_text("\n".join(buffer), chunk_size, overlap):
                add(piece)
            buffer.clear()

    for block in blocks:
        if block["type"] == "heading":
            flush()
            level = max(block["level"], 1)
            path[:] = path[:level - 1] + [block["text"]]
        elif block["type"] == "table_row":
            flush()
            add(block["text"])
        else:
            buffer.append(block["text"])
    flush()
    return chunks


def text_for_embedding(chunk: dict) -> str:
    """The section name is embedded with the text, so 'attendance' finds the attendance section."""
    return f"{chunk['section']}\n{chunk['text']}"


def clean_source_name(filename: str) -> str:
    """Keep only the file name, without folders."""
    return re.split(r"[\\/]", filename)[-1]
