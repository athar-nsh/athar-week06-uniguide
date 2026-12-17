"""Step 1 of the RAG pipeline: read a document and extract its text.

A .docx file is a zip archive. The text is in word/document.xml, and the
style names (Heading 1, Heading 2, ...) are in word/styles.xml. This module
reads both with the Python standard library only (zipfile + xml.etree), and
returns the document as an ordered list of blocks:

    {"type": "heading",   "level": 1, "text": "2. Attendance Policy"}
    {"type": "paragraph", "text": "Students are expected to attend ..."}
    {"type": "table_row", "text": "Code: CS301; Course: Machine Learning; ..."}

Keeping headings as their own blocks is what lets the chunker attach a
section name to every chunk, so answers can cite "section 2. Attendance Policy".

Plain-text files (.txt, .md) are also supported: a line starting with '#'
is a heading, and blank lines separate paragraphs.
"""

from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SUPPORTED = (".docx", ".txt", ".md")


def _style_names(archive: zipfile.ZipFile) -> dict[str, str]:
    """Map style ids (e.g. 'Heading1') to style names (e.g. 'heading 1')."""
    try:
        root = ET.fromstring(archive.read("word/styles.xml"))
    except KeyError:
        return {}
    names = {}
    for style in root.iter(f"{W}style"):
        name = style.find(f"{W}name")
        if name is not None:
            names[style.get(f"{W}styleId")] = name.get(f"{W}val", "")
    return names


def _heading_level(style_id: str | None, names: dict[str, str]) -> int | None:
    """Return 1, 2, 3... for heading styles, 0 for Title, None for normal text."""
    if not style_id:
        return None
    name = names.get(style_id, style_id).lower().replace(" ", "")
    if name == "title":
        return 0
    match = re.fullmatch(r"heading(\d)", name)
    return int(match.group(1)) if match else None


def _paragraph_text(p: ET.Element) -> str:
    """Join the text runs of one paragraph; a line break inside it becomes a new line."""
    parts = []
    for node in p.iter():
        if node.tag == f"{W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{W}tab":
            parts.append(" ")
        elif node.tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
    lines = ["".join(line.split()) and " ".join(line.split()) for line in "".join(parts).split("\n")]
    return "\n".join(line for line in lines if line)


def _table_blocks(table: ET.Element) -> list[dict]:
    """Turn a table into one block per row, labelled with the header row.

    'CS301 | Machine Learning | 3 | CS102 and STAT201' becomes
    'Code: CS301; Course: Machine Learning; Credits: 3; Prerequisites: CS102 and STAT201'
    so each row can be found and understood on its own.
    """
    rows = []
    for tr in table.iter(f"{W}tr"):
        cells = [" ".join(_paragraph_text(p) for p in tc.iter(f"{W}p")).strip() for tc in tr.iter(f"{W}tc")]
        rows.append(cells)
    if not rows:
        return []
    if len(rows) == 1:  # a one-row table is layout, not data
        return [{"type": "paragraph", "text": " | ".join(c for c in rows[0] if c)}]
    header = rows[0]
    blocks = []
    for cells in rows[1:]:
        pairs = [f"{h}: {c}" for h, c in zip(header, cells) if c]
        blocks.append({"type": "table_row", "text": "; ".join(pairs)})
    return blocks


def load_docx(data: bytes) -> list[dict]:
    """Extract headings, paragraphs and table rows from .docx bytes, in reading order."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = _style_names(archive)
        body = ET.fromstring(archive.read("word/document.xml")).find(f"{W}body")

    blocks: list[dict] = []
    for element in body:
        if element.tag == f"{W}p":
            text = _paragraph_text(element)
            if not text:
                continue
            style = element.find(f"{W}pPr/{W}pStyle")
            level = _heading_level(style.get(f"{W}val") if style is not None else None, names)
            if level is None:
                blocks.append({"type": "paragraph", "text": text})
            else:
                blocks.append({"type": "heading", "level": level, "text": text})
        elif element.tag == f"{W}tbl":
            blocks.extend(_table_blocks(element))
    return blocks


def load_text(data: bytes) -> list[dict]:
    """Extract blocks from a plain-text or Markdown file."""
    blocks: list[dict] = []
    paragraph: list[str] = []

    def flush():
        if paragraph:
            blocks.append({"type": "paragraph", "text": " ".join(paragraph)})
            paragraph.clear()

    for line in data.decode("utf-8", errors="replace").splitlines():
        stripped = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.*)", stripped)
        if heading:
            flush()
            blocks.append({"type": "heading", "level": len(heading.group(1)), "text": heading.group(2)})
        elif not stripped:
            flush()
        else:
            paragraph.append(stripped)
    flush()
    return blocks


def load_document(filename: str, data: bytes) -> list[dict]:
    """Pick the right reader from the file extension."""
    name = filename.lower()
    if name.endswith(".docx"):
        return load_docx(data)
    if name.endswith((".txt", ".md")):
        return load_text(data)
    raise ValueError(f"unsupported file type: {filename} (supported: {', '.join(SUPPORTED)})")
