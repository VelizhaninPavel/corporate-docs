import re
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap

from docx import Document
from docx.table import Table

SECTION = re.compile(r"^(\d+)\.\s+\S")
POINT = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+\S")
MAX_CHARS = 1800


@dataclass(frozen=True)
class Fragment:
    document: str
    section: str | None
    point: str | None
    text: str

    def search_text(self) -> str:
        return "\n".join(part for part in (self.document, self.section, self.text) if part)


def read_fragments(path: Path) -> list[Fragment]:
    document = Document(path)
    fragments: list[Fragment] = []
    section: str | None = None
    point: str | None = None
    lines: list[str] = []

    def flush() -> None:
        if lines:
            fragments.append(Fragment(path.name, section, point, "\n".join(lines)))
            lines.clear()

    def add(text: str) -> None:
        pieces = [text] if len(text) <= MAX_CHARS else wrap(
            text, width=MAX_CHARS, break_long_words=False, break_on_hyphens=False
        )
        for piece in pieces:
            if lines and sum(len(line) + 1 for line in lines) + len(piece) > MAX_CHARS:
                flush()
            lines.append(piece)

    for block in document.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    add(" | ".join(cells))
            continue

        text = block.text.strip()
        if not text:
            continue
        item = POINT.match(text)
        if item:
            flush()
            point = item.group(1)
        elif SECTION.match(text):
            flush()
            section = text
            point = None
        add(text)

    flush()
    return fragments
