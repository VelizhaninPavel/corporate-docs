import re
from dataclasses import dataclass
from pathlib import Path
from textwrap import wrap

from docx import Document
from docx.table import Table
from pypdf import PdfReader

SECTION = re.compile(r"^(\d+)\.\s+\S")
POINT = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+\S")
MAX_CHARS = 1800
SUPPORTED_SUFFIXES = {".docx", ".pdf"}


class DocumentReadError(ValueError):
    pass


@dataclass(frozen=True)
class Fragment:
    document: str
    section: str | None
    point: str | None
    text: str
    document_id: str | None = None
    page: int | None = None
    source_url: str | None = None
    departments: tuple[str, ...] = ()

    def search_text(self) -> str:
        return "\n".join(part for part in (self.document, *self.departments, self.section, self.text) if part)


def split_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    return wrap(text, width=MAX_CHARS, break_long_words=True, break_on_hyphens=False)


def read_fragments(path: Path) -> list[Fragment]:
    match path.suffix.lower():
        case ".docx":
            fragments = read_docx(path)
        case ".pdf":
            fragments = read_pdf(path)
        case _:
            raise DocumentReadError("Поддерживаются только DOCX и PDF.")
    if not fragments:
        raise DocumentReadError("Не удалось извлечь текст.")
    return fragments


def read_docx(path: Path) -> list[Fragment]:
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
        for piece in split_text(text):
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


def read_pdf(path: Path) -> list[Fragment]:
    fragments = []
    unreadable_pages = []
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            raise DocumentReadError("PDF защищён паролем.")
        for page_number, page in enumerate(reader.pages, 1):
            text = page.extract_text().strip()
            if not text:
                if len(page.images):
                    unreadable_pages.append(page_number)
                continue
            lines: list[str] = []
            length = 0
            for line in text.splitlines():
                for part in split_text(line.strip()) if line.strip() else []:
                    if lines and length + len(part) + 1 > MAX_CHARS:
                        fragments.append(Fragment(path.name, None, None, "\n".join(lines), page=page_number))
                        lines.clear()
                        length = 0
                    length += len(part) + bool(lines)
                    lines.append(part)
            if lines:
                fragments.append(Fragment(path.name, None, None, "\n".join(lines), page=page_number))
    if unreadable_pages:
        pages = ", ".join(map(str, unreadable_pages))
        raise DocumentReadError(f"Страницы без текстового слоя: {pages}. Сначала распознай PDF (OCR).")
    return fragments
