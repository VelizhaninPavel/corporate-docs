from pathlib import Path
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn


def read_table(table):
    lines = []

    headers = [
        cell.text.strip()
        for cell in table.rows[0].cells
    ]

    for row in table.rows[1:]:
        values = []

        for header, cell in zip(headers, row.cells):
            text = cell.text.strip()

            if text:
                values.append(f"{header}: {text}")

        if values:
            lines.append("; ".join(values))

    return "\n".join(lines)

def detect_department(title):
    title = title.lower()

    if "дбрцт" in title:
        return "ДБРЦТ"

    if "дирекции иб" in title:
        return "Дирекция ИБ"

    if "тех дирекции" in title:
        return "Техническая дирекция"

    return "Не определено"

def load_docx(path):
    path = Path(path)
    document = Document(path)

    blocks = []

    for element in document.element.body:

        if element.tag == qn("w:p"):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()

            if text:
                blocks.append(text)

        elif element.tag == qn("w:tbl"):
            table = Table(element, document)
            text = read_table(table)

            if text:
                blocks.append(text)

    return {
        "document_id": path.stem,
        "source": path.name,
        "title": blocks[0] if blocks else path.stem,
        "blocks": blocks,
        "department": detect_department(path.stem),
        "text": "\n".join(blocks)
    }


def load_documents(folder):
    documents = []

    for path in sorted(Path(folder).rglob("*.docx")):
        if path.name.startswith("~$"):
            continue

        documents.append(load_docx(path))

    return documents