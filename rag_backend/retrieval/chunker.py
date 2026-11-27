import re
import hashlib


POINT_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)\.\s+"
)


def create_chunk(document, section, point, blocks):

    text = "\n".join(blocks).strip()

    chunk_id = hashlib.sha256(
        f"{document['source']}|{point}|{text}".encode("utf-8")
    ).hexdigest()[:24]

    return {
        "chunk_id": chunk_id,
        "document_id": document["document_id"],
        "source": document["source"],
        "title": document["title"],
        "section": section,
        "point": point,
        "text": text,
        "department": document["department"],
        "source_type": "regulation"
    }


def chunk_document(document):
    chunks = []

    current_section = ""
    current_point = ""
    current_blocks = []

    for block in document["blocks"][1:]:

        match = POINT_PATTERN.match(block)

        if match:

            if current_blocks:
                chunks.append(
                    create_chunk(
                        document,
                        current_section,
                        current_point,
                        current_blocks
                    )
                )

            current_point = match.group(1)
            current_blocks = [block]

            if "." not in current_point:
                current_section = block

        else:
            current_blocks.append(block)

    if current_blocks:
        chunks.append(
            create_chunk(
                document,
                current_section,
                current_point,
                current_blocks
            )
        )

    return chunks


def chunk_documents(documents):
    chunks = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks