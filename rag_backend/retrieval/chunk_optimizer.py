
import hashlib

from collections import defaultdict


def get_parent_points(point):
    parts = point.split(".")

    return [
        ".".join(parts[:i])
        for i in range(1, len(parts))
    ]


def update_chunk_id(chunk):
    value = (
        f"{chunk['document_id']}|"
        f"{chunk['point']}|"
        f"{chunk['text']}|"
        f"{chunk.get('parent_context', '')}"
    )

    chunk["chunk_id"] = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:24]


def optimize_document(chunks):
    by_point = {
        chunk["point"]: chunk
        for chunk in chunks
        if chunk["point"]
    }

    children = defaultdict(list)

    for chunk in chunks:
        point = chunk["point"]

        if "." in point:
            parent = point.rsplit(".", 1)[0]
            children[parent].append(chunk)

    merged = {}
    skipped = set()

    for point, child_chunks in children.items():
        parent = by_point.get(point)

        if not parent:
            continue

        is_list = (
            parent["text"].rstrip().endswith(":")
            and len(child_chunks) >= 2
            and all(
                len(child["text"].split()) <= 12
                and not children.get(child["point"])
                for child in child_chunks
            )
        )

        if not is_list:
            continue

        item = dict(parent)

        item["text"] = "\n".join(
            [parent["text"]]
            + [
                child["text"]
                for child in child_chunks
            ]
        )

        item["included_points"] = [
            point
        ] + [
            child["point"]
            for child in child_chunks
        ]

        merged[point] = item

        skipped.update(
            child["point"]
            for child in child_chunks
        )

    optimized = []

    for chunk in chunks:
        point = chunk["point"]

        if point in skipped:
            continue

        is_section_heading = (
            point
            and "." not in point
            and chunk["text"].strip()
            == chunk["section"].strip()
            and children.get(point)
        )

        if is_section_heading:
            continue

        item = dict(
            merged.get(point, chunk)
        )

        parent_context = []

        for parent_point in get_parent_points(point):
            parent = by_point.get(parent_point)

            if not parent:
                continue

            heading = parent["text"].splitlines()[0]

            if heading == chunk["section"]:
                continue

            parent_context.append(heading)

        item["parent_context"] = "\n".join(
            parent_context
        )

        item.setdefault(
            "included_points",
            [point] if point else []
        )

        update_chunk_id(item)

        optimized.append(item)

    return optimized


def optimize_chunks(chunks):
    documents = defaultdict(list)

    for chunk in chunks:
        documents[
            chunk["document_id"]
        ].append(chunk)

    optimized = []

    for document_chunks in documents.values():
        optimized.extend(
            optimize_document(document_chunks)
        )

    return optimized
