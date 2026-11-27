
from qdrant_client import models

from retrieval.vector_store import (
    get_client,
    COLLECTION_NAME
)


def point_key(point):
    try:
        return tuple(
            int(part)
            for part in point.split(".")
        )
    except (ValueError, AttributeError):
        return ()


def get_section_chunks(
    document_id,
    department,
    section
):
    client = get_client()

    conditions = {
        "document_id": document_id,
        "department": department,
        "section": section
    }

    search_filter = models.Filter(
        must=[
            models.FieldCondition(
                key=key,
                match=models.MatchValue(value=value)
            )
            for key, value in conditions.items()
        ]
    )

    results = []
    offset = None

    while True:
        records, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=search_filter,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for record in records:
            item = dict(record.payload or {})
            item["id"] = str(record.id)

            results.append(item)

        if offset is None:
            break

    results.sort(
        key=lambda item: (
            point_key(item.get("point")),
            item.get("part", 0)
        )
    )

    return results


def expand_neighbors(
    results,
    radius=1,
    anchor_limit=3,
    max_neighbors=6
):
    main_results = [
        dict(item)
        for item in results
    ]

    seen_ids = {
        item["id"]
        for item in main_results
    }

    neighbors = []
    section_cache = {}

    for anchor in main_results[:anchor_limit]:

        if not all(
            anchor.get(key)
            for key in [
                "document_id",
                "department",
                "section"
            ]
        ):
            continue

        cache_key = (
            anchor["document_id"],
            anchor["department"],
            anchor["section"]
        )

        if cache_key not in section_cache:
            section_cache[cache_key] = (
                get_section_chunks(*cache_key)
            )

        chunks = section_cache[cache_key]

        positions = {
            item["id"]: index
            for index, item in enumerate(chunks)
        }

        position = positions.get(anchor["id"])

        if position is None:
            continue

        start = max(0, position - radius)
        end = min(
            len(chunks),
            position + radius + 1
        )

        for chunk in chunks[start:end]:
            if chunk["id"] in seen_ids:
                continue

            item = dict(chunk)

            item["related_to"] = anchor["id"]
            item["context_type"] = "neighbor"

            neighbors.append(item)
            seen_ids.add(item["id"])

            if len(neighbors) >= max_neighbors:
                return {
                    "main_results": main_results,
                    "neighbors": neighbors
                }

    return {
        "main_results": main_results,
        "neighbors": neighbors
    }
