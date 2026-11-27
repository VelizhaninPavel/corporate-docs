
def build_context(
    main_results,
    neighbors=None
):
    neighbors = neighbors or []

    sources = []
    blocks = []
    seen_ids = set()

    groups = [
        ("retrieved", main_results),
        ("neighbor", neighbors)
    ]

    for context_type, results in groups:

        for result in results:
            point_id = result["id"]

            if point_id in seen_ids:
                continue

            seen_ids.add(point_id)

            source_id = f"S{len(sources) + 1}"

            source = {
                "source_id": source_id,
                "chunk_id": result.get("chunk_id"),
                "document_id": result["document_id"],
                "document": result["title"],
                "file": result.get("source"),
                "department": result["department"],
                "section": result.get("section"),
                "point": result.get("point"),
                "included_points": result.get(
                    "included_points",
                    [result.get("point")]
                ),
                "part": result.get("part"),
                "context_type": context_type,
                "source_type": result.get("source_type"),
                "rerank_score": result.get(
                    "rerank_score"
                ),
                "text": result["text"]
            }

            sources.append(source)

            block = [
                f"[{source_id}]",
                f"Документ: {source['document']}",
                f"Подразделение: {source['department']}",
                f"Раздел: {source['section']}",
                f"Пункт: {source['point']}",
                f"Тип контекста: {context_type}"
            ]

            if result.get("parent_context"):
                block.append(
                    "Родительский контекст: "
                    + result["parent_context"]
                )

            block.append(
                "Текст: " + source["text"]
            )

            blocks.append(
                "\n".join(block)
            )

    return {
        "context": "\n\n".join(blocks),
        "sources": sources
    }
