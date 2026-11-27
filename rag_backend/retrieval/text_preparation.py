def prepare_search_text(chunk):
    parts = [
        chunk.get("title"),
        chunk.get("department"),
        chunk.get("section"),
        chunk.get("parent_context"),
        chunk.get("text")
    ]

    parts = [
        part.strip()
        for part in parts
        if part and part.strip()
    ]

    return "\n".join(
        dict.fromkeys(parts)
    )