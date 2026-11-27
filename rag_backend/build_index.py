import json
from pathlib import Path

from retrieval.loader import load_documents
from retrieval.chunker import chunk_documents


documents = load_documents("data/documents")
chunks = chunk_documents(documents)

output = Path("data/processed/chunks.json")

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(output, "w", encoding="utf-8") as file:
    json.dump(
        chunks,
        file,
        ensure_ascii=False,
        indent=4
    )

print("Документов:", len(documents))
print("Чанков:", len(chunks))
print("Результат сохранён:", output)