import json
from pathlib import Path

from retrieval.vector_store import (
    index_chunks,
    get_client
)


CHUNKS_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "processed"
    / "chunks_v2.json"
)


def main():
    with open(
        CHUNKS_PATH,
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    print("Загружено чанков:", len(chunks))

    try:
        index_chunks(chunks)
    finally:
        get_client().close()


if __name__ == "__main__":
    main()