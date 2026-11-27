
import json

from pathlib import Path

from retrieval.chunk_optimizer import optimize_chunks
from retrieval.token_splitter import split_long_chunks


BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR / "data/processed/chunks.json"
)

OUTPUT_PATH = (
    BASE_DIR / "data/processed/chunks_v2.json"
)


def main():
    with open(INPUT_PATH, encoding="utf-8") as file:
        original = json.load(file)

    optimized = optimize_chunks(original)

    final = split_long_chunks(optimized)

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            final,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("Исходных чанков:", len(original))

    print(
        "После структурной оптимизации:",
        len(optimized)
    )

    print(
        "После разделения длинных чанков:",
        len(final)
    )

    print(
        "Объединённых перечислений:",
        sum(
            len(chunk.get("included_points", [])) > 1
            for chunk in optimized
        )
    )

    print(
        "Частей длинных чанков:",
        sum(
            "part" in chunk
            for chunk in final
        )
    )

    print("Результат сохранён:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
