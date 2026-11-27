
from time import perf_counter

from retrieval.search import search
from retrieval.vector_store import get_client


def print_results(results):
    if not results:
        print("Ничего не найдено.")
        return

    for i, result in enumerate(results, 1):
        print(f"\n{i}. Фрагмент")

        print(
            f"Score: {result['score']:.4f}"
        )

        if "rerank_score" in result:
            print(
                f"Rerank score: "
                f"{result['rerank_score']:.4f}"
            )

        print("Документ:", result.get("title"))
        print("Подразделение:", result.get("department"))
        print("Раздел:", result.get("section"))
        print("Пункт:", result.get("point"))
        print("Текст:", result.get("text"))

        print("-" * 70)


def main():
    while True:
        query = input("\nВведите вопрос: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        modes = [
            "dense",
            "sparse",
            "hybrid",
            "reranked"
        ]

        for mode in modes:
            print("\n" + "=" * 70)
            print("РЕЖИМ:", mode.upper())
            print("=" * 70)

            start = perf_counter()

            results = search(
                query=query,
                mode=mode,
                limit=5
            )

            elapsed = perf_counter() - start

            print(
                f"Время поиска: {elapsed:.3f} сек."
            )

            print_results(results)


if __name__ == "__main__":
    try:
        main()
    finally:
        get_client().close()
