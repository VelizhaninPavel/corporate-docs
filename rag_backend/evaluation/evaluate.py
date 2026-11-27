
import json

from pathlib import Path
from time import perf_counter
from statistics import mean

from retrieval.search import search
from retrieval.query_preparation import prepare_query
from retrieval.embeddings import get_model
from retrieval.sparse import get_sparse_model
from retrieval.reranker import get_reranker
from retrieval.vector_store import get_client


GOLD_PATH = Path(__file__).parent / "gold.json"

MODES = [
    "dense",
    "sparse",
    "hybrid",
    "reranked"
]

TOP_K = 5


def get_expected_keys(expected):
    return {
        (item["document_id"], item["point"])
        for item in expected
    }


def get_result_keys(result):
    points = result.get("included_points") or [
        result.get("point")
    ]

    return {
        (result["document_id"], point)
        for point in points
    }


def calculate_metrics(results, expected):
    expected_keys = get_expected_keys(expected)

    if not expected_keys:
        return None

    found = set()
    reciprocal_rank = 0.0

    for rank, result in enumerate(results, 1):
        matched = (
            get_result_keys(result)
            & expected_keys
        )

        found.update(matched)

        if matched and reciprocal_rank == 0:
            reciprocal_rank = 1 / rank

    return {
        "hit": int(bool(found)),
        "recall": len(found) / len(expected_keys),
        "rr": reciprocal_rank
    }


def main():
    with open(GOLD_PATH, encoding="utf-8") as file:
        questions = json.load(file)

    print("Загрузка моделей...")

    get_model()
    get_sparse_model()
    get_reranker()
    get_client()

    statistics = {
        mode: []
        for mode in MODES
    }

    no_answer_scores = []

    for item in questions:
        question = item["question"]

        print("\n" + "=" * 70)
        print("Вопрос:", question)

        start = perf_counter()
        prepared = prepare_query(question)
        preparation_time = perf_counter() - start

        for mode in MODES:
            start = perf_counter()

            results = search(
                query=prepared,
                mode=mode,
                limit=TOP_K,
                department=item.get("department")
            )

            elapsed = perf_counter() - start

            metrics = calculate_metrics(
                results,
                item["expected"]
            )

            print(f"\n{mode.upper()}")
            print(f"Поиск: {elapsed:.3f} сек.")

            if metrics is not None:
                metrics["latency"] = elapsed

                statistics[mode].append(metrics)

                print("Hit@5:", metrics["hit"])
                print("Recall@5:", metrics["recall"])
                print("RR@5:", metrics["rr"])

            if mode == "reranked":
                max_score = max(
                    (
                        result["rerank_score"]
                        for result in results
                    ),
                    default=0.0
                )

                print(
                    "Max rerank score:",
                    round(max_score, 6)
                )

                if not item["expected"]:
                    no_answer_scores.append({
                        "question": question,
                        "max_score": max_score
                    })

        print(
            "\nПодготовка запроса:",
            round(preparation_time, 3),
            "сек."
        )

    print("\n" + "=" * 70)
    print("ИТОГОВЫЕ МЕТРИКИ")
    print("=" * 70)

    for mode, values in statistics.items():
        if not values:
            continue

        print(f"\n{mode.upper()}")

        print(
            "Hit@5:",
            round(mean(x["hit"] for x in values), 4)
        )

        print(
            "Recall@5:",
            round(mean(x["recall"] for x in values), 4)
        )

        print(
            "MRR@5:",
            round(mean(x["rr"] for x in values), 4)
        )

        print(
            "Среднее время поиска:",
            round(
                mean(x["latency"] for x in values),
                3
            ),
            "сек."
        )

    print("\nВОПРОСЫ БЕЗ ОТВЕТА")

    for item in no_answer_scores:
        print(
            item["question"],
            "|",
            round(item["max_score"], 6)
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        get_client().close()
