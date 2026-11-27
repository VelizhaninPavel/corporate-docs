
from time import perf_counter

from retrieval.department_search import (
    search_by_departments
)


def main():
    while True:
        query = input("\nВопрос: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        start = perf_counter()

        results = search_by_departments(query)

        for department, assessment in results.items():
            print("\n" + "=" * 60)
            print("Подразделение:", department)
            print("Статус:", assessment["status"])
            print("Max score:", assessment["max_score"])

            for item in assessment["results"]:
                print("\nДокумент:", item["title"])
                print("Пункт:", item["point"])
                print("Rerank:", item["rerank_score"])
                print("Текст:", item["text"])

        print(
            "\nОбщее время:",
            round(perf_counter() - start, 3),
            "сек."
        )


if __name__ == "__main__":
    main()
