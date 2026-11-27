
from retrieval.search import adaptive_search


def main():
    while True:
        query = input("\nВопрос: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        response = adaptive_search(query)

        print("Статус:", response["status"])
        print("Расширенный поиск:",
              response["extended_search"])
        print("Обработано кандидатов:",
              response["processed_candidates"])
        print("Максимальная релевантность:",
              response["max_score"])
        print("Время:",
              round(response["elapsed"], 3))

        for item in response["results"]:
            print("\nДокумент:", item["title"])
            print("Подразделение:", item["department"])
            print("Пункт:", item["point"])
            print("Rerank:", item["rerank_score"])
            print("Текст:", item["text"])
            print("-" * 60)


if __name__ == "__main__":
    main()
