
from retrieval.rag import retrieve
from retrieval.department_search import DEPARTMENTS


def main():
    while True:
        query = input("\nВведите вопрос: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = retrieve(
            query=query,
            allowed_departments=DEPARTMENTS
        )

        print("\nСтатус:", result["status"])
        print("Max score:", result["max_score"])

        print(
            "Время:",
            round(result["elapsed"], 3),
            "сек."
        )

        print("\nПодразделения:")

        for name, info in result["departments"].items():
            print(
                name,
                "|",
                info["status"],
                "|",
                round(info["max_score"], 4)
            )

        print(
            "\nКоличество источников:",
            len(result["sources"])
        )

        print(
            "Токенов в контексте:",
            result["context_tokens"]
        )

        print(
            "Токеновый бюджет:",
            result["context_token_budget"]
        )

        print(
            "Исключено источников:",
            result["omitted_sources_count"]
        )

        print(
            "Контекст ограничен:",
            result["context_truncated"]
        )

        print(
            "Подразделения в контексте:",
            result["included_departments"]
        )

        print(
            "Не поместились основные источники:",
            result["omitted_primary_departments"]
        )

        assert (
            result["context_tokens"]
            <= result["context_token_budget"]
        )        

        print("\nКОНТЕКСТ ДЛЯ LLM")
        print("=" * 70)

        print(result["context"])


if __name__ == "__main__":
    main()
