
import subprocess
import sys

from pathlib import Path
from time import perf_counter


BASE_DIR = Path(__file__).resolve().parent

STEPS = [
    ("Загрузка и чанкинг", "build_index.py"),
    ("Оптимизация чанков", "optimize_index.py"),
    ("Индексация в Qdrant", "index_documents.py")
]


def main():
    start = perf_counter()

    for number, (name, script) in enumerate(STEPS, 1):

        print("\n" + "=" * 60)
        print(f"ЭТАП {number}: {name}")
        print("=" * 60)

        subprocess.run(
            [
                sys.executable,
                str(BASE_DIR / script)
            ],
            cwd=BASE_DIR,
            check=True
        )

    print("\nБаза знаний успешно обработана.")

    print(
        "Общее время:",
        round(perf_counter() - start, 2),
        "сек."
    )


if __name__ == "__main__":
    main()
