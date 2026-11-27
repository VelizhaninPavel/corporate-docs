import argparse
from pathlib import Path

from app.regulations import read_fragments
from app.services import RagServices, ServiceError


def main() -> None:
    parser = argparse.ArgumentParser(description="Импорт регламентов DOCX в Qdrant")
    parser.add_argument("path", type=Path, help="Файл DOCX или папка с регламентами")
    parser.add_argument("--dry-run", action="store_true", help="Проверить разбор без Ollama и Qdrant")
    args = parser.parse_args()
    path = args.path
    if path.is_dir():
        files = sorted(file for file in path.glob("*.docx") if not file.name.startswith("~$"))
    elif path.is_file() and path.suffix.lower() == ".docx":
        files = [path]
    else:
        files = []
    if not files:
        parser.error("Укажи существующий файл DOCX или папку с файлами DOCX.")

    services = RagServices()
    total = 0
    for file in files:
        fragments = read_fragments(file)
        if not fragments:
            parser.exit(1, f"Не удалось извлечь текст: {file.name}\n")
        if not args.dry_run:
            try:
                services.index_document(fragments)
            except ServiceError as error:
                parser.exit(1, f"Импорт остановлен на {file.name}: {error}\n")
        total += len(fragments)
        print(f"{file.name}: {len(fragments)} фрагментов")
    action = "Проверено" if args.dry_run else "Загружено"
    print(f"{action} документов: {len(files)}, фрагментов: {total}")


if __name__ == "__main__":
    main()
