import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from time import sleep
from typing import Annotated

from pydantic import BaseModel, ConfigDict, HttpUrl, StringConstraints, TypeAdapter

from app.regulations import SUPPORTED_SUFFIXES, DocumentReadError, read_fragments
from app.services import RagServices

DEFAULT_DOCS = Path(__file__).resolve().parents[1] / "docs"
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: NonEmptyText | None = None
    title: NonEmptyText | None = None
    source_url: HttpUrl | None = None
    departments: tuple[NonEmptyText, ...] = ()


def discover(path: Path) -> list[tuple[Path, DocumentMetadata]]:
    if not path.exists():
        raise DocumentReadError("Путь к документам не существует.")
    if path.is_dir():
        root = path
        files = sorted(file for file in root.rglob("*") if file.is_file())
    else:
        root = DEFAULT_DOCS if path.is_relative_to(DEFAULT_DOCS) else path.parent
        files = [path]

    catalog_path = root / "catalog.json"
    catalog = {}
    if catalog_path.is_file():
        catalog = TypeAdapter(dict[str, DocumentMetadata]).validate_json(
            catalog_path.read_text(encoding="utf-8-sig")
        )
        ids = [entry.document_id or f"file:{name}" for name, entry in catalog.items()]
        if len(set(ids)) < len(ids):
            raise DocumentReadError("В catalog.json повторяются идентификаторы документов.")

    documents = []
    seen_ids = set()
    for file in files:
        if file.suffix.lower() not in SUPPORTED_SUFFIXES or file.name.startswith("~$") or file.is_symlink():
            continue
        relative_path = file.relative_to(root).as_posix()
        metadata = catalog.get(relative_path) or DocumentMetadata()
        document_id = metadata.document_id or f"file:{relative_path}"
        if document_id in seen_ids:
            raise DocumentReadError(f"Повторяется идентификатор документа: {document_id}")
        seen_ids.add(document_id)
        documents.append((file, metadata.model_copy(update={"document_id": document_id})))
    return documents


def sync(path: Path, services: RagServices | None, *, quiet_unchanged: bool = False) -> int:
    try:
        documents = discover(path)
        if not documents:
            raise DocumentReadError("Не найдено файлов DOCX или PDF.")
    except (OSError, ValueError) as error:
        print(f"Импорт: {error}", file=sys.stderr, flush=True)
        return 1

    updated = unchanged = failed = 0
    for file, metadata in documents:
        try:
            before = file.stat()
            fragments = read_fragments(file)
            after = file.stat()
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                raise DocumentReadError("Файл изменился во время чтения. Повтори импорт.")
            fragments = [
                replace(
                    fragment,
                    document=metadata.title or fragment.document,
                    document_id=metadata.document_id,
                    source_url=str(metadata.source_url) if metadata.source_url else None,
                    departments=metadata.departments,
                )
                for fragment in fragments
            ]
            if services is None or services.index_document(fragments):
                updated += 1
                print(f"{file.name}: {len(fragments)} фрагментов", flush=True)
            else:
                unchanged += 1
        except Exception as error:
            # One unreadable or temporarily locked file should not stop the library scan.
            failed += 1
            print(f"{file.name}: {error}", file=sys.stderr, flush=True)
    if updated or failed or not quiet_unchanged:
        action = "Разобрано" if services is None else "Обновлено"
        print(f"{action}: {updated}. Без изменений: {unchanged}. Ошибок: {failed}.", flush=True)
    return int(failed > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Импорт регламентов DOCX и PDF в Qdrant")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DOCS, help="Файл или папка (по умолчанию docs)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Проверить извлечение текста без Ollama и Qdrant")
    mode.add_argument("--watch", nargs="?", const=10.0, type=float, metavar="SECONDS",
                      help="Проверять изменения по таймеру (по умолчанию каждые 10 секунд)")
    args = parser.parse_args()
    path = args.path.resolve()
    if args.watch is not None and (not math.isfinite(args.watch) or args.watch < 1):
        parser.error("Интервал проверки должен быть конечным числом не меньше 1 секунды.")
    services = None if args.dry_run else RagServices()
    if args.watch is None:
        return sync(path, services)

    print(f"Слежение за {path}. Для остановки нажми Ctrl+C.", flush=True)
    try:
        while True:
            sync(path, services, quiet_unchanged=True)
            sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
