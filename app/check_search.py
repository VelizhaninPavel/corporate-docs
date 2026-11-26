import argparse
from statistics import mean
from time import perf_counter
from typing import get_args

from app.services import RagServices, SearchMode, ServiceError


CASES = (
    (
        "Кто создаёт заявку на расчёт в CRM, когда нужно подготовить спецификацию?",
        "Организация проектной деятельности Тех дирекции.docx",
        "1.3",
    ),
    (
        "Кто должен согласовать официальное ТКП перед отправкой заказчику на пресейле?",
        "Пресейловая деятельность Дирекции ИБ.docx",
        "2.3",
    ),
    (
        "Какие сроки выдачи точной и бюджетной оценки на пресейле?",
        "Проектная деятельность ДБРЦТ.docx",
        "1.6",
    ),
    (
        "Что случится с карточкой проекта, если SS больше пяти рабочих дней не отвечает?",
        "Проектная деятельность Дирекции ИБ.docx",
        "2.3",
    ),
    (
        "Что будет с ЗНП, если забыли приложить квалификационную анкету?",
        "Проектная деятельность ДБРЦТ.docx",
        "1.1.1",
    ),
    (
        "Когда нужно запросить расчёт, чтобы успеть до подачи на конкурс?",
        "Организация проектной деятельности Тех дирекции.docx",
        "1.5",
    ),
    (
        "Какие направления проверяет TPS при валидации спецификации?",
        "Организация проектной деятельности Тех дирекции.docx",
        "1.4",
    ),
    (
        "Что делает TPS, если для РТЗ не хватает документов?",
        "Организация проектной деятельности Тех дирекции.docx",
        "2.6",
    ),
    (
        "Что делает TPS, если для расчёта трудозатрат не хватает документов?",
        "Организация проектной деятельности Тех дирекции.docx",
        "2.6",
    ),
)


def measure(services: RagServices, mode: SearchMode) -> None:
    print(f"\nРежим: {mode}", flush=True)
    services.search(CASES[0][0], mode=mode)  # Warm up instead of timing model initialization.
    ranks = []
    durations = []
    for question, document, point in CASES:
        started = perf_counter()
        hits = services.search(question, mode=mode)
        elapsed = perf_counter() - started
        rank = next(
            (rank for rank, hit in enumerate(hits, 1)
             if hit["document"] == document and hit["point"] == point),
            None,
        )
        ranks.append(rank)
        durations.append(elapsed)
        position = f"место {rank}" if rank is not None else "нет в топ-5"
        print(f"{question}\n  {document}, п. {point}: {position} ({elapsed:.2f} с)", flush=True)
        if rank is None:
            for hit in hits:
                print(f"    {hit['document']}, п. {hit['point'] or '—'}")
    print(
        f"Топ-1: {ranks.count(1)}/{len(CASES)}; "
        f"топ-5: {len(CASES) - ranks.count(None)}/{len(CASES)}; "
        f"среднее время: {mean(durations):.2f} с",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Сравнение режимов поиска на контрольных вопросах")
    modes = get_args(SearchMode)
    parser.add_argument("--mode", choices=(*modes, "all"), default="all")
    args = parser.parse_args()
    services = RagServices()
    try:
        for mode in modes if args.mode == "all" else (args.mode,):
            measure(services, mode)
    except ServiceError as error:
        print(f"Проверка остановлена: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
