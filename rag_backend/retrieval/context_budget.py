
from collections import defaultdict

from retrieval.context import build_context

from retrieval.token_counter import (
    count_tokens,
    DEFAULT_CONTEXT_BUDGET
)

from retrieval.relevance import MIN_RELEVANCE


def prioritize_results(results):
    groups = defaultdict(list)

    ranked = sorted(
        results,
        key=lambda item: item.get(
            "rerank_score", 0
        ),
        reverse=True
    )

    for item in ranked:
        groups[item["department"]].append(item)

    primary = []
    secondary = []
    remaining = []

    for items in groups.values():

        if items[0].get(
            "rerank_score", 0
        ) >= MIN_RELEVANCE:

            primary.append(items[0])
            other_items = items[1:]

        else:
            other_items = items

        for item in other_items:
            if item.get(
                "rerank_score", 0
            ) >= MIN_RELEVANCE:
                secondary.append(item)
            else:
                remaining.append(item)

    secondary.sort(
        key=lambda item: item.get(
            "rerank_score", 0
        ),
        reverse=True
    )

    return primary, secondary, remaining


def fit_context(
    main_results,
    neighbors=None,
    token_budget=DEFAULT_CONTEXT_BUDGET
):
    if token_budget <= 0:
        raise ValueError(
            "Токеновый бюджет должен быть положительным"
        )

    neighbors = neighbors or []

    primary, secondary, remaining = (
        prioritize_results(main_results)
    )

    selected_main = []
    selected_neighbors = []
    selected_ids = set()

    def try_add(item, context_type):
        if item["id"] in selected_ids:
            return

        if context_type == "neighbor":
            if item.get("related_to") not in selected_ids:
                return

            candidate_main = selected_main
            candidate_neighbors = (
                selected_neighbors + [item]
            )

        else:
            candidate_main = selected_main + [item]
            candidate_neighbors = selected_neighbors

        candidate = build_context(
            candidate_main,
            candidate_neighbors
        )

        tokens = count_tokens(
            candidate["context"]
        )

        if tokens > token_budget:
            return

        if context_type == "neighbor":
            selected_neighbors.append(item)
        else:
            selected_main.append(item)

        selected_ids.add(item["id"])

    for item in primary:
        try_add(item, "retrieved")

    for item in secondary:
        try_add(item, "retrieved")

    for item in neighbors:
        try_add(item, "neighbor")

    for item in remaining:
        try_add(item, "retrieved")

    result = build_context(
        selected_main,
        selected_neighbors
    )

    all_ids = {
        item["id"]
        for item in main_results + neighbors
    }

    omitted = len(
        all_ids - selected_ids
    )

    result["context_tokens"] = count_tokens(
        result["context"]
    )

    result["context_token_budget"] = token_budget
    result["omitted_sources_count"] = omitted
    result["context_truncated"] = omitted > 0

    result["included_departments"] = list(
        dict.fromkeys(
            item["department"]
            for item in selected_main
        )
    )

    result["omitted_primary_departments"] = [
        item["department"]
        for item in primary
        if item["id"] not in selected_ids
    ]

    return result
