
from time import perf_counter

from retrieval.query_preparation import prepare_query
from retrieval.search import adaptive_search

from retrieval.department_search import (
    search_by_departments,
    DEPARTMENTS
)

from retrieval.neighbors import expand_neighbors
from retrieval.context_budget import fit_context

from retrieval.token_counter import (
    DEFAULT_CONTEXT_BUDGET
)


def retrieve(
    query,
    allowed_departments,
    department=None,
    force_extended=False,
    include_neighbors=True,
    context_token_budget=DEFAULT_CONTEXT_BUDGET
):
    start = perf_counter()

    allowed = tuple(
        dict.fromkeys(allowed_departments)
    )

    if not allowed:
        raise PermissionError(
            "Нет доступных подразделений"
        )

    if not set(allowed).issubset(DEPARTMENTS):
        raise ValueError(
            "Неизвестное подразделение"
        )

    if department and department not in allowed:
        raise PermissionError(
            "Нет доступа к подразделению"
        )

    prepared = prepare_query(query)

    if department or len(allowed) == 1:
        selected = department or allowed[0]

        assessment = adaptive_search(
            query=prepared,
            department=selected,
            force_extended=force_extended
        )

        department_results = {
            selected: assessment
        }

    elif force_extended:
        department_results = {
            name: adaptive_search(
                query=prepared,
                department=name,
                force_extended=True
            )
            for name in allowed
        }

    else:
        department_results = (
            search_by_departments(
                query=prepared,
                departments=allowed
            )
        )

    main_results = []
    neighbors = []
    department_summary = {}

    for name, assessment in (
        department_results.items()
    ):
        results = assessment["results"]

        department_summary[name] = {
            "status": assessment["status"],
            "max_score": assessment["max_score"],
            "result_count": len(results)
        }

        main_results.extend(results)

        if (
            include_neighbors
            and assessment["status"] != "no_context"
        ):
            expanded = expand_neighbors(
                results,
                radius=1,
                anchor_limit=2,
                max_neighbors=4
            )

            neighbors.extend(
                expanded["neighbors"]
            )

    context_data = fit_context(
        main_results=main_results,
        neighbors=neighbors,
        token_budget=context_token_budget
    )

    max_score = max(
        (
            item["max_score"]
            for item in department_summary.values()
        ),
        default=0.0
    )

    statuses = [
        item["status"]
        for item in department_summary.values()
    ]

    if "potential_context" in statuses:
        status = "potential_context"

    elif "uncertain_context" in statuses:
        status = "uncertain_context"

    else:
        status = "no_context"

    return {
        "query": prepared.original,
        "expanded_query": prepared.expanded,
        "status": status,
        "max_score": max_score,
        "departments": department_summary,

        **context_data,

        "elapsed": perf_counter() - start
    }
