
from retrieval.query_preparation import (
    PreparedQuery,
    prepare_query
)

from retrieval.search import hybrid_search
from retrieval.reranker import rerank
from retrieval.relevance import assess_relevance


DEPARTMENTS = (
    "ДБРЦТ",
    "Дирекция ИБ",
    "Техническая дирекция"
)

CANDIDATES_PER_DEPARTMENT = 10
RESULTS_PER_DEPARTMENT = 5


def search_by_departments(
    query,
    departments=None,
    limit_per_department=RESULTS_PER_DEPARTMENT
):
    if not isinstance(query, PreparedQuery):
        query = prepare_query(query)

    if departments is None:
        departments = DEPARTMENTS

    candidates = []

    for department in departments:
        results = hybrid_search(
            query=query,
            limit=max(
                CANDIDATES_PER_DEPARTMENT,
                limit_per_department
            ),
            department=department
        )

        candidates.extend(results)

    unique_candidates = list({
        item["id"]: item
        for item in candidates
    }.values())

    ranked = rerank(
        query=query.expanded,
        results=unique_candidates,
        limit=len(unique_candidates),
        prepared=True
    )

    output = {}

    for department in departments:
        department_results = [
            item
            for item in ranked
            if item["department"] == department
        ][:limit_per_department]

        output[department] = assess_relevance(
            department_results
        )

    return output
