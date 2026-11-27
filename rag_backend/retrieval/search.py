
from qdrant_client import models
from time import perf_counter
from retrieval.embeddings import embed_query
from retrieval.sparse import embed_sparse_query
from retrieval.query_preparation import (
    PreparedQuery,
    prepare_query
)
from retrieval.reranker import rerank
from retrieval.vector_store import (
    get_client,
    COLLECTION_NAME
)


PREFETCH_LIMIT = 30
RERANK_CANDIDATES = 10
EXTENDED_PREFETCH_LIMIT = 50
EXTENDED_RERANK_CANDIDATES = 20

FINAL_LIMIT = 5

from retrieval.relevance import (
    MIN_RELEVANCE,
    HIGH_RELEVANCE
)


def build_filter(department=None):
    if department is None:
        return None

    return models.Filter(
        must=[
            models.FieldCondition(
                key="department",
                match=models.MatchValue(
                    value=department
                )
            )
        ]
    )


def format_results(points):
    results = []

    for point in points:
        result = dict(point.payload or {})
        result["id"] = str(point.id)
        result["score"] = float(point.score)

        results.append(result)

    return results


def dense_search(
    query,
    limit=10,
    department=None
):
    client = get_client()

    vector = (
        query.dense
        if isinstance(query, PreparedQuery)
        else embed_query(query)
    )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        using="dense",
        query_filter=build_filter(department),
        limit=limit,
        with_payload=True
    )

    return format_results(response.points)


def sparse_search(
    query,
    limit=10,
    department=None
):
    client = get_client()

    vector = (
        query.sparse
        if isinstance(query, PreparedQuery)
        else embed_sparse_query(query)
    )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        using="sparse",
        query_filter=build_filter(department),
        limit=limit,
        with_payload=True
    )

    return format_results(response.points)


def hybrid_search(
    query,
    limit=15,
    candidate_limit=PREFETCH_LIMIT,
    department=None
):
    client = get_client()

    if not isinstance(query, PreparedQuery):
        query = prepare_query(query)

    search_filter = build_filter(department)

    candidate_limit = max(
        candidate_limit,
        limit
    )

    response = client.query_points(
        collection_name=COLLECTION_NAME,

        prefetch=[
            models.Prefetch(
                query=query.dense,
                using="dense",
                filter=search_filter,
                limit=candidate_limit
            ),

            models.Prefetch(
                query=query.sparse,
                using="sparse",
                filter=search_filter,
                limit=candidate_limit
            )
        ],

        query=models.FusionQuery(
            fusion=models.Fusion.RRF
        ),

        query_filter=search_filter,
        limit=limit,
        with_payload=True
    )

    return format_results(response.points)


def reranked_search(
    query,
    limit=FINAL_LIMIT,
    candidate_limit=RERANK_CANDIDATES,
    department=None
):
    if not isinstance(query, PreparedQuery):
        query = prepare_query(query)

    candidates = hybrid_search(
        query=query,
        limit=max(candidate_limit, limit),
        department=department
    )

    return rerank(
        query=query.expanded,
        results=candidates,
        limit=limit,
        prepared=True
    )


def search(
    query,
    mode="reranked",
    limit=FINAL_LIMIT,
    department=None
):
    if isinstance(query, str):
        query = query.strip()

        if not query:
            return []

    if mode == "dense":
        return dense_search(
            query, limit, department
        )

    if mode == "sparse":
        return sparse_search(
            query, limit, department
        )

    if mode == "hybrid":
        return hybrid_search(
            query,
            limit=limit,
            department=department
        )

    if mode == "reranked":
        return reranked_search(
            query,
            limit=limit,
            department=department
        )

    raise ValueError(
        f"Неизвестный режим поиска: {mode}"
    )


def adaptive_search(
    query,
    limit=FINAL_LIMIT,
    department=None,
    force_extended=False
):
    start = perf_counter()

    if not isinstance(query, PreparedQuery):
        query = prepare_query(query)

    initial_candidates = hybrid_search(
        query=query,
        limit=RERANK_CANDIDATES,
        candidate_limit=PREFETCH_LIMIT,
        department=department
    )

    ranked = rerank(
        query=query.expanded,
        results=initial_candidates,
        limit=len(initial_candidates),
        prepared=True
    )

    max_score = max(
        (item["rerank_score"] for item in ranked),
        default=0.0
    )

    extended = (
        force_extended
        or max_score < HIGH_RELEVANCE
    )

    if extended:
        extra_candidates = hybrid_search(
            query=query,
            limit=EXTENDED_RERANK_CANDIDATES,
            candidate_limit=EXTENDED_PREFETCH_LIMIT,
            department=department
        )

        processed_ids = {
            item["id"]
            for item in ranked
        }

        new_candidates = [
            item
            for item in extra_candidates
            if item["id"] not in processed_ids
        ]

        if new_candidates:
            extra_ranked = rerank(
                query=query.expanded,
                results=new_candidates,
                limit=len(new_candidates),
                prepared=True
            )

            ranked.extend(extra_ranked)

        ranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

    max_score = max(
        (item["rerank_score"] for item in ranked),
        default=0.0
    )

    if max_score < MIN_RELEVANCE:
        status = "no_context"
    elif max_score < HIGH_RELEVANCE:
        status = "uncertain_context"
    else:
        status = "potential_context"

    return {
        "query": query.original,
        "expanded_query": query.expanded,
        "department": department,
        "status": status,
        "max_score": max_score,
        "extended_search": extended,
        "processed_candidates": len(ranked),
        "results": ranked[:limit],
        "elapsed": perf_counter() - start
    }
