
from functools import lru_cache

from sentence_transformers import CrossEncoder

from retrieval.glossary import expand_text
from retrieval.text_preparation import prepare_search_text


MODEL_NAME = "BAAI/bge-reranker-v2-m3"


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(
        MODEL_NAME,
        device="cpu",
        max_length=512
    )


def rerank(
    query,
    results,
    limit=5,
    prepared=False
):
    if not results:
        return []

    model = get_reranker()

    if not prepared:
        query = expand_text(query)

    pairs = [
        (
            query,
            prepare_search_text(result)
        )
        for result in results
    ]

    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False
    )

    ranked_results = []

    for result, score in zip(results, scores):
        item = dict(result)

        item["retrieval_score"] = result["score"]
        item["rerank_score"] = float(score)

        ranked_results.append(item)

    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked_results[:limit]
