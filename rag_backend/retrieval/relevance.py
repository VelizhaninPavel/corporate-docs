
MIN_RELEVANCE = 0.01
HIGH_RELEVANCE = 0.5


def assess_relevance(results):
    max_score = max(
        (item["rerank_score"] for item in results),
        default=0.0
    )

    if max_score < MIN_RELEVANCE:
        status = "no_context"

    elif max_score < HIGH_RELEVANCE:
        status = "uncertain_context"

    else:
        status = "potential_context"

    return {
        "status": status,
        "max_score": max_score,
        "results": results
    }
