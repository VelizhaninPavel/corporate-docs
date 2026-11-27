from functools import cache
from threading import Lock

from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastembed.sparse import SparseTextEmbedding


MODEL_LOCK = Lock()


@cache
def bm25() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name="Qdrant/bm25", language="russian")


@cache
def reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name="BAAI/bge-reranker-v2-m3-int8", threads=4)


def sparse_vectors(texts: list[str], *, query: bool = False) -> list[dict]:
    with MODEL_LOCK:
        encoder = bm25()
    vectors = encoder.query_embed(texts) if query else encoder.embed(texts)
    return [{"indices": vector.indices.tolist(), "values": vector.values.tolist()} for vector in vectors]


def rerank(question: str, candidates: list[dict]) -> list[dict]:
    if not candidates:
        return candidates
    texts = [
        "\n".join(part for part in (hit["document"], hit["section"], hit["text"]) if part)
        for hit in candidates
    ]
    with MODEL_LOCK:
        encoder = reranker()
    scores = encoder.rerank(question, texts, batch_size=8)
    ranked = [{**hit, "rerank_score": float(score)} for hit, score in zip(candidates, scores, strict=True)]
    return sorted(ranked, key=lambda hit: hit["rerank_score"], reverse=True)
