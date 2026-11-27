
from functools import lru_cache

from fastembed import SparseTextEmbedding
from qdrant_client.models import SparseVector

from retrieval.glossary import expand_text


MODEL_NAME = "Qdrant/bm25"


@lru_cache(maxsize=1)
def get_sparse_model():
    return SparseTextEmbedding(
        model_name=MODEL_NAME,
        language="russian"
    )


def to_sparse_vector(vector):
    return SparseVector(
        indices=vector.indices.tolist(),
        values=vector.values.tolist()
    )


def embed_sparse_documents(texts):
    model = get_sparse_model()

    prepared = [
        expand_text(text)
        for text in texts
    ]

    return [
        to_sparse_vector(vector)
        for vector in model.embed(prepared)
    ]


def embed_sparse_query(query, prepared=False):
    model = get_sparse_model()

    if not prepared:
        query = expand_text(query)

    vector = next(
        model.query_embed(query)
    )

    return to_sparse_vector(vector)
