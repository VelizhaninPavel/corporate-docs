
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from retrieval.glossary import expand_text


MODEL_NAME = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def embed_documents(texts):
    model = get_model()

    prepared = [
        "passage: " + expand_text(text)
        for text in texts
    ]

    vectors = model.encode(
        prepared,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False
    )

    return vectors.tolist()


def embed_query(query, prepared=False):
    model = get_model()

    if not prepared:
        query = expand_text(query)

    vector = model.encode(
        "query: " + query,
        normalize_embeddings=True
    )

    return vector.tolist()
