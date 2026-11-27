
import os
from pathlib import Path
from functools import lru_cache
from uuid import uuid5, NAMESPACE_URL
from retrieval.text_preparation import prepare_search_text
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from retrieval.embeddings import embed_documents
from retrieval.sparse import embed_sparse_documents


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "data" / "qdrant"

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "corporate_knowledge_v2"
)

DENSE_SIZE = 384


@lru_cache(maxsize=1)
def get_client():
    url = os.getenv("QDRANT_URL")

    if url:
        return QdrantClient(url=url)

    return QdrantClient(path=str(DB_PATH))


def get_point_id(chunk_id):
    return str(
        uuid5(NAMESPACE_URL, chunk_id)
    )


def create_collection():
    client = get_client()

    if client.collection_exists(COLLECTION_NAME):
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,

        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_SIZE,
                distance=models.Distance.COSINE
            )
        },

        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        }
    )

    print("Коллекция создана:", COLLECTION_NAME)

def index_chunks(chunks):
    client = get_client()

    create_collection()

    batch_size = 32

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        search_texts = [
            prepare_search_text(chunk)
            for chunk in batch
        ]

        dense_vectors = embed_documents(
            search_texts
        )

        sparse_vectors = embed_sparse_documents(
            search_texts
        )

        points = []

        for chunk, dense, sparse in zip(
            batch,
            dense_vectors,
            sparse_vectors
        ):
            point = models.PointStruct(
                id=get_point_id(
                    chunk["chunk_id"]
                ),

                vector={
                    "dense": dense,
                    "sparse": sparse
                },

                payload=dict(chunk)
            )

            points.append(point)

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        print(
            f"Обработано "
            f"{min(start + batch_size, len(chunks))}"
            f" из {len(chunks)}"
        )

    count = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    ).count

    print("Всего записей в базе:", count)
