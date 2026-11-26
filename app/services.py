import json
import os
import re
from dataclasses import asdict
from hashlib import sha256
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

from app.glossary import expand_for_bm25
from app.ranking import rerank, sparse_vectors
from app.regulations import Fragment

SearchMode = Literal["dense", "hybrid", "hybrid_rerank"]
POINT_REFERENCE = re.compile(r"\b(?:п\.|пункт(?:а|у|е|ом)?)\s*(\d+(?:\.\d+)+)(?![\d.])", re.IGNORECASE)


class ServiceError(RuntimeError):
    pass


def request_json(
    url: str, *, method: str = "GET", payload: dict | None = None, allow_missing: bool = False
) -> dict | None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 404 and allow_missing:
            return None
        raise ServiceError(f"{url}: HTTP {error.code}") from error
    except (URLError, OSError, ValueError) as error:
        raise ServiceError(f"Нет корректного ответа от {url}") from error
    if not isinstance(result, dict):
        raise ServiceError(f"{url}: ожидался JSON-объект")
    return result


class RagServices:
    def __init__(self) -> None:
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.embedding_model = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
        collection = os.getenv("QDRANT_COLLECTION", "corporate_regulations_hybrid_v2")
        qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
        self.collection_url = f"{qdrant_url}/collections/{quote(collection, safe='')}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        result = request_json(
            f"{self.ollama_url}/api/embed",
            method="POST",
            payload={"model": self.embedding_model, "input": texts, "truncate": False},
        )
        vectors = result.get("embeddings")
        if (
            not isinstance(vectors, list)
            or len(vectors) != len(texts)
            or not all(isinstance(vector, list) and vector for vector in vectors)
        ):
            raise ServiceError("Ollama вернула некорректные эмбеддинги")
        return vectors

    def ensure_collection(self, size: int) -> None:
        current = request_json(self.collection_url, allow_missing=True)
        if current is None:
            request_json(
                self.collection_url,
                method="PUT",
                payload={
                    "vectors": {"dense": {"size": size, "distance": "Cosine"}},
                    "sparse_vectors": {"bm25": {"modifier": "idf"}},
                },
            )
            return
        params = current["result"]["config"]["params"]
        dense = params["vectors"].get("dense", {})
        bm25 = (params.get("sparse_vectors") or {}).get("bm25", {})
        if dense.get("size") != size or dense.get("distance") != "Cosine" or bm25.get("modifier") != "idf":
            raise ServiceError("Коллекция несовместима с гибридным индексом. Укажи новое имя QDRANT_COLLECTION.")

    def index_document(self, fragments: list[Fragment]) -> None:
        search_texts = [fragment.search_text() for fragment in fragments]
        lexical_texts = [expand_for_bm25(text) for text in search_texts]
        revision = sha256("\n\0\n".join(lexical_texts).encode("utf-8")).hexdigest()
        vectors = []
        for start in range(0, len(search_texts), 16):
            vectors.extend(self.embed(search_texts[start : start + 16]))
        try:
            lexical_vectors = sparse_vectors(lexical_texts)
        except Exception as error:
            raise ServiceError(f"Не удалось построить лексические векторы BM25: {error}") from error
        self.ensure_collection(len(vectors[0]))
        document = fragments[0].document
        points = [
            {
                "id": str(uuid5(NAMESPACE_URL, f"regulations/{self.embedding_model}/{document}/{number}")),
                "vector": {"dense": vector, **({"bm25": lexical} if lexical["indices"] else {})},
                "payload": {
                    **asdict(fragment),
                    "revision": revision,
                    "embedding_model": self.embedding_model,
                },
            }
            for number, (fragment, vector, lexical) in enumerate(
                zip(fragments, vectors, lexical_vectors, strict=True)
            )
        ]
        request_json(
            f"{self.collection_url}/points?wait=true", method="PUT", payload={"points": points}
        )
        request_json(
            f"{self.collection_url}/points/delete?wait=true",
            method="POST",
            payload={
                "filter": {
                    "must": [
                        {"key": "document", "match": {"value": document}},
                        {"key": "embedding_model", "match": {"value": self.embedding_model}},
                    ],
                    "must_not": [{"key": "revision", "match": {"value": revision}}],
                }
            },
        )

    def search(self, question: str, *, limit: int = 5, mode: SearchMode = "dense") -> list[dict]:
        collection = request_json(self.collection_url, allow_missing=True)
        if collection is None:
            raise ServiceError("Коллекция Qdrant ещё не создана. Сначала запусти импорт.")
        params = collection["result"]["config"]["params"]
        has_named_dense = "dense" in params["vectors"]
        if mode != "dense" and not (has_named_dense and "bm25" in (params.get("sparse_vectors") or {})):
            raise ServiceError("В коллекции нет гибридного индекса. Выбери новую коллекцию и запусти импорт.")

        conditions = [{"key": "embedding_model", "match": {"value": self.embedding_model}}]
        dense_query = {"query": self.embed([question])[0]}
        if has_named_dense:
            dense_query["using"] = "dense"
        pool = max(limit, 15) if mode == "hybrid_rerank" else limit
        lexical = None
        if mode != "dense":
            try:
                lexical = sparse_vectors([expand_for_bm25(question)], query=True)[0]
            except Exception as error:
                raise ServiceError(f"Не удалось вычислить BM25 для вопроса: {error}") from error

        def query_points(required: list[dict]) -> list[dict]:
            filters = {"must": required}
            query = {**dense_query, "filter": filters, "limit": pool}
            if lexical and lexical["indices"]:
                prefetch_limit = max(pool, 20)
                query = {
                    "prefetch": [
                        {**dense_query, "filter": filters, "limit": prefetch_limit},
                        {"query": lexical, "using": "bm25", "filter": filters, "limit": prefetch_limit},
                    ],
                    "query": {"fusion": "rrf"},
                    "filter": filters,
                    "limit": pool,
                }
            query["with_payload"] = ["document", "section", "point", "text"]
            result = request_json(f"{self.collection_url}/points/query", method="POST", payload=query)
            return [
                {**point["payload"], "score": point["score"]}
                for point in result["result"]["points"]
            ]

        references = set(POINT_REFERENCE.findall(question)) if mode != "dense" else set()
        hits = []
        if len(references) == 1:
            conditions_for_point = [*conditions, {"key": "point", "match": {"value": references.pop()}}]
            hits = query_points(conditions_for_point)
        if not hits:
            hits = query_points(conditions)
        if mode == "hybrid_rerank":
            try:
                hits = rerank(question, hits)
            except Exception as error:
                raise ServiceError(f"Не удалось пересортировать результаты: {error}") from error
        return hits[:limit]
