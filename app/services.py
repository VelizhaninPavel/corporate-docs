import json
import os
import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

from py_rust_stemmers import SnowballStemmer

from app.glossary import expand_for_bm25
from app.ranking import rerank, sparse_vectors
from app.regulations import Fragment

POINT_REFERENCE = re.compile(r"\b(?:п\.|пункт(?:а|у|е|ом)?)\s*(\d+(?:\.\d+)+)(?!\d|\.\d)", re.IGNORECASE)
POINT_LOOKUP = re.compile(
    r"^(?:\s*|(?:что\s+(?:сказано|написано|указано)\s+в|покажи|найди|процитируй|приведи|текст)\s+)$",
    re.IGNORECASE,
)
COMPARISON = re.compile(r"\b(?:сравни\w*|сопостав\w*|отлич\w*|разница)\b", re.IGNORECASE)
COMPARISON_SEPARATOR = re.compile(r"\s+(?:с|со|против|и)\s+", re.IGNORECASE)
QUESTION_SEPARATOR = re.compile(
    r"[,;]?\s+(?:и|а)\s+(?=(?:кто|что|как|когда|где|какой|какие|сколько)\b)", re.IGNORECASE
)
PAYLOAD_FIELDS = ["document", "section", "point", "text", "document_id", "page", "source_url", "departments"]
STEMMER = SnowballStemmer("russian")
GENERIC_SCOPE_WORDS = {
    STEMMER.stem_word(word)
    for word in ("регламент", "документ", "дирекция", "департамент", "подразделение", "деятельность",
                 "проект", "порядок", "правила", "пункт", "применимые", "текст", "сказано", "написано",
                 "покажи", "найди", "официальный", "процитируй", "приведи", "docx", "pdf")
}


@dataclass
class SearchContext:
    hits: list[dict]
    point_lookup: bool = False
    ambiguous_point: str | None = None
    document_options: list[str] = field(default_factory=list)
    comparison: bool = False
    explicit_points_missing: bool = False
    comparison_documents: set[str] = field(default_factory=set)
    requested_points: set[tuple[str, str]] = field(default_factory=set)


def scope_terms(text: str) -> set[str]:
    words = re.findall(r"[^\W\d_]{3,}", text.casefold().replace("ё", "е"))
    return {STEMMER.stem_word(word) for word in words} - GENERIC_SCOPE_WORDS


def scope_score(hit: dict, terms: set[str]) -> int:
    names = scope_terms(" ".join([hit["document"], *(hit.get("departments") or [])]))
    return sum(
        any(name == term or (len(name) == 3 and term.startswith(name)) for name in names)
        for term in terms
    )


def document_key(hit: dict) -> str:
    return hit.get("document_id") or hit["document"]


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
        collection = os.getenv("QDRANT_COLLECTION", "corporate_regulations_hybrid_v3")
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

    def index_document(self, fragments: list[Fragment]) -> bool:
        document_id = fragments[0].document_id or f"file:{fragments[0].document}"
        search_texts = [fragment.search_text() for fragment in fragments]
        lexical_texts = [expand_for_bm25(text) for text in search_texts]
        revision_data = json.dumps(
            {"fragments": [asdict(fragment) for fragment in fragments], "lexical": lexical_texts},
            ensure_ascii=False,
            sort_keys=True,
        )
        revision = sha256(revision_data.encode("utf-8")).hexdigest()
        document_filter = [
            {"key": "document_id", "match": {"value": document_id}},
            {"key": "embedding_model", "match": {"value": self.embedding_model}},
        ]
        old_revision_filter = {
            "must": document_filter,
            "must_not": [{"key": "revision", "match": {"value": revision}}],
        }
        current = self.count_points({
            "must": [*document_filter, {"key": "revision", "match": {"value": revision}}],
        })
        if current == len(fragments):
            if self.count_points(old_revision_filter):
                self.delete_points(old_revision_filter)
            return False

        vectors = []
        for start in range(0, len(search_texts), 16):
            vectors.extend(self.embed(search_texts[start : start + 16]))
        try:
            lexical_vectors = sparse_vectors(lexical_texts)
        except Exception as error:
            raise ServiceError(f"Не удалось построить лексические векторы BM25: {error}") from error
        self.ensure_collection(len(vectors[0]))
        points = [
            {
                "id": str(uuid5(NAMESPACE_URL, f"regulations/{self.embedding_model}/{document_id}/{number}")),
                "vector": {"dense": vector, **({"bm25": lexical} if lexical["indices"] else {})},
                "payload": {
                    **asdict(fragment),
                    "document_id": document_id,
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
        self.delete_points(old_revision_filter)
        return True

    def count_points(self, filters: dict) -> int | None:
        result = request_json(
            f"{self.collection_url}/points/count", method="POST",
            payload={"filter": filters, "exact": True}, allow_missing=True,
        )
        return None if result is None else result["result"]["count"]

    def delete_points(self, filters: dict) -> None:
        request_json(
            f"{self.collection_url}/points/delete?wait=true",
            method="POST",
            payload={"filter": filters},
        )

    def check_search_collection(self) -> None:
        collection = request_json(self.collection_url, allow_missing=True)
        if collection is None:
            raise ServiceError("Коллекция Qdrant ещё не создана. Сначала запусти импорт.")
        params = collection["result"]["config"]["params"]
        if "dense" not in params["vectors"] or "bm25" not in (params.get("sparse_vectors") or {}):
            raise ServiceError("В коллекции нет гибридного индекса. Выбери новую коллекцию и запусти импорт.")

    def search(self, question: str, *, limit: int = 5) -> list[dict]:
        return self.search_context(question, limit=limit).hits

    def search_context(
        self,
        question: str,
        *,
        limit: int = 5,
        details: tuple[str, ...] = (),
        point_documents: dict[str, str] | None = None,
        department_hint: str | None = None,
    ) -> SearchContext:
        self.check_search_collection()
        conditions = [{"key": "embedding_model", "match": {"value": self.embedding_model}}]
        references = list(POINT_REFERENCE.finditer(question))
        comparison = bool(COMPARISON.search(question))
        if not references:
            search_question = "\n".join((question, *details))
            hits = self.hybrid_search(search_question, conditions, max(limit, 15) if department_hint else limit)
            if department_hint:
                terms = scope_terms(department_hint)
                scores = [scope_score(hit, terms) for hit in hits]
                best = max(scores, default=0)
                if best:
                    hits = [hit for hit, score in zip(hits, scores) if score == best]
            return SearchContext(hits[:limit], comparison=comparison)

        lookup = (
            len(references) == 1
            and not comparison
            and bool(POINT_LOOKUP.fullmatch(question[:references[0].start()]))
            and not re.search(r"[,;:]|\b(?:и|или)\b", question[references[0].end():], re.IGNORECASE)
        )
        exact_hits = []
        continuation_hits = []
        missing = False
        supplement = ""
        for index, reference in enumerate(references):
            end = references[index + 1].start() if index + 1 < len(references) else len(question)
            suffix = question[reference.end():end]
            if len(references) == 1:
                separator = (COMPARISON_SEPARATOR if comparison else QUESTION_SEPARATOR).search(suffix)
                if separator:
                    supplement = suffix[separator.end():].strip()
                    suffix = suffix[:separator.start()]
            hits = self.find_point(reference[1], conditions)
            terms = scope_terms(suffix)
            scores = [scope_score(hit, terms) for hit in hits]
            if not any(scores) and index == 0 and not lookup:
                scores = [scope_score(hit, scope_terms(question[:reference.start()])) for hit in hits]
            best = max(scores, default=0)
            if best:
                hits = [hit for hit, score in zip(hits, scores) if score == best]
            elif point_documents and reference[1] in point_documents:
                hits = [hit for hit in hits if hit["document"] == point_documents[reference[1]]]
                best = int(bool(hits))
            documents = {document_key(hit): hit["document"] for hit in hits}
            if len(documents) > 1:
                return SearchContext(
                    hits[:limit], ambiguous_point=reference[1], document_options=sorted(documents.values()),
                )
            if not hits or ((lookup or comparison) and terms and not best):
                missing = True
                continue
            exact_hits.append(hits[0])
            continuation_hits.extend(hits[1:])

        if lookup:
            return SearchContext(
                (exact_hits + continuation_hits)[:limit], point_lookup=True, explicit_points_missing=missing,
            )

        if missing:
            return SearchContext(exact_hits[:limit], comparison=comparison, explicit_points_missing=True)
        search_question = "\n".join((supplement or question, *details))
        related = self.hybrid_search(search_question, conditions, max(limit, 15) if supplement else limit)
        comparison_documents = set()
        if comparison and supplement:
            terms = scope_terms(supplement)
            scores = [scope_score(hit, terms) for hit in related]
            best = max(scores, default=0)
            if best:
                related = [hit for hit, score in zip(related, scores) if score == best]
                comparison_documents = {document_key(hit) for hit in related}
        unique = {hit["fragment_id"]: hit for hit in exact_hits}
        for hit in related:
            unique.setdefault(hit["fragment_id"], hit)
        for hit in continuation_hits:
            unique.setdefault(hit["fragment_id"], hit)
        return SearchContext(
            list(unique.values())[:limit], comparison=comparison, comparison_documents=comparison_documents,
            requested_points={(document_key(hit), hit["point"]) for hit in exact_hits},
        )

    def find_point(self, number: str, conditions: list[dict]) -> list[dict]:
        filters = {"must": [*conditions, {"key": "point", "match": {"value": number}}]}
        payload = {"filter": filters, "limit": 128, "with_payload": PAYLOAD_FIELDS, "with_vector": False}
        hits = []
        while True:
            result = request_json(f"{self.collection_url}/points/scroll", method="POST", payload=payload)
            data = result["result"]
            hits.extend(
                {**point["payload"], "fragment_id": point["id"], "requested_point": True,
                 "score": 0.0, "rerank_score": 0.0}
                for point in data["points"]
            )
            offset = data.get("next_page_offset")
            if offset is None:
                return sorted(hits, key=lambda hit: not hit["text"].startswith(number))
            payload["offset"] = offset

    def hybrid_search(self, question: str, conditions: list[dict], limit: int) -> list[dict]:
        dense_query = {"query": self.embed([question])[0], "using": "dense"}
        pool = max(limit, 15)
        try:
            lexical = sparse_vectors([expand_for_bm25(question)], query=True)[0]
        except Exception as error:
            raise ServiceError(f"Не удалось вычислить BM25 для вопроса: {error}") from error

        def query_points(required: list[dict]) -> list[dict]:
            filters = {"must": required}
            query = {**dense_query, "filter": filters, "limit": pool}
            if lexical["indices"]:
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
            query["with_payload"] = PAYLOAD_FIELDS
            result = request_json(f"{self.collection_url}/points/query", method="POST", payload=query)
            return [
                {**point["payload"], "score": point["score"], "fragment_id": point["id"]}
                for point in result["result"]["points"]
            ]

        hits = query_points(conditions)
        try:
            return rerank(question, hits)[:limit]
        except Exception as error:
            raise ServiceError(f"Не удалось пересортировать результаты: {error}") from error
