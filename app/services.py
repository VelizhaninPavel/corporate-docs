import json
import os
import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import TypeVar
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5

from py_rust_stemmers import SnowballStemmer
from pydantic import BaseModel, ValidationError

from app.glossary import expand_for_bm25, expand_role_query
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
PAYLOAD_FIELDS = [
    "document", "section", "point", "text", "document_id", "page", "source_url", "departments", "scope_revision",
]
DEFAULT_CHAT_MODEL = "hf.co/yandex/YandexGPT-5-Lite-8B-instruct-GGUF:Q4_K_M"
ModelResponse = TypeVar("ModelResponse", bound=BaseModel)
NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?(?=\s|$)")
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
    words = re.findall(r"[^\W\d_]{2,}", text.casefold().replace("ё", "е"))
    short_stopwords = {"во", "до", "за", "из", "на", "не", "об", "от", "по", "со", "то", "ли", "же", "бы", "мы", "вы", "он"}
    words = [word for word in words if word not in short_stopwords]
    return {STEMMER.stem_word(word) for word in words} - GENERIC_SCOPE_WORDS


def scope_score(hit: dict, terms: set[str]) -> int:
    names = scope_terms(" ".join([hit["document"], *(hit.get("departments") or [])]))
    return sum(
        any(name == term or (len(name) == 3 and term.startswith(name)) for name in names)
        for term in terms
    )


def document_key(hit: dict) -> str:
    return hit.get("document_id") or hit["document"]


def belongs_to_number(hit: dict, number: str) -> bool:
    point = hit.get("point")
    if point and (point == number or point.startswith(f"{number}.")):
        return True
    section = NUMBERED_HEADING.match(hit.get("section") or "")
    return bool(section and (section[1] == number or section[1].startswith(f"{number}.")))


def number_order(value: str | None) -> tuple[int, ...]:
    match = NUMBERED_HEADING.match(value or "")
    return tuple(map(int, match[1].split("."))) if match else ()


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


def chat_model() -> str:
    return os.getenv("OLLAMA_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def model_decision(
    ollama_url: str, instructions: str, data: dict, schema: dict, response_type: type[ModelResponse],
    *, context_tokens: int = 4096, reply_tokens: int = 640,
) -> ModelResponse:
    # The YandexGPT GGUF chat template renders user messages only.
    prompt = f"{instructions}\n\nДанные для проверки (JSON):\n{json.dumps(data, ensure_ascii=False)}"
    result = request_json(
        f"{ollama_url}/api/chat",
        method="POST",
        payload={
            "model": chat_model(),
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_ctx": context_tokens, "num_predict": reply_tokens},
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    try:
        return response_type.model_validate_json(result["message"]["content"])
    except (KeyError, TypeError, ValidationError) as error:
        raise ValueError("Модель вернула некорректный формат ответа.") from error


class RagServices:
    def __init__(self) -> None:
        self.ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.embedding_model = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
        collection = os.getenv("QDRANT_COLLECTION", "corporate_regulations_hybrid_v3")
        qdrant_url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
        self.collection_url = f"{qdrant_url}/collections/{quote(collection, safe='')}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.ollama_url}/api/embed"
        payload = {"model": self.embedding_model, "input": texts, "truncate": False}
        try:
            result = request_json(url, method="POST", payload=payload)
        except ServiceError as error:
            if not isinstance(error.__cause__, HTTPError) or error.__cause__.code != 500:
                raise
            # Retry the same embedding model if its GPU runner failed to load.
            result = request_json(url, method="POST", payload={**payload, "options": {"num_gpu": 0}})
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
            self.ensure_department_index()
            return
        params = current["result"]["config"]["params"]
        dense = params["vectors"].get("dense", {})
        bm25 = (params.get("sparse_vectors") or {}).get("bm25", {})
        if dense.get("size") != size or dense.get("distance") != "Cosine" or bm25.get("modifier") != "idf":
            raise ServiceError("Коллекция несовместима с гибридным индексом. Укажите новое имя QDRANT_COLLECTION.")
        if "departments" not in current["result"].get("payload_schema", {}):
            self.ensure_department_index()

    def ensure_department_index(self) -> None:
        request_json(
            f"{self.collection_url}/index?wait=true", method="PUT",
            payload={"field_name": "departments", "field_schema": "keyword"},
        )

    def indexed_departments(self, document_id: str, scope_revision: str) -> tuple[str, ...] | None:
        point_id = uuid5(NAMESPACE_URL, f"regulations/{self.embedding_model}/{document_id}/0")
        result = request_json(f"{self.collection_url}/points/{point_id}", allow_missing=True)
        payload = ((result or {}).get("result") or {}).get("payload") or {}
        if payload.get("scope_revision") == scope_revision:
            return tuple(payload.get("departments") or [])
        return None

    def index_document(self, fragments: list[Fragment], *, scope_revision: str | None = None) -> bool:
        document_id = fragments[0].document_id or f"file:{fragments[0].document}"
        search_texts = [fragment.search_text() for fragment in fragments]
        lexical_texts = [expand_for_bm25(text) for text in search_texts]
        revision_data = json.dumps(
            {"fragments": [asdict(fragment) for fragment in fragments], "lexical": lexical_texts,
             "scope_revision": scope_revision},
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
                    "scope_revision": scope_revision,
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
            raise ServiceError("Коллекция Qdrant ещё не создана. Сначала запустите импорт.")
        params = collection["result"]["config"]["params"]
        if "dense" not in params["vectors"] or "bm25" not in (params.get("sparse_vectors") or {}):
            raise ServiceError("В коллекции нет гибридного индекса. Выберите новую коллекцию и запустите импорт.")

    def search(self, question: str, *, limit: int = 5, department: str | None = None) -> list[dict]:
        return self.search_context(question, limit=limit, department=department).hits

    def scroll_metadata(self, conditions: list[dict], fields: list[str]):
        payload = {
            "filter": {"must": conditions}, "limit": 128, "with_payload": fields, "with_vector": False,
        }
        while True:
            result = request_json(f"{self.collection_url}/points/scroll", method="POST", payload=payload)
            data = result["result"]
            yield from data["points"]
            offset = data.get("next_page_offset")
            if offset is None:
                return
            payload["offset"] = offset

    def department_options(self) -> list[str]:
        conditions = [{"key": "embedding_model", "match": {"value": self.embedding_model}}]
        limit = 256
        try:
            result = request_json(
                f"{self.collection_url}/facet", method="POST",
                payload={"key": "departments", "limit": limit, "exact": True, "filter": {"must": conditions}},
            )
            hits = result["result"]["hits"]
            if len(hits) < limit:
                return sorted(hit["value"] for hit in hits)
        except ServiceError as error:
            if not isinstance(error.__cause__, HTTPError) or error.__cause__.code != 400:
                raise
            # Collections created before the keyword index support scrolling instead.
        return sorted({
            name
            for row in self.scroll_metadata(conditions, ["departments"])
            for name in row["payload"].get("departments", [])
        })

    def search_filters(self, department: str | None) -> list[dict]:
        conditions = [{"key": "embedding_model", "match": {"value": self.embedding_model}}]
        if department:
            conditions.append({"key": "departments", "match": {"value": department}})
        return conditions

    def section_fragments(
        self, number: str, *, document: str | None = None, scope: str = "", department: str | None = None,
    ) -> tuple[list[dict], list[str]]:
        self.check_search_collection()
        conditions = self.search_filters(department)
        if document:
            conditions.append({"key": "document", "match": {"value": document}})
        metadata = [field for field in PAYLOAD_FIELDS if field != "text"]
        groups: dict[str, list[dict]] = {}
        for row in self.scroll_metadata(conditions, metadata):
            hit = row["payload"]
            if belongs_to_number(hit, number):
                groups.setdefault(document_key(hit), []).append(row)
        if not document and scope and groups:
            scores = {key: scope_score(rows[0]["payload"], scope_terms(scope)) for key, rows in groups.items()}
            best = max(scores.values())
            if best:
                groups = {key: rows for key, rows in groups.items() if scores[key] == best}
        if len(groups) != 1:
            return [], sorted(rows[0]["payload"]["document"] for rows in groups.values())
        ids = [row["id"] for row in next(iter(groups.values()))]
        fragments = []
        for start in range(0, len(ids), 128):
            result = request_json(
                f"{self.collection_url}/points", method="POST",
                payload={"ids": ids[start:start + 128], "with_payload": PAYLOAD_FIELDS, "with_vector": False},
            )
            fragments.extend(row["payload"] for row in result["result"])
        fragments.sort(key=lambda hit: (
            number_order(hit.get("point") or hit.get("section")),
            bool(hit.get("point")),
            not bool(hit.get("point") and hit["text"].startswith(hit["point"])),
            hit.get("page") or 0,
        ))
        return fragments, []

    def document_outline(self, hit: dict) -> dict | None:
        conditions = [{"key": "embedding_model", "match": {"value": self.embedding_model}}]
        key = "document_id" if hit.get("document_id") else "document"
        conditions.append({"key": key, "match": {"value": hit[key]}})
        titles = {
            row["payload"]["section"]
            for row in self.scroll_metadata(conditions, ["section"])
            if row["payload"].get("section")
        }
        if not titles:
            return None
        return {
            **hit, "section": "Структура регламента", "point": None, "page": None,
            "text": "\n".join(sorted(titles, key=lambda title: (number_order(title), title))),
        }

    def search_context(
        self,
        question: str,
        *,
        limit: int = 5,
        details: tuple[str, ...] = (),
        point_documents: dict[str, str] | None = None,
        department: str | None = None,
    ) -> SearchContext:
        self.check_search_collection()
        conditions = self.search_filters(department)
        references = list(POINT_REFERENCE.finditer(question))
        comparison = bool(COMPARISON.search(question))
        if not references:
            search_question = "\n".join((question, *details))
            return SearchContext(self.hybrid_search(search_question, conditions, limit), comparison=comparison)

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
            if point_documents and reference[1] in point_documents:
                hits = [hit for hit in hits if hit["document"] == point_documents[reference[1]]]
                best = int(bool(hits))
            elif best:
                hits = [hit for hit, score in zip(hits, scores) if score == best]
            documents = {document_key(hit): hit["document"] for hit in hits}
            if len(documents) > 1:
                return SearchContext(
                    hits[:limit], ambiguous_point=reference[1], document_options=sorted(documents.values()),
                )
            if not hits or (terms and not best and (comparison or (lookup and not department))):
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
        question = expand_role_query(question)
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
