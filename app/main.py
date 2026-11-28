from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from app.chat import resolve_search_scope, router as chat_router
from app.services import RagServices, ServiceError

app = FastAPI(title="Поиск по корпоративным документам")
app.include_router(chat_router)


@app.get("/health")
def health():
    return {"status": "ok"}


class SearchRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
    limit: int = Field(default=5, ge=1, le=30)


class SearchHit(BaseModel):
    document: str
    section: str | None
    point: str | None
    text: str
    score: float
    rerank_score: float
    document_id: str | None = None
    page: int | None = None
    source_url: str | None = None
    departments: list[str] = Field(default_factory=list)


@app.post("/search", response_model=list[SearchHit], response_model_exclude_unset=True)
def search(request: SearchRequest):
    try:
        services = RagServices()
        scope = resolve_search_scope(services, request.question, semantic=False)
        if scope.unresolved:
            return []
        return services.search(request.question, limit=request.limit, department=scope.department)
    except ServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
