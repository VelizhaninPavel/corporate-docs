from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from app.services import RagServices, SearchMode, ServiceError

app = FastAPI(title="Поиск по корпоративным документам")


@app.get("/health")
def health():
    return {"status": "ok"}


class SearchRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
    limit: int = Field(default=5, ge=1, le=30)
    mode: SearchMode = "dense"


class SearchHit(BaseModel):
    document: str
    section: str | None
    point: str | None
    text: str
    score: float
    rerank_score: float | None = None


@app.post("/search", response_model=list[SearchHit], response_model_exclude_unset=True)
def search(request: SearchRequest):
    try:
        return RagServices().search(request.question, limit=request.limit, mode=request.mode)
    except ServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
