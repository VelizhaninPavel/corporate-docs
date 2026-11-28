from asyncio import to_thread
from contextlib import asynccontextmanager
from threading import Event, Thread
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from app.chat import resolve_search_scope, router as chat_router
from app.mail_worker import run_mail_worker
from app.quality_reply import router as quality_router
from app.services import RagServices, ServiceError

@asynccontextmanager
async def lifespan(_: FastAPI):
    stop = Event()
    worker = Thread(target=run_mail_worker, args=(stop,), name="quality-mail", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        await to_thread(worker.join, 10)


app = FastAPI(title="Поиск по корпоративным документам", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(quality_router)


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
