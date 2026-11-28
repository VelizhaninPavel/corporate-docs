import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field


DEFAULT_DSN = "postgresql://corporate_chat:local-dev-only@127.0.0.1:5433/corporate_chat"


class Clarification(BaseModel):
    prompt: str
    answer: str


class RequiredCondition(BaseModel):
    text: str
    source_key: tuple[str, str | None, int | None]
    source_text: str


class AnsweredQuestion(BaseModel):
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    department: str | None = None
    details: list[Clarification] = Field(default_factory=list)
    point_documents: dict[str, str] = Field(default_factory=dict)
    focus: str | None = None
    overview: bool = False
    detailed: bool = False


class DialogState(BaseModel):
    question: str | None = None
    details: list[Clarification] = Field(default_factory=list)
    point_documents: dict[str, str] = Field(default_factory=dict)
    clarification_count: int = 0
    pending_point: str | None = None
    pending_options: list[str] = Field(default_factory=list)
    pending_choice_id: UUID | None = None
    last_prompt: str | None = None
    last_reply: str | None = None
    pending_department: bool = False
    department_hint: str | None = None
    pending_condition: RequiredCondition | None = None
    awaiting_consent: bool = False
    last_ticket_id: UUID | None = None
    previous: AnsweredQuestion | None = None
    focus: str | None = None
    overview: bool = False
    detailed: bool = False

    def context(self) -> list[str]:
        return [f"{detail.prompt} Ответ сотрудника: {detail.answer}" for detail in self.details]


@cache
def prepare(dsn: str) -> None:
    with psycopg.connect(dsn, connect_timeout=4) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(835721402)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id UUID PRIMARY KEY,
                state JSONB NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quality_tickets (
                id UUID PRIMARY KEY,
                conversation_id UUID NOT NULL REFERENCES chat_sessions(id),
                question TEXT NOT NULL,
                details JSONB NOT NULL,
                answer TEXT,
                answered_at TIMESTAMPTZ
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS quality_tickets_conversation_idx
                ON quality_tickets (conversation_id, answered_at DESC)
                WHERE answered_at IS NOT NULL
        """)


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    dsn = os.getenv("CHAT_DATABASE_URL", DEFAULT_DSN)
    prepare(dsn)
    with psycopg.connect(dsn, connect_timeout=4, row_factory=dict_row) as conn:
        yield conn


def load_state(conn: psycopg.Connection, conversation_id: UUID) -> DialogState | None:
    row = conn.execute("SELECT state FROM chat_sessions WHERE id = %s FOR UPDATE", (conversation_id,)).fetchone()
    return DialogState.model_validate(row["state"]) if row else None


def save_state(conn: psycopg.Connection, conversation_id: UUID, state: DialogState) -> None:
    conn.execute("""
        INSERT INTO chat_sessions (id, state) VALUES (%s, %s)
        ON CONFLICT (id) DO UPDATE SET state = EXCLUDED.state
    """, (conversation_id, Jsonb(state.model_dump(mode="json"))))


def create_ticket(conn: psycopg.Connection, ticket_id: UUID, conversation_id: UUID, state: DialogState) -> None:
    conn.execute("""
        INSERT INTO quality_tickets (id, conversation_id, question, details)
        VALUES (%s, %s, %s, %s)
    """, (ticket_id, conversation_id, state.question, Jsonb([*state.point_documents.values(), *state.context()])))


def expert_answers(conn: psycopg.Connection, conversation_id: UUID) -> list[dict]:
    return conn.execute("""
        SELECT id, question, details, answer
        FROM quality_tickets
        WHERE conversation_id = %s AND answered_at IS NOT NULL
        ORDER BY answered_at DESC
        LIMIT 5
    """, (conversation_id,)).fetchall()


def save_expert_answer(conn: psycopg.Connection, ticket_id: UUID, answer: str) -> dict | None:
    return conn.execute("""
        UPDATE quality_tickets
        SET answer = COALESCE(answer, %s), answered_at = COALESCE(answered_at, now())
        WHERE id = %s
        RETURNING answer
    """, (answer, ticket_id)).fetchone()
