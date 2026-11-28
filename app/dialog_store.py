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
    positive_requirement: bool = True


class AnsweredQuestion(BaseModel):
    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)
    department: str | None = None
    confirmed_department: str | None = None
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
    answer_feedback: str | None = None
    last_response: str | None = None
    last_response_status: str | None = None

    def context(self) -> list[str]:
        return [f"{detail.prompt} Ответ сотрудника: {detail.answer}" for detail in self.details]

    def ticket_details(self) -> list[str]:
        scope = [f"Подразделение: {self.department_hint}"] if self.department_hint else []
        return [*scope, *self.point_documents.values(), *self.context()]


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
        conn.execute("""
            ALTER TABLE quality_tickets
            ADD COLUMN IF NOT EXISTS mail_next_attempt_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS mail_sent_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS mail_attempts INTEGER NOT NULL DEFAULT 0,
            ADD COLUMN IF NOT EXISTS department TEXT,
            ADD COLUMN IF NOT EXISTS clarifications JSONB,
            ADD COLUMN IF NOT EXISTS reusable_from_question BOOLEAN NOT NULL DEFAULT FALSE
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS telegram_conversations (
                chat_id BIGINT PRIMARY KEY,
                conversation_id UUID NOT NULL REFERENCES chat_sessions(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quality_mail_processed (message_id TEXT PRIMARY KEY)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quality_expert_mail (
                ticket_id UUID PRIMARY KEY REFERENCES quality_tickets(id) ON DELETE CASCADE,
                answer TEXT NOT NULL,
                next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                sent_at TIMESTAMPTZ,
                attempts INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS quality_tickets_mail_queue_idx
                ON quality_tickets (mail_next_attempt_at)
                WHERE mail_sent_at IS NULL AND mail_next_attempt_at IS NOT NULL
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
        INSERT INTO quality_tickets (
            id, conversation_id, question, details, department, clarifications, reusable_from_question,
            mail_next_attempt_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, now())
    """, (
        ticket_id, conversation_id, state.question, Jsonb(state.ticket_details()), state.department_hint,
        Jsonb(state.context()), not (state.details or state.point_documents),
    ))


def next_quality_email(conn: psycopg.Connection) -> dict | None:
    return conn.execute("""
        SELECT id, question, details, department, clarifications, mail_attempts
        FROM quality_tickets
        WHERE mail_sent_at IS NULL AND mail_next_attempt_at <= now()
        ORDER BY mail_next_attempt_at, id
        LIMIT 1
        FOR UPDATE SKIP LOCKED
    """).fetchone()


def mark_quality_email_sent(conn: psycopg.Connection, ticket_id: UUID) -> None:
    conn.execute("""
        UPDATE quality_tickets
        SET mail_sent_at = now(), mail_next_attempt_at = NULL, mail_attempts = mail_attempts + 1
        WHERE id = %s
    """, (ticket_id,))


def defer_quality_email(conn: psycopg.Connection, ticket_id: UUID, delay_seconds: int) -> None:
    conn.execute("""
        UPDATE quality_tickets
        SET mail_next_attempt_at = now() + %s * interval '1 second', mail_attempts = mail_attempts + 1
        WHERE id = %s
    """, (delay_seconds, ticket_id))


def expert_answers(conn: psycopg.Connection, conversation_id: UUID) -> list[dict]:
    return conn.execute("""
        SELECT id, question, details, answer
        FROM quality_tickets
        WHERE conversation_id = %s AND answered_at IS NOT NULL
        ORDER BY answered_at DESC
        LIMIT 5
    """, (conversation_id,)).fetchall()


def ticket_for_repeat(
    conn: psycopg.Connection, conversation_id: UUID, question: str, state: DialogState,
) -> dict | None:
    return conn.execute("""
        SELECT id, question, details, answer
        FROM quality_tickets
        WHERE conversation_id = %s AND question = %s
          AND (id = %s OR details = %s OR (reusable_from_question AND %s))
        ORDER BY (id = %s) DESC NULLS LAST, answered_at DESC NULLS LAST, id
        LIMIT 1
    """, (conversation_id, question, state.last_ticket_id, Jsonb(state.ticket_details()),
          not (state.details or state.point_documents or state.department_hint), state.last_ticket_id)).fetchone()


def ticket_for_expert(conn: psycopg.Connection, ticket_id: UUID) -> dict | None:
    return conn.execute("""
        SELECT question, department, answer,
               EXISTS (SELECT 1 FROM quality_expert_mail WHERE ticket_id = quality_tickets.id) AS reply_queued
        FROM quality_tickets WHERE id = %s
    """, (ticket_id,)).fetchone()


def queue_expert_mail(conn: psycopg.Connection, ticket_id: UUID, answer: str) -> None:
    conn.execute("""
        INSERT INTO quality_expert_mail (ticket_id, answer)
        VALUES (%s, %s) ON CONFLICT DO NOTHING
    """, (ticket_id, answer))


def next_expert_email(conn: psycopg.Connection) -> dict | None:
    return conn.execute("""
        SELECT ticket_id, answer, attempts FROM quality_expert_mail
        WHERE sent_at IS NULL AND next_attempt_at <= now()
        ORDER BY next_attempt_at, ticket_id
        LIMIT 1 FOR UPDATE SKIP LOCKED
    """).fetchone()


def mark_expert_email_sent(conn: psycopg.Connection, ticket_id: UUID) -> None:
    conn.execute("""
        UPDATE quality_expert_mail SET sent_at = now(), attempts = attempts + 1 WHERE ticket_id = %s
    """, (ticket_id,))


def defer_expert_email(conn: psycopg.Connection, ticket_id: UUID, delay_seconds: int) -> None:
    conn.execute("""
        UPDATE quality_expert_mail
        SET next_attempt_at = now() + %s * interval '1 second', attempts = attempts + 1
        WHERE ticket_id = %s
    """, (delay_seconds, ticket_id))


def claim_received_mail(conn: psycopg.Connection, message_id: str) -> bool:
    return conn.execute("""
        INSERT INTO quality_mail_processed (message_id) VALUES (%s)
        ON CONFLICT DO NOTHING
        RETURNING message_id
    """, (message_id,)).fetchone() is not None


def received_mail_ids(conn: psycopg.Connection, message_ids: list[str]) -> set[str]:
    return {
        row["message_id"] for row in conn.execute(
            "SELECT message_id FROM quality_mail_processed WHERE message_id = ANY(%s)", (message_ids,),
        )
    }


def load_telegram_conversations(conn: psycopg.Connection) -> dict[int, str]:
    return {
        row["chat_id"]: str(row["conversation_id"])
        for row in conn.execute("SELECT chat_id, conversation_id FROM telegram_conversations")
    }


def save_telegram_conversation(conn: psycopg.Connection, chat_id: int, conversation_id: UUID) -> None:
    conn.execute("""
        INSERT INTO telegram_conversations (chat_id, conversation_id) VALUES (%s, %s)
        ON CONFLICT (chat_id) DO UPDATE SET conversation_id = EXCLUDED.conversation_id
    """, (chat_id, conversation_id))


def save_expert_answer(conn: psycopg.Connection, ticket_id: UUID, answer: str) -> dict | None:
    return conn.execute("""
        UPDATE quality_tickets
        SET answer = COALESCE(answer, %s), answered_at = COALESCE(answered_at, now())
        WHERE id = %s
        RETURNING answer
    """, (answer, ticket_id)).fetchone()
