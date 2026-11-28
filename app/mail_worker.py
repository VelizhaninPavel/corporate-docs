import json
import logging
import os
import re
from email.message import EmailMessage
from email import policy
from email.parser import BytesParser
from email.utils import formatdate, getaddresses
from hmac import compare_digest, digest
from html import escape
from smtplib import SMTP, SMTPException
from threading import Event
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import UUID

import psycopg

from app import dialog_store as store


logger = logging.getLogger(__name__)
REPLY_ADDRESS = re.compile(r"reply\+([0-9a-f]{32})\.([0-9a-f]{24})@demo\.invalid", re.IGNORECASE)
MAX_REPLY_BYTES = 256_000
MAX_REPLY_CHARS = 1500


def reply_token(ticket_id: UUID) -> str | None:
    secret = os.getenv("DEMO_EXPERT_TOKEN")
    return digest(secret.encode(), f"quality-reply:{ticket_id}".encode(), "sha256").hex()[:24] if secret else None


def valid_reply_token(ticket_id: UUID, token: str) -> bool:
    expected = reply_token(ticket_id)
    return bool(expected and compare_digest(expected.encode(), token.encode()))


def reply_address(ticket_id: UUID, token: str) -> str:
    return f"reply+{ticket_id.hex}.{token}@demo.invalid"


def outbound_message_id(ticket_id: UUID) -> str:
    return f"<quality-{ticket_id}@demo.invalid>"


def send_smtp(message: EmailMessage) -> None:
    host = os.getenv("QUALITY_SMTP_HOST", "127.0.0.1")
    port = int(os.getenv("QUALITY_SMTP_PORT", "1025"))
    with SMTP(host, port, timeout=5) as client:
        if client.send_message(message):
            raise SMTPException("Получатель тестового письма отклонён.")


def send_quality_email(ticket: dict) -> None:
    message = EmailMessage()
    message["From"] = os.getenv("QUALITY_MAIL_FROM", "assistant@demo.invalid")
    message["To"] = os.getenv("QUALITY_MAIL_TO", "quality@demo.invalid")
    message["Subject"] = f"Вопрос в службу качества № {ticket['id']}"
    message["Message-ID"] = outbound_message_id(ticket["id"])
    message["X-Ticket-ID"] = str(ticket["id"])
    message["Date"] = formatdate()
    body = f"Номер обращения: {ticket['id']}\n\nВопрос:\n{ticket['question']}"
    department = ticket.get("department")
    clarifications = ticket.get("clarifications")
    if clarifications is None:
        clarifications = []
        for detail in ticket["details"]:
            if detail.startswith("Подразделение: "):
                department = department or detail.removeprefix("Подразделение: ")
            else:
                clarifications.append(detail)
    if department:
        body += f"\n\nПодразделение: {department}"
    if clarifications:
        body += "\n\nУточнения:\n" + "\n".join(clarifications)

    token = reply_token(ticket["id"])
    if token:
        message["Reply-To"] = reply_address(ticket["id"], token)
        base = os.getenv("QUALITY_REPLY_BASE_URL", "http://127.0.0.1:18001").rstrip("/")
        link = f"{base}/quality/reply/{ticket['id']}?{urlencode({'token': token})}"
        message.set_content(f"{body}\n\nОтветить: {link}")
        message.add_alternative(
            f'<html lang="ru"><body><div style="white-space:pre-wrap">{escape(body)}</div>'
            f'<p><a href="{escape(link, quote=True)}" target="_blank" rel="noopener noreferrer">'
            "Ответить на обращение</a></p></body></html>", subtype="html",
        )
    else:
        message.set_content(body)
    send_smtp(message)


def send_expert_reply(ticket_id: UUID, token: str, answer: str) -> None:
    message = EmailMessage()
    message["From"] = os.getenv("QUALITY_MAIL_TO", "quality@demo.invalid")
    message["To"] = reply_address(ticket_id, token)
    message["Subject"] = f"Разъяснение по обращению № {ticket_id}"
    message["Message-ID"] = f"<quality-reply-{ticket_id}@demo.invalid>"
    message["In-Reply-To"] = outbound_message_id(ticket_id)
    message["References"] = outbound_message_id(ticket_id)
    message["Date"] = formatdate()
    message.set_content(answer)
    send_smtp(message)


def parse_expert_reply(raw: bytes) -> tuple[UUID, str] | None:
    message = BytesParser(policy=policy.default).parsebytes(raw)
    for _, address in getaddresses(message.get_all("To", [])):
        if route := REPLY_ADDRESS.fullmatch(address):
            ticket_id = UUID(hex=route[1])
            reference_ids = re.findall(r"<[^<>]+>", str(message.get("In-Reply-To", "")))
            if not valid_reply_token(ticket_id, route[2]) or outbound_message_id(ticket_id) not in reference_ids:
                continue
            body = message.get_body(preferencelist=("plain",))
            if body is None:
                continue
            lines = []
            for line in body.get_content().splitlines():
                if line.lstrip().startswith(">"):
                    break
                lines.append(line)
            answer = "\n".join(lines).strip()
            if 0 < len(answer) <= MAX_REPLY_CHARS:
                return ticket_id, answer
    return None


def receive_quality_replies() -> None:
    if not os.getenv("DEMO_EXPERT_TOKEN"):
        return
    base = os.getenv("QUALITY_MAILPIT_URL", "http://127.0.0.1:8025").rstrip("/")
    start = 0
    while True:
        query = urlencode({"query": "to:reply+", "limit": 100, "start": start})
        with urlopen(f"{base}/api/v1/search?{query}", timeout=5) as response:
            ids = [item["ID"] for item in json.load(response)["messages"]]
        if not ids:
            return
        with store.connect() as conn:
            seen = store.received_mail_ids(conn, ids)
        for message_id in ids:
            if message_id in seen:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+", message_id):
                continue
            with urlopen(f"{base}/api/v1/message/{message_id}/raw", timeout=5) as response:
                raw = response.read(MAX_REPLY_BYTES + 1)
            try:
                reply = parse_expert_reply(raw) if len(raw) <= MAX_REPLY_BYTES else None
            except (LookupError, ValueError):
                reply = None
            with store.connect() as conn:
                if store.claim_received_mail(conn, message_id) and reply:
                    store.save_expert_answer(conn, *reply)
        if len(ids) < 100:
            return
        start += len(ids)


def deliver_next_quality_email() -> bool:
    # Keep the row locked for this bounded SMTP attempt so workers cannot send it in parallel.
    with store.connect() as conn:
        ticket = store.next_quality_email(conn)
        if not ticket:
            return False
        try:
            send_quality_email(ticket)
        except (OSError, ValueError) as error:
            delay = min(300, 5 * 2 ** min(ticket["mail_attempts"], 6))
            store.defer_quality_email(conn, ticket["id"], delay)
            logger.warning("Письмо обращения %s отложено на %s с (%s).", ticket["id"], delay, type(error).__name__)
        else:
            store.mark_quality_email_sent(conn, ticket["id"])
            logger.info("Mailpit принял письмо обращения %s.", ticket["id"])
        return True


def deliver_next_expert_email() -> None:
    if not os.getenv("DEMO_EXPERT_TOKEN"):
        return
    with store.connect() as conn:
        row = store.next_expert_email(conn)
        if not row:
            return
        ticket_id = row["ticket_id"]
        token = reply_token(ticket_id)
        if not token:
            return
        try:
            send_expert_reply(ticket_id, token, row["answer"])
        except (OSError, ValueError) as error:
            delay = min(300, 5 * 2 ** min(row["attempts"], 6))
            store.defer_expert_email(conn, ticket_id, delay)
            logger.warning("Ответное письмо %s отложено на %s с (%s).", ticket_id, delay, type(error).__name__)
        else:
            store.mark_expert_email_sent(conn, ticket_id)


def run_mail_worker(stop: Event) -> None:
    while not stop.is_set():
        try:
            deliver_next_quality_email()
            deliver_next_expert_email()
            receive_quality_replies()
        except psycopg.Error as error:
            logger.warning("Очередь писем недоступна (%s).", type(error).__name__)
        except (OSError, ValueError, KeyError) as error:
            logger.warning("Ответные письма Mailpit пока недоступны (%s).", type(error).__name__)
        stop.wait(2)
