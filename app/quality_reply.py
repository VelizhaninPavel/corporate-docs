from asyncio import to_thread
from html import escape
from urllib.parse import parse_qs
from uuid import UUID

import psycopg
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from app import dialog_store as store
from app.mail_worker import MAX_REPLY_CHARS, valid_reply_token


router = APIRouter()


def load_ticket(ticket_id: UUID, token: str) -> dict:
    if len(token) != 24 or not valid_reply_token(ticket_id, token):
        raise HTTPException(status_code=404, detail="Ссылка на обращение недействительна.")
    try:
        with store.connect() as conn:
            ticket = store.ticket_for_expert(conn, ticket_id)
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="База обращений пока недоступна.") from error
    if not ticket:
        raise HTTPException(status_code=404, detail="Обращение не найдено.")
    return ticket


def reply_page(ticket_id: UUID, ticket: dict) -> HTMLResponse:
    department = f'<p class="muted">Подразделение · {escape(ticket["department"])}</p>' if ticket["department"] else ""
    if ticket["answer"]:
        content = f'<h2>Сохранённое разъяснение</h2><p class="question">{escape(ticket["answer"])}</p>'
    elif ticket["reply_queued"]:
        content = ('<p class="notice" role="status">Ответное письмо поставлено в очередь.</p>'
                   '<p>Разъяснение появится у сотрудника при повторном вопросе.</p>')
    else:
        content = f"""
<form method="post">
  <label for="answer">Разъяснение</label>
  <textarea id="answer" name="answer" rows="7" required maxlength="{MAX_REPLY_CHARS}"></textarea>
  <button type="submit">Отправить ответ</button>
</form>"""
    return HTMLResponse(f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ответ на обращение</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#f4f6fa;color:#17233a;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:720px;margin:clamp(16px,7vw,80px) auto;padding:clamp(16px,5vw,42px);background:#fff;border:1px solid #dde4ef;border-radius:16px}}
h1{{margin:0 0 8px;font-size:clamp(24px,5vw,34px);line-height:1.2}} h2{{font-size:17px}}
.muted{{color:#516077;overflow-wrap:anywhere}} .question{{background:#f0f4fc;padding:16px;white-space:pre-wrap;border-radius:10px}}
label,textarea{{display:block}} label{{font-weight:650;margin-top:20px}}
textarea{{width:100%;margin:8px 0 16px;border:1px solid #a3b0c6;border-radius:8px;padding:12px;font:inherit;resize:vertical}}
button{{background:#164d9f;color:#fff;border:0;border-radius:8px;padding:11px 18px;font:inherit;font-weight:650;cursor:pointer}}
textarea:focus,button:focus-visible{{outline:3px solid #81b4f8;outline-offset:3px}}
.notice{{color:#154c36;background:#edf8f0;padding:12px 16px;border-radius:8px}}
</style></head><body><main>
<h1>Ответ на обращение</h1><p class="muted">№ {ticket_id}</p>
{department}<h2>Вопрос сотрудника</h2><p class="question">{escape(ticket["question"])}</p>
{content}</main></body></html>""", headers={
        "Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
    })


@router.get("/quality/reply/{ticket_id}", include_in_schema=False)
def expert_reply_page(ticket_id: UUID, token: str) -> HTMLResponse:
    return reply_page(ticket_id, load_ticket(ticket_id, token))


@router.post("/quality/reply/{ticket_id}", include_in_schema=False)
async def submit_expert_reply(ticket_id: UUID, token: str, request: Request) -> HTMLResponse:
    ticket = await to_thread(load_ticket, ticket_id, token)
    if ticket["answer"] or ticket["reply_queued"]:
        return reply_page(ticket_id, ticket)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 20_000:
            raise HTTPException(status_code=413, detail="Ответ слишком длинный.")
    try:
        answer = parse_qs(body.decode("utf-8"), max_num_fields=2).get("answer", [""])[0].strip()
    except (ValueError, UnicodeError) as error:
        raise HTTPException(status_code=422, detail="Не удалось прочитать ответ.") from error
    if not 1 <= len(answer) <= MAX_REPLY_CHARS:
        raise HTTPException(status_code=422, detail=f"Введите от 1 до {MAX_REPLY_CHARS} символов.")
    await to_thread(save_reply_for_delivery, ticket_id, answer)
    return reply_page(ticket_id, {**ticket, "reply_queued": True})


def save_reply_for_delivery(ticket_id: UUID, answer: str) -> None:
    try:
        with store.connect() as conn:
            store.queue_expert_mail(conn, ticket_id, answer)
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Ответ пока не удалось поставить в очередь.") from error
