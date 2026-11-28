"""Long-polling Telegram client for the local chat API."""

import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

import psycopg
from dotenv import load_dotenv

from app import dialog_store as store
from app.chat_intents import BOT_HELP, BOT_INTRO, formal_address, intro_reply, is_empty_turn


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLL_SECONDS = 25
CHAT_TIMEOUT = 210
MAX_QUESTION_CHARS = 1500
MAX_REPLY_UNITS = 4000
STALE_MENU = "Эти кнопки больше не действуют. Продолжите с последнего сообщения."
BOT_COMMANDS = [
    {"command": "start", "description": "Начать работу с помощником"},
    {"command": "help", "description": "Посмотреть примеры вопросов"},
    {"command": "new", "description": "Начать новый диалог"},
]


@dataclass
class Menu:
    choice_id: str
    conversation_id: str
    choices: list[tuple[str, dict]]
    message_id: int | None = None

    def callback_data(self, index: int) -> str:
        return f"choice:{self.choice_id}:{index}"

    def markup(self) -> dict:
        return {"inline_keyboard": [
            [{"text": label, "callback_data": self.callback_data(index)}]
            for index, (label, _) in enumerate(self.choices)
        ]}


class ApiError(RuntimeError):
    def __init__(self, service: str, status: int | None = None, retry_after: int = 5):
        message = f"{service}: HTTP {status}" if status else f"{service}: нет корректного ответа"
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class TelegramConversations(dict[int, str]):
    def __init__(self):
        try:
            with store.connect() as conn:
                super().__init__(store.load_telegram_conversations(conn))
        except psycopg.Error:
            raise ApiError("PostgreSQL") from None

    def __setitem__(self, chat_id: int, conversation_id: str) -> None:
        if self.get(chat_id) == conversation_id:
            return
        try:
            with store.connect() as conn:
                store.save_telegram_conversation(conn, chat_id, UUID(conversation_id))
        except (psycopg.Error, ValueError):
            raise ApiError("PostgreSQL") from None
        super().__setitem__(chat_id, conversation_id)


def post_json(url: str, payload: dict, *, service: str, timeout: int) -> dict:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except HTTPError as error:
        retry_after = 5
        with error:
            if error.code == 429:
                try:
                    value = json.load(error).get("parameters", {}).get("retry_after")
                    if isinstance(value, int):
                        retry_after = max(1, min(value, 300))
                except (OSError, ValueError, AttributeError):
                    pass
        raise ApiError(service, error.code, retry_after) from None
    except (URLError, OSError, ValueError):
        # A Telegram request URL contains the bot token.
        raise ApiError(service) from None
    if not isinstance(data, dict):
        raise ApiError(service)
    return data


def message_chunks(text: str) -> Iterator[str]:
    start = units = 0
    for index, character in enumerate(text):
        size = 2 if ord(character) > 0xFFFF else 1
        if units + size > MAX_REPLY_UNITS:
            line_break = text.rfind("\n", start + (index - start) // 2, index)
            end = line_break + 1 if line_break >= 0 else index
            yield text[start:end]
            start = end
            units = len(text[start:index].encode("utf-16-le")) // 2
        units += size
    if start < len(text):
        yield text[start:]


class Telegram:
    def __init__(self, token: str):
        self._api_url = f"https://api.telegram.org/bot{token}"

    def call(self, method: str, payload: dict, *, timeout: int = 20):
        data = post_json(f"{self._api_url}/{method}", payload, service="Telegram", timeout=timeout)
        if data.get("ok") is not True or "result" not in data:
            code = data.get("error_code")
            raise ApiError("Telegram", code if isinstance(code, int) else None)
        return data["result"]

    def send(self, chat_id: int, text: str, *, reply_markup: dict | None = None) -> int | None:
        chunks = list(message_chunks(text))
        message_id = None
        for index, chunk in enumerate(chunks):
            payload = {
                "chat_id": chat_id, "text": chunk, "link_preview_options": {"is_disabled": True},
            }
            if reply_markup and index == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            try:
                result = self.call("sendMessage", payload)
            except ApiError as error:
                if error.status != 429:
                    raise
                sleep(error.retry_after)
                result = self.call("sendMessage", payload)
            message_id = result.get("message_id") if isinstance(result, dict) else None
        return message_id


def format_reply(reply: dict, *, show_options: bool = True) -> str:
    lines = [formal_address(reply["message"]) if reply["status"] == "clarify" else reply["message"]]
    sources = reply.get("sources")
    if sources:
        lines.append("\nИсточники")
        for index, source in enumerate(sources, 1):
            label = source["document"]
            if source.get("point"):
                label += f", п. {source['point']}"
            if source.get("page"):
                label += f", стр. {source['page']}"
            lines.append(f"[{index}] {label}")
            if source.get("source_url"):
                lines.append(source["source_url"])
    if show_options and reply["status"] in {"clarify", "offer_escalation"}:
        for option in reply.get("options") or []:
            lines.append(f"• {option}")
    if reply.get("ticket_id"):
        lines.append(f"Обращение № {reply['ticket_id']}")
    return "\n".join(lines)


def build_menu(reply: dict) -> Menu | None:
    choice_id, conversation_id = reply.get("choice_id"), reply.get("conversation_id")
    if not isinstance(choice_id, str) or not isinstance(conversation_id, str):
        return None
    if reply["status"] == "offer_escalation":
        choices = [
            ("Да", {"action": "confirm_escalation"}),
            ("Отмена", {"action": "decline_escalation"}),
        ]
    elif reply["status"] == "clarify":
        options = reply.get("options")
        if not isinstance(options, list):
            return None
        choices = [(option, {"message": option}) for option in options if isinstance(option, str) and option.strip()]
        if len(choices) > 100:
            return None
    else:
        return None
    return Menu(choice_id, conversation_id, choices) if choices else None


def clear_menu(telegram: Telegram, menus: dict[int, Menu], chat_id: int) -> None:
    menu = menus.pop(chat_id, None)
    if not menu or menu.message_id is None:
        return
    try:
        telegram.call("editMessageReplyMarkup", {
            "chat_id": chat_id, "message_id": menu.message_id, "reply_markup": {"inline_keyboard": []},
        })
    except ApiError as error:
        LOGGER.info("Не удалось убрать старые кнопки. %s", error)


def request_chat(
    telegram: Telegram, chat_api_url: str, chat_id: int, payload: dict,
    conversations: dict[int, str], menus: dict[int, Menu],
) -> None:
    try:
        reply = post_json(f"{chat_api_url}/chat", payload, service="FastAPI", timeout=CHAT_TIMEOUT)
        if not isinstance(reply.get("status"), str) or not isinstance(reply.get("message"), str):
            raise ApiError("FastAPI")
        menu = build_menu(reply)
        response_text = format_reply(reply, show_options=menu is None)
    except (ApiError, AttributeError, KeyError, TypeError) as error:
        if isinstance(error, ApiError) and error.status in {404, 409} and "expected_choice_id" in payload:
            clear_menu(telegram, menus, chat_id)
            telegram.send(chat_id, STALE_MENU)
            return
        LOGGER.warning("%s", error if isinstance(error, ApiError) else ApiError("FastAPI"))
        retry = ("Попробуйте нажать кнопку ещё раз." if "expected_choice_id" in payload
                 else "Попробуйте задать вопрос ещё раз.")
        telegram.send(chat_id, f"Сервис регламентов временно недоступен. {retry}")
        return
    if isinstance(reply.get("conversation_id"), str):
        conversations[chat_id] = reply["conversation_id"]
    old_menu = menus.get(chat_id)
    if old_menu and old_menu.choice_id != reply.get("choice_id"):
        clear_menu(telegram, menus, chat_id)
    if menu:
        menu.message_id = telegram.send(chat_id, response_text, reply_markup=menu.markup())
        menus[chat_id] = menu
    else:
        telegram.send(chat_id, response_text)
    LOGGER.info("Ответ FastAPI доставлен в Telegram.")


def handle_callback(
    telegram: Telegram, chat_api_url: str, callback: dict, conversations: dict[int, str], menus: dict[int, Menu],
) -> None:
    callback_id = callback.get("id")
    if not isinstance(callback_id, str):
        return
    ack = {"callback_query_id": callback_id}
    message = callback.get("message") or {}
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    menu = menus.get(chat_id) if chat.get("type") == "private" and isinstance(chat_id, int) else None
    if (
        menu is None or menu.conversation_id != conversations.get(chat_id)
        or menu.message_id != message.get("message_id") or (callback.get("from") or {}).get("id") != chat_id
    ):
        telegram.call("answerCallbackQuery", {**ack, "text": STALE_MENU})
        return
    for index, (_, choice) in enumerate(menu.choices):
        if callback.get("data") == menu.callback_data(index):
            telegram.call("answerCallbackQuery", ack)
            request_chat(telegram, chat_api_url, chat_id, {
                **choice, "conversation_id": menu.conversation_id, "expected_choice_id": menu.choice_id,
            }, conversations, menus)
            return
    telegram.call("answerCallbackQuery", {**ack, "text": STALE_MENU})


def handle_update(
    telegram: Telegram, chat_api_url: str, update: dict, conversations: dict[int, str],
    menus: dict[int, Menu] | None = None,
) -> None:
    if menus is None:
        menus = {}
    if isinstance(update.get("callback_query"), dict):
        handle_callback(telegram, chat_api_url, update["callback_query"], conversations, menus)
        return
    message = update.get("message", {})
    chat = message.get("chat", {})
    if chat.get("type") != "private" or not isinstance(chat.get("id"), int):
        return
    raw_text = message.get("text")
    chat_id = chat["id"]
    if not isinstance(raw_text, str) or not raw_text.strip():
        telegram.send(chat_id, "Пожалуйста, отправьте вопрос текстом.")
        return
    text = raw_text.strip()
    if is_empty_turn(text):
        return
    command = text.split(maxsplit=1)[0].split("@", 1)[0]
    if command == "/new":
        if conversation_id := conversations.get(chat_id):
            request_chat(telegram, chat_api_url, chat_id, {
                "conversation_id": conversation_id, "action": "reset",
            }, conversations, menus)
        else:
            telegram.send(chat_id, "Начат новый диалог. Задайте вопрос по регламентам.")
        return
    introduction = intro_reply(text)
    if command in {"/start", "/help"} or introduction:
        telegram.send(chat_id, BOT_HELP if command == "/help" else introduction or BOT_INTRO)
        return
    if len(text) > MAX_QUESTION_CHARS:
        telegram.send(chat_id, f"Пожалуйста, сократите вопрос до {MAX_QUESTION_CHARS} символов.")
        return

    payload = {"message": text}
    if conversation_id := conversations.get(chat_id):
        payload["conversation_id"] = conversation_id
    request_chat(telegram, chat_api_url, chat_id, payload, conversations, menus)


def poll(telegram: Telegram, chat_api_url: str, conversations: dict[int, str] | None = None) -> int:
    offset = 0
    if conversations is None:
        conversations = {}
    menus: dict[int, Menu] = {}
    while True:
        try:
            updates = telegram.call(
                "getUpdates",
                {"offset": offset, "timeout": POLL_SECONDS, "allowed_updates": ["message", "callback_query"]},
                timeout=POLL_SECONDS + 10,
            )
            if not isinstance(updates, list):
                raise ApiError("Telegram")
        except ApiError as error:
            if error.status in {401, 404}:
                LOGGER.error("Telegram отклонил токен бота.")
                return 1
            if error.status == 409:
                LOGGER.error("Telegram не может запустить polling. Проверьте webhook и другие процессы бота.")
                return 1
            LOGGER.warning("%s. Повтор через %s с.", error, error.retry_after)
            sleep(error.retry_after)
            continue

        for update in updates:
            update_id = update["update_id"]
            try:
                handle_update(telegram, chat_api_url, update, conversations, menus)
            except ApiError as error:
                LOGGER.warning("Не удалось отправить ответ. %s", error)
                if error.status == 429:
                    sleep(error.retry_after)
            offset = max(offset, update_id + 1)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv(PROJECT_ROOT / ".env", encoding="utf-8-sig")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        LOGGER.error("Укажите TELEGRAM_BOT_TOKEN в локальном .env.")
        return 1
    chat_api_url = os.getenv("CHAT_API_URL", "http://127.0.0.1:18001").strip().rstrip("/")
    if not chat_api_url.startswith(("http://", "https://")):
        LOGGER.error("CHAT_API_URL должен быть HTTP(S)-адресом FastAPI.")
        return 1
    telegram = Telegram(token)
    try:
        profile = telegram.call("getMe", {})
        if not isinstance(profile, dict) or not profile.get("username"):
            raise ApiError("Telegram")
        try:
            telegram.call("setMyCommands", {"commands": BOT_COMMANDS})
        except ApiError as error:
            LOGGER.warning("Не удалось обновить меню команд. %s", error)
        LOGGER.info("Бот @%s подключён. Ожидаю сообщения в приватном чате.", profile["username"])
        return poll(telegram, chat_api_url, TelegramConversations())
    except ApiError as error:
        LOGGER.error("Не удалось подключить бота. %s", error)
        return 1
    except KeyboardInterrupt:
        LOGGER.info("Бот остановлен.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
