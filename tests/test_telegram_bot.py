import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from app.chat_intents import BOT_HELP, BOT_INTRO
from app.telegram_bot import ApiError, STALE_MENU, handle_update, main, message_chunks, poll, post_json


def message_update(text: str, *, chat_type: str = "private") -> dict:
    return {"message": {"chat": {"id": 123, "type": chat_type}, "text": text}}


class TelegramBotTest(unittest.TestCase):
    api_url = "http://127.0.0.1:18001"

    def setUp(self):
        self.conversations = {}

    def test_forwards_question_and_displays_source(self):
        telegram = Mock()
        result = {
            "status": "answer",
            "message": "TPS возвращает заявку на доработку.",
            "sources": [{"document": "Техническая дирекция", "point": "2.6", "source_url": "https://example.org/rule"}],
        }
        with patch("app.telegram_bot.post_json", return_value=result) as request:
            handle_update(telegram, self.api_url, message_update("  Что делает TPS?  "), self.conversations)
        self.assertEqual(request.call_args.args, (f"{self.api_url}/chat", {"message": "Что делает TPS?"}))
        chat_id, text = telegram.send.call_args.args
        self.assertEqual(chat_id, 123)
        self.assertIn("TPS возвращает заявку", text)
        self.assertIn("[1] Техническая дирекция, п. 2.6", text)
        self.assertIn("https://example.org/rule", text)

    def test_start_is_local_and_group_messages_are_ignored(self):
        telegram = Mock()
        with patch("app.telegram_bot.post_json") as request:
            handle_update(telegram, self.api_url, message_update("/start"), self.conversations)
            handle_update(telegram, self.api_url, message_update("Вопрос", chat_type="group"), self.conversations)
        request.assert_not_called()
        telegram.send.assert_called_once()
        telegram.send.assert_called_once_with(123, BOT_INTRO)

    def test_ignores_punctuation_without_calling_backend_or_sending_a_reply(self):
        telegram = Mock()
        self.conversations[123] = "existing-dialog"
        with patch("app.telegram_bot.post_json") as request:
            for text in ("...", "…", "?!", "🙂"):
                handle_update(telegram, self.api_url, message_update(text), self.conversations)
        request.assert_not_called()
        telegram.send.assert_not_called()
        self.assertEqual(self.conversations[123], "existing-dialog")

    def test_greetings_and_capabilities_bypass_fastapi(self):
        for text in ("привет", "Что ты умеешь?", "Добрый день! А что вы можете делать?", "Чем можете помочь?"):
            with self.subTest(text=text), patch("app.telegram_bot.post_json") as request:
                telegram = Mock()
                handle_update(telegram, self.api_url, message_update(text), self.conversations)
                request.assert_not_called()
                telegram.send.assert_called_once_with(123, BOT_INTRO if text == "привет" else BOT_HELP)

    def test_asks_which_question_to_send_and_gets_an_example(self):
        telegram = Mock()
        with patch("app.telegram_bot.post_json") as request:
            handle_update(telegram, self.api_url, message_update("Какой вопрос можно задать?"), self.conversations)
        request.assert_not_called()
        telegram.send.assert_called_once_with(123, BOT_HELP)

    def test_greeting_with_an_actual_question_still_reaches_fastapi(self):
        telegram = Mock()
        text = "Привет! Что делает TPS, если для РТЗ не хватает документов?"
        with patch("app.telegram_bot.post_json", return_value={"status": "answer", "message": "Ответ"}) as request:
            handle_update(telegram, self.api_url, message_update(text), self.conversations)
        self.assertEqual(request.call_args.args[1], {"message": text})

    def test_colloquial_small_talk_is_handled_without_search(self):
        telegram = Mock()
        with patch("app.telegram_bot.post_json") as request:
            handle_update(telegram, self.api_url, message_update("как дела то у тебя"), self.conversations)
        request.assert_not_called()
        telegram.send.assert_called_once_with(123, BOT_INTRO)

    def test_sticker_and_clarification_use_formal_address(self):
        telegram = Mock()
        with patch("app.telegram_bot.post_json") as request:
            handle_update(telegram, self.api_url, {
                "message": {"chat": {"id": 123, "type": "private"}, "sticker": {"emoji": "🙂"}},
            }, self.conversations)
        request.assert_not_called()
        telegram.send.assert_called_once_with(123, "Пожалуйста, отправьте вопрос текстом.")
        with patch("app.telegram_bot.post_json", return_value={
            "status": "clarify", "message": "Уточни, к какой дирекции относится проект.",
        }):
            handle_update(telegram, self.api_url, message_update("Кто отвечает за проект?"), self.conversations)
        self.assertEqual(telegram.send.call_args.args[1],
                         "Уточните, к какой дирекции относится проект.")

    def test_backend_failure_returns_a_retry_message(self):
        telegram = Mock()
        with (
            patch("app.telegram_bot.post_json", side_effect=ApiError("FastAPI", 503)),
            self.assertLogs("app.telegram_bot", level="WARNING"),
        ):
            handle_update(telegram, self.api_url, message_update("Что делает TPS?"), self.conversations)
        self.assertIn("Попробуйте задать вопрос ещё раз.", telegram.send.call_args.args[1])

    def test_transport_error_does_not_expose_token(self):
        token = "12345:fake-test-token"
        with (
            patch("app.telegram_bot.urlopen", side_effect=URLError(f"Problem with {token}")),
            self.assertRaises(ApiError) as failure,
        ):
            post_json(f"https://api.telegram.org/bot{token}/getMe", {}, service="Telegram", timeout=1)
        self.assertNotIn(token, str(failure.exception))

    def test_long_reply_respects_telegram_text_limit(self):
        text = "Правило 🚀 " * 1000
        chunks = list(message_chunks(text))
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk.encode("utf-16-le")) // 2 <= 4000 for chunk in chunks))

    def test_poll_confirms_processed_update_and_stops_on_conflict(self):
        telegram = Mock()
        update = {"update_id": 41, **message_update("/start")}
        telegram.call.side_effect = [[update], ApiError("Telegram", 409)]
        with self.assertLogs("app.telegram_bot", level="ERROR"):
            self.assertEqual(poll(telegram, self.api_url), 1)
        self.assertEqual(telegram.call.call_args_list[0].args[1]["offset"], 0)
        self.assertEqual(telegram.call.call_args_list[1].args[1]["offset"], 42)
        telegram.send.assert_called_once()

    def test_follow_up_uses_same_conversation_and_new_discards_it(self):
        telegram = Mock()
        replies = [
            {"status": "clarify", "message": "К какому подразделению относится проект?", "conversation_id": "session-1"},
            {"status": "clarify", "message": "Проведено ли анкетирование?", "conversation_id": "session-1"},
            {"status": "answer", "message": "Проект закрывать рано.", "conversation_id": "session-1"},
        ]
        with patch("app.telegram_bot.post_json", side_effect=replies) as request:
            for text in ("Могу закрыть проект?", "Техническая дирекция", "Нет", "/new"):
                handle_update(telegram, self.api_url, message_update(text), self.conversations)
        self.assertEqual([call.args[1] for call in request.call_args_list], [
            {"message": "Могу закрыть проект?"},
            {"message": "Техническая дирекция", "conversation_id": "session-1"},
            {"message": "Нет", "conversation_id": "session-1"},
        ])
        self.assertNotIn(123, self.conversations)

    def test_all_cited_sources_are_displayed(self):
        telegram = Mock()
        reply = {"status": "answer", "message": "Сводка правил", "sources": [
            {"document": "Регламент", "point": str(number)} for number in range(1, 6)
        ]}
        with patch("app.telegram_bot.post_json", return_value=reply):
            handle_update(telegram, self.api_url, message_update("Сводка правил"), self.conversations)
        text = telegram.send.call_args.args[1]
        self.assertIn("[3] Регламент, п. 3", text)
        self.assertIn("[5] Регламент, п. 5", text)

    def test_inline_clarification_sends_choice_and_disables_old_buttons(self):
        telegram = Mock()
        telegram.send.return_value = 10
        menus = {}
        choice_id = "8da30849-e72f-4528-a300-bc9002d1b789"
        replies = [
            {"status": "clarify", "message": "Какой регламент?", "conversation_id": "session",
             "choice_id": choice_id, "options": ["Регламент А", "Регламент Б"]},
            {"status": "answer", "message": "Ответ", "conversation_id": "session"},
        ]
        with patch("app.telegram_bot.post_json", side_effect=replies) as request:
            handle_update(telegram, self.api_url, message_update("Вопрос"), self.conversations, menus)
            keyboard = telegram.send.call_args.kwargs["reply_markup"]["inline_keyboard"]
            self.assertEqual(telegram.send.call_args.args[1], "Какой регламент?")
            data = keyboard[1][0]["callback_data"]
            self.assertLessEqual(len(data.encode("utf-8")), 64)
            callback = {"callback_query": {"id": "click", "from": {"id": 123}, "data": data,
                                           "message": {"message_id": 10, "chat": {"id": 123, "type": "private"}}}}
            handle_update(telegram, self.api_url, callback, self.conversations, menus)
            self.assertEqual(request.call_args.args[1], {
                "message": "Регламент Б", "conversation_id": "session", "expected_choice_id": choice_id,
            })
            handle_update(telegram, self.api_url, callback, self.conversations, menus)
        self.assertEqual(request.call_count, 2)
        self.assertNotIn(123, menus)
        self.assertEqual(telegram.call.call_args_list[0].args, ("answerCallbackQuery", {"callback_query_id": "click"}))
        self.assertEqual(telegram.call.call_args_list[1].args[0], "editMessageReplyMarkup")
        self.assertEqual(telegram.call.call_args.args[1]["text"], STALE_MENU)

    def test_consent_buttons_use_explicit_api_actions(self):
        for index, action in enumerate(("confirm_escalation", "decline_escalation")):
            with self.subTest(action=action):
                telegram = Mock()
                telegram.send.return_value = 44
                menus = {}
                with patch("app.telegram_bot.post_json", side_effect=[
                    {"status": "offer_escalation", "message": "Передать?", "conversation_id": "session", "choice_id": "offer"},
                    {"status": "closed", "message": "Готово", "conversation_id": "session"},
                ]) as request:
                    handle_update(telegram, self.api_url, message_update("Вопрос"), self.conversations, menus)
                    keyboard = telegram.send.call_args.kwargs["reply_markup"]["inline_keyboard"]
                    self.assertEqual([row[0]["text"] for row in keyboard], ["Передать вопрос?", "Отмена"])
                    handle_update(telegram, self.api_url, {"callback_query": {
                        "id": "click", "from": {"id": 123}, "data": keyboard[index][0]["callback_data"],
                        "message": {"message_id": 44, "chat": {"id": 123, "type": "private"}},
                    }}, self.conversations, menus)
                self.assertEqual(request.call_args.args[1], {
                    "action": action, "conversation_id": "session", "expected_choice_id": "offer",
                })

    def test_startup_registers_start_in_the_command_menu(self):
        telegram = Mock()
        telegram.call.side_effect = [{"username": "test_bot"}, True]
        with (
            patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "fake-test-token"}),
            patch("app.telegram_bot.load_dotenv"),
            patch("app.telegram_bot.Telegram", return_value=telegram),
            patch("app.telegram_bot.poll", return_value=0),
        ):
            self.assertEqual(main(), 0)
        method, payload = telegram.call.call_args.args
        self.assertEqual(method, "setMyCommands")
        self.assertIn("start", [command["command"] for command in payload["commands"]])
