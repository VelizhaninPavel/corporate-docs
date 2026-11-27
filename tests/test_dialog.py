import unittest
from unittest.mock import patch
from uuid import uuid4

from app.chat import Applicability, ChatRequest, ChatResponse, SourceDecision, Statement, advance_dialog, answer_question
from app.dialog_store import DialogState
from app.services import RagServices, SearchContext


class DialogTest(unittest.TestCase):
    def setUp(self):
        self.id = uuid4()
        self.question = "Что написано в пункте 1.4?"
        self.initial = ChatRequest(message=self.question)
        self.choice = ChatResponse(
            status="clarify", message="Какой регламент?",
            options=["Услуги", "Технической дирекции"], pending_point="1.4",
        )

    def test_selection_updates_original_question(self):
        with patch("app.chat.answer_question", return_value=self.choice):
            response, state = advance_dialog(None, self.id, DialogState(), self.initial)
        self.assertEqual(response.status, "clarify")
        self.assertEqual(state.clarification_count, 1)
        with patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Правило")) as resolve:
            response, state = advance_dialog(None, self.id, state, ChatRequest(message="Техническая дирекция"))
        self.assertEqual(response.status, "answer")
        self.assertEqual(resolve.call_args.args[1], self.question)
        self.assertEqual(state.point_documents, {"1.4": "Технической дирекции"})

    def test_two_clarifications_then_offer_without_creating_ticket(self):
        state = DialogState()
        with (
            patch("app.chat.answer_question", return_value=self.choice),
            patch("app.chat.store.expert_answers", return_value=[]),
            patch("app.chat.store.create_ticket") as create,
        ):
            first, state = advance_dialog(None, self.id, state, self.initial)
            second, state = advance_dialog(None, self.id, state, ChatRequest(message="Не знаю"))
            final, state = advance_dialog(None, self.id, state, ChatRequest(message="Не знаю"))
        self.assertEqual([first.status, second.status, final.status], ["clarify", "clarify", "offer_escalation"])
        self.assertEqual(state.clarification_count, 2)
        create.assert_not_called()

    def test_consent_is_explicit_and_repeat_confirmation_is_idempotent(self):
        state = DialogState(question=self.question, awaiting_consent=True)
        with patch("app.chat.store.create_ticket") as create:
            response, state = advance_dialog(None, self.id, state, ChatRequest(message="Да"))
            repeated, _ = advance_dialog(
                None, self.id, state, ChatRequest(conversation_id=self.id, action="confirm_escalation"),
            )
        self.assertEqual(response.status, "ticket_created")
        self.assertEqual(response.ticket_id, repeated.ticket_id)
        self.assertEqual(create.call_args.args[3].question, self.question)
        create.assert_called_once()

    def test_out_of_scope_does_not_offer_mail(self):
        with (
            patch("app.chat.answer_question", return_value=ChatResponse(status="out_of_scope", message="Вне темы")),
            patch("app.chat.store.expert_answers") as expert,
        ):
            response, _ = advance_dialog(None, self.id, DialogState(), ChatRequest(message="Какая завтра погода?"))
        self.assertEqual(response.status, "out_of_scope")
        expert.assert_not_called()

    def test_search_uses_the_confirmed_document(self):
        services = RagServices()
        hits = [
            {"document": "Услуги", "fragment_id": "a", "text": "1.4. Первое правило"},
            {"document": "Технической дирекции", "fragment_id": "b", "text": "1.4. Второе правило"},
        ]
        with (
            patch.object(services, "check_search_collection"),
            patch.object(services, "find_point", return_value=hits),
        ):
            result = services.search_context(self.question, point_documents={"1.4": "Технической дирекции"})
        self.assertEqual([hit["fragment_id"] for hit in result.hits], ["b"])

    def test_conditional_answer_can_become_a_model_clarification(self):
        hits = SearchContext([
            {"document": "Порядок поставки", "section": None, "point": "1.2", "text": "Первое правило."},
            {"document": "Порядок услуг", "section": None, "point": "2.3", "text": "Второе правило."},
        ])
        choice = SourceDecision(action="answer", statements=[Statement(text="Два варианта", source_ids=[1, 2])])
        with (
            patch("app.chat.RagServices.search_context", return_value=hits),
            patch("app.chat.choose_sources", return_value=choice),
            patch("app.chat.check_applicability", return_value=Applicability(
                needed="condition", clarification="Речь о поставке или об услугах?",
            )),
        ):
            result = answer_question(RagServices(), "Кто заводит заявку?", DialogState())
        self.assertEqual(result.status, "clarify")
        self.assertEqual(result.message, "Речь о поставке или об услугах?")
