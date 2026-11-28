import unittest
from unittest.mock import patch
from uuid import uuid4

from app.chat import (
    MAX_ANSWER_SOURCES, Applicability, ChatRequest, ChatResponse, ConditionDecision, DepartmentMatch, SourceDecision, Statement,
    TurnDecision, advance_dialog, answer_permission_question, answer_question, chat, choose_sources,
    render_answer, remember_answer, resolve_department, route_turn, select_candidates,
)
from app.chat_intents import BOT_HELP
from app.dialog_store import AnsweredQuestion, Clarification, DialogState
from app.services import RagServices, SearchContext


class DialogTest(unittest.TestCase):
    def setUp(self):
        self.department_catalog = self.enterContext(patch.object(RagServices, "department_options", return_value=[]))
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

    def test_general_scope_answers_the_active_clarification(self):
        state = DialogState(
            question="Какие этапы начала проекта?", clarification_count=1,
            last_prompt="Вас интересуют этапы в целом или этапы пресейла отдельно?",
        )
        request = ChatRequest(message="Я хочу узнать этапы начала проекта в целом")
        with patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Этапы")):
            reply, state = advance_dialog(None, self.id, state, request)
        self.assertEqual(reply.status, "answer")
        self.assertTrue(state.overview)
        self.assertTrue(state.detailed)
        self.assertEqual(state.focus, request.message)

    def test_context_reply_is_used_even_when_the_pending_prompt_is_generic(self):
        state = DialogState(question="Кто назначает руководителя?", last_prompt="Какие условия важны?")
        request = ChatRequest(message="Речь о пресейле, техническая дирекция")
        with (
            patch("app.chat.model_decision") as router,
            patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Ответ")),
        ):
            result, state = advance_dialog(None, self.id, state, request)
        router.assert_not_called()
        self.assertEqual(result.status, "answer")
        self.assertEqual(state.details[0].answer, request.message)
        self.assertIn("техническая дирекция", state.department_hint)

    def test_punctuation_does_not_access_database_or_change_pending_dialog(self):
        request = ChatRequest(message="... …", conversation_id=self.id)
        with patch("app.chat.store.connect") as database:
            result = chat(request)
        database.assert_not_called()
        self.assertEqual(result.message, "")
        self.assertEqual(result.conversation_id, self.id)

    def test_unknown_parameter_with_a_request_to_explain_keeps_the_active_question(self):
        state = DialogState(question="Кто его назначает?", last_prompt="На каком этапе?", clarification_count=2)
        request = ChatRequest(message="Я не знаю, на каком этапе. Опишите, кто и когда его назначает.")
        with (
            patch("app.chat.model_decision") as router,
            patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Ответ")) as answer,
        ):
            reply, state = advance_dialog(None, self.id, state, request)
        router.assert_not_called()
        self.assertEqual(answer.call_args.args[1], "Кто его назначает?")
        self.assertEqual(state.details[0].answer, request.message)
        self.assertEqual(reply.status, "answer")

    def test_expand_answer_preserves_the_scope_and_clarifications(self):
        details = [Clarification(prompt="Какое подразделение?", answer="Техническая дирекция")]
        previous = remember_answer(
            DialogState(question="Какие этапы?", focus="Этапы пресейла отдельно",
                        department_hint="Техническая дирекция", details=details),
            ChatResponse(status="answer", message="Краткое описание"),
        )
        request = ChatRequest(message="можно более подробнее расписать?")
        with (
            patch("app.chat.model_decision") as router,
            patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Этапы")) as resolve,
        ):
            _, state = advance_dialog(None, self.id, previous, request)
        router.assert_not_called()
        self.assertEqual(resolve.call_args.args[1], "Какие этапы?")
        self.assertEqual(state.department_hint, "Техническая дирекция")
        self.assertEqual(state.details, details)
        self.assertEqual(state.focus, "Этапы пресейла отдельно")
        self.assertTrue(state.detailed)

    def test_exhaustive_point_request_returns_all_fragments_without_model(self):
        question = "Распишите все подпункты пункта 19"
        fragments = [
            {"document": "Регламент", "document_id": "example", "source_url": None, "section": "19. Риски",
             "text": f"19.{index}. Текст правила {index}", "point": f"19.{index}"}
            for index in range(1, 8)
        ]
        with (
            patch("app.chat.RagServices.section_fragments", return_value=(fragments, [])),
            patch("app.chat.model_decision") as model,
        ):
            reply = answer_question(RagServices(), question, DialogState(question=question))
        model.assert_not_called()
        self.assertEqual(reply.status, "answer")
        self.assertEqual(reply.message, "\n\n".join(fragment["text"] for fragment in fragments))
        self.assertEqual(reply.sources[0].point, "19")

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
            patch("app.chat.route_turn", return_value=TurnDecision(intent="unrelated")),
            patch("app.chat.answer_question") as search,
            patch("app.chat.store.expert_answers") as expert,
        ):
            response, _ = advance_dialog(None, self.id, DialogState(), ChatRequest(message="Какая завтра погода?"))
        self.assertEqual(response.status, "out_of_scope")
        search.assert_not_called()
        expert.assert_not_called()

    def test_intro_does_not_touch_pending_dialog_or_search(self):
        with patch("app.chat.store.connect") as database:
            response = chat(ChatRequest(message="Что ты умеешь?", conversation_id=self.id))
        database.assert_not_called()
        self.assertEqual(response.status, "out_of_scope")
        self.assertEqual(response.message, BOT_HELP)
        self.assertEqual(response.conversation_id, self.id)

    def test_a_new_topic_does_not_carry_earlier_clarifications(self):
        state = DialogState(question=self.question, last_prompt="Какой регламент?", clarification_count=1)
        state.point_documents["1.4"] = "Техническая дирекция"
        with (
            patch("app.chat.route_turn", return_value=TurnDecision(intent="new_question")),
            patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Ответ")),
        ):
            _, next_state = advance_dialog(None, self.id, state, ChatRequest(message="Кто согласует ТКП?"))
        self.assertEqual(next_state.question, "Кто согласует ТКП?")
        self.assertEqual(next_state.clarification_count, 0)
        self.assertFalse(next_state.point_documents)

    def test_independent_question_with_corporate_term_is_new_even_if_it_names_a_department(self):
        state = DialogState(question="Могу закрыть проект в системах?", last_prompt="Какое подразделение?")
        with patch("app.chat.model_decision") as model:
            decision = route_turn(RagServices(), "Кто согласует ТКП перед отправкой в дирекции ИБ?", state)
        self.assertEqual(decision.intent, "new_question")
        model.assert_not_called()

    def test_follow_up_after_answer_can_change_department(self):
        state = remember_answer(
            DialogState(question="Могу закрыть проект?", department_hint="Техническая дирекция"),
            ChatResponse(status="answer", message="Пока нельзя."),
        )
        self.assertIsInstance(state.previous, AnsweredQuestion)
        with patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Ответ")):
            _, next_state = advance_dialog(None, self.id, state, ChatRequest(message="А в ИБ?"))
        self.assertEqual(next_state.question, "Могу закрыть проект?")
        self.assertEqual(next_state.department_hint, "ИБ")
        self.assertEqual(next_state.details, [])

    def test_hesitation_and_question_about_clarification_do_not_create_ticket(self):
        state = DialogState(question=self.question, last_prompt="Какой регламент?", clarification_count=2)
        with (
            patch("app.chat.answer_question") as search,
            patch("app.chat.store.create_ticket") as ticket,
        ):
            for text in ("Почему именно проекта?", "эм"):
                response, next_state = advance_dialog(None, self.id, state, ChatRequest(message=text))
                self.assertEqual(response.status, "clarify")
                self.assertEqual(next_state.clarification_count, 2)
        search.assert_not_called()
        ticket.assert_not_called()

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
                needed="condition", clarification="Уточни, речь о поставке или об услугах?",
            )),
        ):
            result = answer_question(RagServices(), "Кто заводит заявку?", DialogState())
        self.assertEqual(result.status, "clarify")
        self.assertEqual(result.message, "Уточните, речь о поставке или об услугах?")

    def test_department_is_asked_before_a_condition_for_competing_rules(self):
        hits = SearchContext([
            {"document": "Регламент", "departments": ["Альфа"], "section": "Закрытие проекта в системах",
             "point": "1.2", "text": "Анкетирование проведено."},
            {"document": "Порядок", "departments": ["Бета"], "section": "Закрытие в учётных системах",
             "point": "2.3", "text": "Создана заявка на анкетирование."},
        ])
        with (
            patch("app.chat.RagServices.search_context", return_value=hits),
            patch("app.chat.choose_sources") as model,
        ):
            result = answer_question(RagServices(), "Акт подписан. Могу закрыть проект в системах?", DialogState())
        self.assertTrue(result.pending_department)
        self.assertEqual(result.options, ["Альфа", "Бета"])
        model.assert_not_called()

    def test_scoped_sources_require_a_department_even_without_shared_heading_terms(self):
        alpha = {"document": "Регламент", "departments": ["Альфа"], "section": "Комплектование",
                 "point": "1.2", "text": "Менеджера подключают при комплектовании."}
        beta = {"document": "Порядок", "departments": ["Бета"], "section": "Планирование",
                "point": "2.3", "text": "Менеджера подключают при планировании."}
        question = "Кто подключает менеджера и на каком шаге?"
        for hits in ([alpha], [alpha, beta]):
            with (
                self.subTest(hits=hits),
                patch("app.chat.RagServices.search_context", return_value=SearchContext(hits)),
                patch("app.chat.choose_sources") as model,
            ):
                reply = answer_question(RagServices(), question, DialogState())
                self.assertTrue(reply.pending_department)
                self.assertFalse(reply.sources)
                model.assert_not_called()

    def test_department_abbreviation_and_full_name_resolve_to_the_same_indexed_label(self):
        options = ["Дирекция ИБ", "Техническая дирекция"]
        with patch("app.chat.model_decision") as model:
            for message in ("В пресейле ИБ где файл?", "Подразделение иб", "информационная безопасность"):
                self.assertEqual(resolve_department(RagServices(), message, options), "Дирекция ИБ")
        model.assert_not_called()

    def test_department_paraphrase_is_resolved_by_model_and_validated_against_catalogue(self):
        options = ["Дирекция ИБ", "Техническая дирекция"]
        with patch("app.chat.model_decision", side_effect=[
            DepartmentMatch(department="Дирекция ИБ"), DepartmentMatch(department="Внешний исполнитель"),
        ]) as model:
            self.assertEqual(resolve_department(RagServices(), "безопасники", options), "Дирекция ИБ")
            self.assertIsNone(resolve_department(RagServices(), "закупки", options))
        self.assertEqual(model.call_args.args[3]["properties"]["department"]["enum"], [None, *options])

    def test_complete_question_survives_a_bad_router_decision_during_clarification(self):
        state = DialogState(question="Кто назначает руководителя?", last_prompt="Какое подразделение?")
        message = "В пресейле ИБ есть предварительный ответ. Где сам файл?"
        with (
            patch("app.chat.model_decision", return_value=TurnDecision(intent="unclear")),
            patch("app.chat.classify_question_domain", return_value="corporate"),
        ):
            self.assertEqual(route_turn(RagServices(), message, state).intent, "new_question")

    def test_second_intent_check_rejects_off_topic_question_and_preserves_pending_scope(self):
        state = DialogState(
            question="Кто назначает руководителя?", last_prompt="Какое подразделение?",
            pending_department=True, pending_options=["Альфа", "Бета"], clarification_count=1,
        )
        with (
            patch("app.chat.model_decision", return_value=TurnDecision(intent="new_question")),
            patch("app.chat.classify_question_domain", return_value="unrelated"),
            patch("app.chat.answer_question") as search,
        ):
            reply, next_state = advance_dialog(None, self.id, state, ChatRequest(message="Как сварить гречку?"))
        self.assertEqual(reply.status, "out_of_scope")
        self.assertEqual(next_state, state)
        search.assert_not_called()

    def test_department_reply_clears_a_stale_question_about_the_bot(self):
        state = DialogState(
            question="как дела то у тебя", last_prompt="Какое подразделение?",
            pending_department=True, pending_options=["Альфа", "Бета"], clarification_count=1,
        )
        with patch("app.chat.answer_question") as search:
            reply, next_state = advance_dialog(None, self.id, state, ChatRequest(message="Альфа"))
        self.assertEqual(reply.status, "out_of_scope")
        self.assertIsNone(next_state.question)
        search.assert_not_called()

    def test_plain_new_dialog_request_clears_the_pending_question(self):
        state = DialogState(question="Кто назначает руководителя?", last_prompt="Какое подразделение?")
        with patch("app.chat.answer_question") as search:
            reply, next_state = advance_dialog(None, self.id, state, ChatRequest(message="Я хочу задать новый вопрос"))
        search.assert_not_called()
        self.assertEqual(reply.status, "closed")
        self.assertEqual(next_state, DialogState())

    def test_explicit_comparison_can_use_named_departments(self):
        self.department_catalog.return_value = ["Альфа", "Бета"]
        hits = SearchContext([
            {"document": "Правила Альфы", "departments": ["Альфа"], "section": "Назначение",
             "point": "1.2", "text": "Назначает старший менеджер."},
            {"document": "Правила Беты", "departments": ["Бета"], "section": "Планирование",
             "point": "2.3", "text": "Назначает начальник отдела."},
        ], comparison=True)
        decision = SourceDecision(action="answer", statements=[
            Statement(text="В Альфе назначает старший менеджер.", source_ids=[1]),
            Statement(text="В Бете назначает начальник отдела.", source_ids=[2]),
        ])
        with (
            patch("app.chat.RagServices.search_context", return_value=hits),
            patch("app.chat.choose_sources", return_value=decision),
        ):
            reply = answer_question(
                RagServices(), "Сравните, кто назначает менеджера в Альфе и Бете.", DialogState(),
            )
        self.assertEqual(reply.status, "answer")
        self.assertEqual([s.departments for s in reply.sources], [["Альфа"], ["Бета"]])

    def test_unknown_department_allows_an_explicit_overview_without_using_a_turn(self):
        state = DialogState(
            question="Кто подключает менеджера?", pending_department=True,
            last_prompt="К какому подразделению относится ваш вопрос?", clarification_count=1,
        )
        with patch("app.chat.answer_question", return_value=ChatResponse(status="answer", message="Обзор")) as answer:
            retry, preserved = advance_dialog(None, self.id, state, ChatRequest(message="Не знаю"))
            self.assertEqual(preserved, state)
            self.assertIn("в целом", retry.message)
            answer.assert_not_called()
            _, updated = advance_dialog(None, self.id, state, ChatRequest(message="В целом"))
        self.assertTrue(updated.overview)
        self.assertEqual(updated.clarification_count, 1)

    def test_department_options_are_internal_and_free_text_is_accepted(self):
        state = DialogState(
            question="Могу закрыть проект?", pending_department=True,
            pending_options=["Дирекция ИБ"], last_prompt="К какому подразделению относится проект?",
        )
        internal = ChatResponse(
            status="clarify", message="К какому подразделению относится проект?",
            options=state.pending_options, pending_department=True, sources=[],
        )
        with (
            patch("app.chat.store.connect"),
            patch("app.chat.store.load_state", return_value=state),
            patch("app.chat.store.save_state") as save,
            patch("app.chat.advance_dialog", return_value=(internal, state)),
        ):
            reply = chat(ChatRequest(message="Могу закрыть проект?", conversation_id=self.id))
        self.assertIsNone(reply.options)
        self.assertIsNone(reply.choice_id)
        self.assertEqual(save.call_args.args[2].pending_options, ["Дирекция ИБ"])
        with patch("app.chat.model_decision") as model:
            decision = route_turn(RagServices(), "Отдел финансового контроля", state)
        self.assertEqual(decision.intent, "clarification_reply")
        model.assert_not_called()

    def test_named_department_excludes_the_other_department(self):
        self.department_catalog.return_value = ["Дирекция ИБ", "Тех дирекция"]
        hits = SearchContext([{
            "document": "Правила дирекции ИБ", "section": "Закрытие в системах",
            "point": "1.2", "text": "Правило ИБ.", "departments": ["Дирекция ИБ"],
        }])
        with (
            patch("app.chat.RagServices.search_context", return_value=hits) as search,
            patch("app.chat.choose_sources", return_value=SourceDecision(
                action="answer", statements=[Statement(text="Правило.", source_ids=[1])],
            )) as model,
        ):
            result = answer_question(RagServices(), "Как закрыть проект в дирекции ИБ?", DialogState())
        self.assertEqual(search.call_args.kwargs["department"], "Дирекция ИБ")
        self.assertEqual([hit["document"] for hit in model.call_args.args[2]], ["Правила дирекции ИБ"])
        self.assertEqual(result.sources[0].point, "1.2")

    def test_explicit_unknown_department_does_not_return_a_section_or_point(self):
        self.department_catalog.return_value = ["Дирекция ИБ"]
        with (
            patch("app.chat.resolve_department") as model,
            patch("app.chat.RagServices.section_fragments") as section,
            patch("app.chat.RagServices.search_context") as search,
        ):
            for question in (
                "Покажите полностью раздел 34 подразделения Неведомый центр",
                "Что написано в пункте 25.1 подразделения Неведомый центр?",
            ):
                result = answer_question(RagServices(), question, DialogState())
                self.assertEqual(result.status, "no_info")
                self.assertFalse(result.sources)
        section.assert_not_called()
        search.assert_not_called()
        model.assert_not_called()

    def test_answer_can_include_one_three_or_five_sources(self):
        candidates = select_candidates([
            {"document": "Регламент", "section": None, "point": str(i), "text": "Правило."}
            for i in range(MAX_ANSWER_SOURCES + 1)
        ])
        for count in (1, 3, MAX_ANSWER_SOURCES):
            with self.subTest(count=count):
                reply = render_answer(
                    SearchContext([]), candidates,
                    [Statement(text="Вывод.", source_ids=list(range(1, count + 1)))],
                )
                self.assertEqual(len(reply.sources), count)
        with patch("app.chat.model_decision", return_value=SourceDecision(action="answer", statements=[
            Statement(text="Вывод", source_ids=list(range(1, MAX_ANSWER_SOURCES + 1))),
            Statement(text="Другой вывод", source_ids=[MAX_ANSWER_SOURCES + 1]),
        ])):
            with self.assertRaisesRegex(ValueError, "лимит источников"):
                choose_sources("http://localhost", "Вопрос", candidates, comparison=False)

    def test_negative_reply_to_grounded_required_condition_is_an_answer(self):
        candidates = select_candidates([{
            "document": "Регламент", "section": "Закрытие", "point": "1.2",
            "text": "Обязательное условие. Проведено анкетирование заказчика.",
        }])
        with patch("app.chat.model_decision", return_value=ConditionDecision(
            outcome="missing", text="Проведено анкетирование заказчика", source_ids=[1],
        )) as model:
            first = answer_permission_question(RagServices(), "Могу закрыть проект?", DialogState(),
                                               SearchContext([]), candidates)
            final = answer_permission_question(
                RagServices(), "Могу закрыть проект?",
                DialogState(pending_condition=first.pending_condition, last_reply="Нет"),
                SearchContext([]), candidates,
            )
        self.assertEqual(first.status, "clarify")
        self.assertEqual(final.status, "answer")
        self.assertIn("Пока нельзя", final.message)
        self.assertEqual([source.point for source in final.sources], ["1.2"])
        model.assert_called_once()
