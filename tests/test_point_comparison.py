import unittest
from unittest.mock import patch

from app.chat import SourceDecision, Statement, answer_question
from app.dialog_store import DialogState
from app.services import RagServices, SearchContext


def hit(document, point, *, requested=False):
    return {
        "document": document,
        "document_id": document,
        "section": None,
        "point": point,
        "text": f"{point}. Правило в документе «{document}».",
        "fragment_id": f"{document}-{point}",
        "requested_point": requested,
    }


class PointComparisonTest(unittest.TestCase):
    def setUp(self):
        self.services = RagServices()
        self.first = hit("Регламент Альфа", "1.4", requested=True)
        self.other_same_number = hit("Регламент Бета", "1.4", requested=True)
        self.other_rule = hit("Регламент Бета", "6.1")
        self.question = "Сравни п. 1.4 Альфы с правилами Беты по расчёту."

    def test_exact_number_is_scoped_to_named_document(self):
        with (
            patch.object(self.services, "check_search_collection"),
            patch.object(self.services, "find_point", return_value=[self.first, self.other_same_number]) as exact,
            patch.object(self.services, "hybrid_search") as hybrid,
        ):
            context = self.services.search_context("Покажи пункт 1.4 Альфы.")
        self.assertTrue(context.point_lookup)
        self.assertEqual(context.hits, [self.first])
        self.assertEqual(exact.call_args.args[0], "1.4")
        hybrid.assert_not_called()

    def test_exact_number_can_end_with_a_period(self):
        with (
            patch.object(self.services, "check_search_collection"),
            patch.object(self.services, "find_point", return_value=[self.first]) as exact,
        ):
            context = self.services.search_context("Покажи пункт 1.4.")
        self.assertTrue(context.point_lookup)
        self.assertEqual(context.hits, [self.first])
        self.assertEqual(exact.call_args.args[0], "1.4")

    def test_ambiguous_number_returns_options(self):
        with (
            patch.object(self.services, "check_search_collection"),
            patch.object(self.services, "find_point", return_value=[self.first, self.other_same_number]),
            patch.object(self.services, "hybrid_search") as hybrid,
        ):
            context = self.services.search_context("Что написано в пункте 1.4?")
        self.assertEqual(context.ambiguous_point, "1.4")
        self.assertEqual(context.document_options, ["Регламент Альфа", "Регламент Бета"])
        hybrid.assert_not_called()

    def test_comparison_searches_other_clause_without_point_filter(self):
        with (
            patch.object(self.services, "check_search_collection"),
            patch.object(self.services, "find_point", return_value=[self.first, self.other_same_number]),
            patch.object(self.services, "hybrid_search", return_value=[self.other_rule]) as hybrid,
        ):
            context = self.services.search_context(self.question)
        self.assertEqual(hybrid.call_args.args[0], "правилами Беты по расчёту.")
        self.assertFalse(any(item["key"] == "point" for item in hybrid.call_args.args[1]))
        self.assertEqual(context.hits, [self.first, self.other_rule])

    def test_chat_lists_each_cited_source_and_checks_both_sides(self):
        context = SearchContext(
            [self.first, self.other_rule], comparison=True, comparison_documents={"Регламент Бета"},
            requested_points={("Регламент Альфа", "1.4")},
        )
        statements = [Statement(text="Правило Альфы", source_ids=[1]),
                      Statement(text="Правило Беты", source_ids=[2])]
        with (
            patch("app.chat.RagServices.search_context", return_value=context),
            patch("app.chat.choose_sources", side_effect=[
                SourceDecision(action="answer", statements=statements),
                SourceDecision(action="answer", statements=statements[:1]),
            ]),
        ):
            answer = answer_question(self.services, self.question, DialogState())
            partial = answer_question(self.services, self.question, DialogState())
        self.assertEqual(answer.status, "answer")
        self.assertEqual([source.point for source in answer.sources], ["1.4", "6.1"])
        self.assertEqual(answer.message, "Правило Альфы [1]\nПравило Беты [2]")
        self.assertEqual(partial.status, "no_info")


if __name__ == "__main__":
    unittest.main()
