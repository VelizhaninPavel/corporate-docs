import unittest
from unittest.mock import Mock, patch

from app.ingest import DocumentScope, ScopeEvidence, infer_departments
from app.regulations import Fragment


class DocumentScopeTest(unittest.TestCase):
    def test_infers_new_department_from_file_title_and_rejects_unsupported_name(self):
        services = Mock(indexed_departments=Mock(return_value=None))
        fragment = Fragment("Проектная деятельность ЦАРС.docx", None, None, "Порядок назначения исполнителей.")
        result = DocumentScope(departments=[
            ScopeEvidence(name="ЦАРС", excerpt=1, quote="Проектная деятельность ЦАРС"),
            ScopeEvidence(name="Отдел финансов", excerpt=1, quote="Отдел финансов"),
            ScopeEvidence(name="Производственный центр", excerpt=1, quote="ЦАРС"),
        ])
        with patch("app.ingest.model_decision", return_value=result):
            departments, revision = infer_departments(
                services, "document:1", fragment.document, "Проектная деятельность ЦАРС", [fragment],
            )
        self.assertEqual(departments, ("ЦАРС",))
        services.indexed_departments.assert_called_once_with("document:1", revision)

    def test_reuses_indexed_empty_scope_without_calling_the_model(self):
        services = Mock(indexed_departments=Mock(return_value=()))
        fragment = Fragment("Общий порядок.pdf", None, None, "Правила для всех сотрудников.")
        with patch("app.ingest.model_decision") as model:
            departments, _ = infer_departments(
                services, "document:2", fragment.document, "Общий порядок", [fragment],
            )
        model.assert_not_called()
        self.assertEqual(departments, ())

    def test_a_department_mentioned_as_a_participant_is_not_a_scope(self):
        services = Mock(indexed_departments=Mock(return_value=None))
        fragment = Fragment(
            "График согласования.pdf", None, None,
            "Документ применяется в Управлении логистики. Департамент финансов согласует бюджет.",
        )
        result = DocumentScope(departments=[
            ScopeEvidence(name="Управление логистики", excerpt=2, quote="Управлении логистики"),
            ScopeEvidence(name="Департамент финансов", excerpt=2, quote="Департамент финансов"),
        ])
        with patch("app.ingest.model_decision", return_value=result):
            departments, _ = infer_departments(services, "document:3", fragment.document, "График", [fragment])
        self.assertEqual(departments, ("Управление логистики",))
