
from dataclasses import dataclass

from qdrant_client.models import SparseVector

from retrieval.glossary import expand_text
from retrieval.embeddings import embed_query
from retrieval.sparse import embed_sparse_query


@dataclass
class PreparedQuery:
    original: str
    expanded: str
    dense: list[float]
    sparse: SparseVector


def prepare_query(query):
    original = query.strip()

    if not original:
        raise ValueError("Пустой поисковый запрос")

    expanded = expand_text(original)

    return PreparedQuery(
        original=original,
        expanded=expanded,

        dense=embed_query(
            expanded,
            prepared=True
        ),

        sparse=embed_sparse_query(
            expanded,
            prepared=True
        )
    )
