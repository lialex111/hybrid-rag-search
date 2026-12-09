from typing import cast

import psycopg

from rag_search import store
from rag_search.retrieval.filters import RetrievalFilters


class _Cursor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, params=None):
        self.calls.append((query, params))

    def fetchall(self):
        return []


class _Connection:
    def __init__(self) -> None:
        self.test_cursor = _Cursor()

    def cursor(self):
        return self.test_cursor


def test_vector_search_applies_filters_and_hnsw_iterative_scan():
    connection = _Connection()
    filters = RetrievalFilters(
        source="postgresql",
        section=None,
        version="18",
    )
    vector = [0.1] * 1536

    results = store.search_similar_chunks(
        cast(psycopg.Connection, connection),
        vector,
        filters=filters,
    )

    assert results == []
    assert connection.test_cursor.calls[0] == (
        "SET LOCAL hnsw.iterative_scan = 'strict_order'",
        None,
    )
    query, params = connection.test_cursor.calls[1]
    assert "WHERE embedding IS NOT NULL AND source = %s AND version = %s" in query
    assert params == (
        "[" + ",".join(str(value) for value in vector) + "]",
        "postgresql",
        "18",
        "[" + ",".join(str(value) for value in vector) + "]",
        5,
    )
