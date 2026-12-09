"""Round-trip against a real pgvector database (skipped unless TEST_DATABASE_URL is set)."""

import os
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import dict_row

from rag_search import store
from rag_search.retrieval.filters import RetrievalFilters
from tests.helpers import make_chunk


DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="Set TEST_DATABASE_URL to run PostgreSQL integration tests.",
)


def test_chunks_round_trip_and_vector_search_respects_filters(monkeypatch):
    monkeypatch.setattr(store, "get_database_url", lambda: DATABASE_URL)
    store.initialize_database()
    marker = f"integration-{uuid4().hex}"
    python_chunk = make_chunk(0, path=f"{marker}/a.html", text=f"{marker} python")
    postgres_chunk = make_chunk(
        1,
        source="postgresql",
        version="18",
        path=f"{marker}/b.html",
        text=f"{marker} postgres",
    )
    near = [1.0] + [0.0] * 1535
    far = [0.0, 1.0] + [0.0] * 1534

    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as connection:
        try:
            store.save_document_chunks(connection, [python_chunk, postgres_chunk], [near, far])

            unfiltered = store.search_similar_chunks(connection, near, limit=100)
            ids = [row["id"] for row in unfiltered]
            assert ids.index(python_chunk.chunk_id) < ids.index(postgres_chunk.chunk_id)

            filtered = store.search_similar_chunks(
                connection,
                near,
                limit=100,
                filters=RetrievalFilters(source="postgresql", section=None, version="18"),
            )
            filtered_ids = {row["id"] for row in filtered}
            assert postgres_chunk.chunk_id in filtered_ids
            assert python_chunk.chunk_id not in filtered_ids
        finally:
            connection.rollback()

    loaded_ids = {chunk.chunk_id for chunk in store.load_document_chunks()}
    assert python_chunk.chunk_id not in loaded_ids
