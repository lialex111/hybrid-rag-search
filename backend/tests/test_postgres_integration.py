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


def test_global_daily_request_limit_and_utc_reset(monkeypatch):
    monkeypatch.setattr(store, "get_database_url", lambda: DATABASE_URL)
    store.initialize_database()

    with psycopg.connect(DATABASE_URL) as connection:
        original = connection.execute(
            "SELECT quota_day, request_count FROM api_daily_usage WHERE singleton = true"
        ).fetchone()
        try:
            connection.execute(
                """
                UPDATE api_daily_usage
                SET quota_day = (clock_timestamp() AT TIME ZONE 'UTC')::date,
                    request_count = %s
                WHERE singleton = true
                """,
                (store.DAILY_REQUEST_LIMIT - 1,),
            )
            connection.commit()
            assert store.reserve_daily_request() is True
            assert store.reserve_daily_request() is False

            connection.execute(
                """
                UPDATE api_daily_usage
                SET quota_day = (clock_timestamp() AT TIME ZONE 'UTC')::date - 1,
                    request_count = %s
                WHERE singleton = true
                """,
                (store.DAILY_REQUEST_LIMIT,),
            )
            connection.commit()
            assert store.reserve_daily_request() is True
            assert connection.execute(
                "SELECT request_count FROM api_daily_usage WHERE singleton = true"
            ).fetchone()[0] == 1
        finally:
            connection.execute(
                """
                UPDATE api_daily_usage
                SET quota_day = %s, request_count = %s
                WHERE singleton = true
                """,
                original,
            )
            connection.commit()
