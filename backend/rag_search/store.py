"""PostgreSQL + pgvector storage for document chunks."""

from typing import Iterator

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row

from rag_search.config import get_settings
from rag_search.ingestion.chunking import DocumentChunk
from rag_search.ingestion.embeddings import EMBEDDING_DIMENSIONS
from rag_search.retrieval.filters import RetrievalFilters


DAILY_REQUEST_LIMIT = 100


def get_database_url() -> str:
    database_url = get_settings().database_url
    if database_url is None or not database_url.get_secret_value().strip():
        raise RuntimeError(
            "DATABASE_URL is missing. Set it in the repository-root .env "
            "file or the environment."
        )
    return database_url.get_secret_value()


def initialize_database() -> None:
    with psycopg.connect(get_database_url()) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                section TEXT NOT NULL,
                version TEXT NOT NULL,
                path TEXT NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                embedding vector({EMBEDDING_DIMENSIONS}),
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (source, version, path, chunk_index)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw
            ON document_chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS api_daily_usage (
                singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
                quota_day date,
                request_count integer NOT NULL CHECK (request_count >= 0)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO api_daily_usage (singleton, quota_day, request_count)
            VALUES (true, NULL, 0)
            ON CONFLICT (singleton) DO NOTHING
            """
        )


def reserve_daily_request() -> bool:
    with psycopg.connect(
        get_database_url(),
        connect_timeout=10,
        autocommit=True,
    ) as connection:
        row = connection.execute(
            """
            INSERT INTO api_daily_usage AS usage_row (
                singleton, quota_day, request_count
            )
            VALUES (
                true,
                (clock_timestamp() AT TIME ZONE 'UTC')::date,
                1
            )
            ON CONFLICT (singleton) DO UPDATE
            SET quota_day = EXCLUDED.quota_day,
                request_count = CASE
                    WHEN usage_row.quota_day IS DISTINCT FROM EXCLUDED.quota_day
                        THEN 1
                    ELSE usage_row.request_count + 1
                END
            WHERE usage_row.quota_day IS DISTINCT FROM EXCLUDED.quota_day
               OR usage_row.request_count < %s
            RETURNING singleton
            """,
            (DAILY_REQUEST_LIMIT,),
        ).fetchone()
    return row is not None


def get_connection() -> Iterator[Connection]:
    with psycopg.connect(get_database_url(), row_factory=dict_row) as connection:
        yield connection


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(str(value) for value in vector) + "]"


def save_document_chunks(
    connection: Connection,
    chunks: list[DocumentChunk],
    vectors: list[list[float]],
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("Chunk and embedding counts must match.")

    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO document_chunks (
                id, text, source, section, version, path, chunk_index, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (source, version, path, chunk_index)
            DO UPDATE SET
                id = EXCLUDED.id,
                text = EXCLUDED.text,
                section = EXCLUDED.section,
                embedding = EXCLUDED.embedding
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.text,
                    chunk.source,
                    chunk.section,
                    chunk.version,
                    chunk.path,
                    chunk.chunk_index,
                    _vector_literal(vector),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
    return len(chunks)


def load_document_chunks() -> list[DocumentChunk]:
    with psycopg.connect(get_database_url(), row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT text, source, section, version, path, chunk_index
            FROM document_chunks
            ORDER BY source, version, path, chunk_index
            """
        ).fetchall()
    return [
        DocumentChunk(
            text=row["text"],
            source=row["source"],
            section=row["section"],
            version=row["version"],
            path=row["path"],
            chunk_index=row["chunk_index"],
        )
        for row in rows
    ]


def clear_document_chunks(connection: Connection) -> int:
    cursor = connection.execute("DELETE FROM document_chunks")
    return cursor.rowcount


def search_similar_chunks(
    connection: Connection,
    vector: list[float],
    limit: int = 5,
    filters: RetrievalFilters | None = None,
) -> list[dict[str, object]]:
    if len(vector) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Query embedding must have {EMBEDDING_DIMENSIONS} dimensions."
        )
    if limit <= 0:
        raise ValueError("limit must be positive.")

    vector_value = _vector_literal(vector)
    conditions = ["embedding IS NOT NULL"]
    filter_values: list[str] = []
    if filters is not None and filters.is_active:
        for column in ("source", "section", "version"):
            value = getattr(filters, column)
            if value is not None:
                conditions.append(f"{column} = %s")
                filter_values.append(value)
    where_clause = " AND ".join(conditions)
    with connection.cursor() as cursor:
        if filters is not None and filters.is_active:
            # Keep HNSW scanning until enough rows survive the filter.
            cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
        cursor.execute(
            f"""
            SELECT id, text, source, section, version, path,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            WHERE {where_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vector_value, *filter_values, vector_value, limit),
        )
        return list(cursor.fetchall())
