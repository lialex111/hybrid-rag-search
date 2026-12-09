import asyncio
from contextlib import nullcontext
from pathlib import Path

from rag_search.ingestion import runner
from rag_search.ingestion.chunking import DocumentChunk


def test_python_docs_requires_one_extracted_archive(tmp_path, monkeypatch):
    root = tmp_path / "python"
    root.mkdir()
    docs = root / "python-3.15-docs-html"
    docs.mkdir()
    monkeypatch.setattr(runner, "PYTHON_DOCS_ROOT", root)

    assert runner._python_docs() == (docs, "3.15")


def test_embed_and_store_persists_each_completed_batch(monkeypatch):
    chunk = DocumentChunk("example", "python", "Guide", "3.15", "guide.html", 0)
    saved = []

    async def fake_embed_chunks(chunks):
        yield chunks, [[0.1] * 1536]

    monkeypatch.setattr(runner, "embed_chunks", fake_embed_chunks)
    monkeypatch.setattr(
        runner.store,
        "save_document_chunks",
        lambda _connection, chunks, vectors: saved.append((chunks, vectors)) or len(chunks),
    )

    count = asyncio.run(runner._embed_and_store(object(), [chunk]))

    assert count == 1
    assert saved == [([chunk], [[0.1] * 1536])]


def test_ingest_corpora_chunks_and_stores_each_corpus(tmp_path, monkeypatch):
    python_root = tmp_path / "python-3.15-docs-html"
    python_root.mkdir()
    postgresql_root = tmp_path / "postgresql"
    postgresql_root.mkdir()
    monkeypatch.setattr(runner, "_python_docs", lambda: (python_root, "3.15"))
    monkeypatch.setattr(runner, "POSTGRES_DOCS_ROOT", postgresql_root)
    monkeypatch.setattr(runner.store, "initialize_database", lambda: None)
    monkeypatch.setattr(runner.store, "clear_document_chunks", lambda _connection: 0)
    monkeypatch.setattr(runner.store, "get_database_url", lambda: "postgresql://test")
    monkeypatch.setattr(runner.psycopg, "connect", lambda _url: nullcontext(object()))
    chunk = DocumentChunk("example", "python", "Guide", "3.15", "guide.html", 0)
    calls = []

    def fake_chunk_corpus(root: Path, source: str, version: str):
        calls.append((root, source, version))
        return [chunk]

    async def fake_embed_and_store(_connection, chunks):
        return len(chunks)

    monkeypatch.setattr(runner, "chunk_corpus", fake_chunk_corpus)
    monkeypatch.setattr(runner, "_embed_and_store", fake_embed_and_store)

    result = runner.ingest_corpora()

    assert result == {"python": 1, "postgresql": 1}
    assert calls == [
        (python_root, "python", "3.15"),
        (postgresql_root, "postgresql", "18"),
    ]


def test_replace_mode_clears_document_chunks(tmp_path, monkeypatch):
    python_root = tmp_path / "python-3.15-docs-html"
    python_root.mkdir()
    postgresql_root = tmp_path / "postgresql"
    postgresql_root.mkdir()
    monkeypatch.setattr(runner, "_python_docs", lambda: (python_root, "3.15"))
    monkeypatch.setattr(runner, "POSTGRES_DOCS_ROOT", postgresql_root)
    monkeypatch.setattr(runner.store, "initialize_database", lambda: None)
    monkeypatch.setattr(runner.store, "get_database_url", lambda: "postgresql://test")
    monkeypatch.setattr(runner.psycopg, "connect", lambda _url: nullcontext(object()))
    cleared = []
    monkeypatch.setattr(
        runner.store,
        "clear_document_chunks",
        lambda connection: cleared.append(connection) or 0,
    )
    monkeypatch.setattr(
        runner,
        "chunk_corpus",
        lambda root, source, version: [
            DocumentChunk("text", source, "Guide", version, "guide.html", 0)
        ],
    )
    monkeypatch.setattr(
        runner,
        "_embed_and_store",
        lambda _connection, chunks: asyncio.sleep(0, result=len(chunks)),
    )

    counts = runner.ingest_corpora(replace_existing=True)

    assert counts == {"python": 1, "postgresql": 1}
    assert len(cleared) == 1
