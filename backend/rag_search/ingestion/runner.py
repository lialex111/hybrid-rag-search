"""End-to-end corpus ingestion entry point."""

import argparse
import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg import Connection

from rag_search import store
from rag_search.ingestion.chunking import DocumentChunk, chunk_corpus
from rag_search.ingestion.download_corpora import CORPUS_ROOT
from rag_search.ingestion.embeddings import embed_chunks


PYTHON_DOCS_ROOT = CORPUS_ROOT / "python"
POSTGRES_DOCS_ROOT = CORPUS_ROOT / "postgresql"
PYTHON_DOCS_PATTERN = re.compile(r"python-(\d+\.\d+)-docs-html")


def _python_docs() -> tuple[Path, str]:
    matches = sorted(PYTHON_DOCS_ROOT.glob("python-*-docs-html"))
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected one extracted Python HTML docs archive under "
            f"{PYTHON_DOCS_ROOT}; run python -m rag_search.ingestion.download_corpora first."
        )
    match = PYTHON_DOCS_PATTERN.fullmatch(matches[0].name)
    if match is None:
        raise RuntimeError(f"Unrecognized Python docs archive: {matches[0].name}")
    return matches[0], match.group(1)


async def _embed_and_store(
    connection: Connection,
    chunks: Sequence[DocumentChunk],
) -> int:
    stored = 0
    async for batch, vectors in embed_chunks(chunks):
        stored += store.save_document_chunks(connection, list(batch), vectors)
    return stored


def ingest_corpora(replace_existing: bool = False) -> dict[str, int]:
    python_root, python_version = _python_docs()
    if not POSTGRES_DOCS_ROOT.is_dir():
        raise FileNotFoundError(
            f"PostgreSQL docs were not found at {POSTGRES_DOCS_ROOT}; "
            "run python -m rag_search.ingestion.download_corpora first."
        )

    sources = (
        (
            "python",
            python_version,
            python_root,
        ),
        (
            "postgresql",
            "18",
            POSTGRES_DOCS_ROOT,
        ),
    )
    store.initialize_database()

    counts: dict[str, int] = {}
    with psycopg.connect(store.get_database_url()) as connection:
        if replace_existing:
            store.clear_document_chunks(connection)
        for source, version, corpus_root in sources:
            chunks = chunk_corpus(corpus_root, source=source, version=version)
            if not chunks:
                raise ValueError(f"No document chunks were produced for {source}.")
            counts[source] = asyncio.run(_embed_and_store(connection, chunks))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the documentation corpora.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help=(
            "replace all existing document chunks and embeddings; "
            "this makes embedding API calls and may incur charges"
        ),
    )
    args = parser.parse_args()
    counts = ingest_corpora(replace_existing=args.replace)
    for source, count in counts.items():
        print(f"Stored {count:,} {source} chunks.")


if __name__ == "__main__":
    main()
