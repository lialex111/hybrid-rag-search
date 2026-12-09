"""Embedding generation and pgvector storage."""

import asyncio
from collections.abc import AsyncIterator, Sequence

from rag_search.ingestion.chunking import DocumentChunk
from rag_search.providers import call_embeddings


EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
EMBEDDING_BATCH_SIZE = 100
MAX_CONCURRENT_EMBEDDING_CALLS = 4
EMBEDDING_PRICE_PER_MILLION_TOKENS = 0.02


def batched(
    items: Sequence[DocumentChunk],
    batch_size: int,
) -> list[Sequence[DocumentChunk]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [items[start:start + batch_size] for start in range(0, len(items), batch_size)]


async def embed_chunks(
    chunks: Sequence[DocumentChunk],
    batch_size: int = EMBEDDING_BATCH_SIZE,
    max_concurrency: int = MAX_CONCURRENT_EMBEDDING_CALLS,
) -> AsyncIterator[tuple[Sequence[DocumentChunk], list[list[float]]]]:
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive")

    batches = batched(chunks, batch_size)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def embed_batch(
        batch: Sequence[DocumentChunk],
    ) -> tuple[Sequence[DocumentChunk], list[list[float]]]:
        async with semaphore:
            result = await asyncio.to_thread(
                call_embeddings,
                [chunk.text for chunk in batch],
                EMBEDDING_MODEL,
                EMBEDDING_DIMENSIONS,
            )
        if len(result.vectors) != len(batch):
            raise ValueError("Embedding provider returned an unexpected vector count.")
        return batch, result.vectors

    batch_iterator = iter(batches)
    pending: set[asyncio.Task[tuple[Sequence[DocumentChunk], list[list[float]]]]] = set()

    def schedule_batch() -> bool:
        try:
            batch = next(batch_iterator)
        except StopIteration:
            return False
        pending.add(asyncio.create_task(embed_batch(batch)))
        return True

    for _ in range(max_concurrency):
        if not schedule_batch():
            break

    try:
        while pending:
            completed, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in completed:
                yield task.result()
            for _ in completed:
                schedule_batch()
    finally:
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
