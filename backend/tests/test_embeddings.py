import asyncio
import time
from types import SimpleNamespace

import pytest

from rag_search.ingestion import embeddings
from rag_search.ingestion.chunking import DocumentChunk


def test_embed_chunks_yields_matching_batches_and_vectors(monkeypatch):
    chunks = [
        DocumentChunk(text, "python", "Guide", "3.15", "a.html", index)
        for index, text in enumerate(("first", "second", "third"))
    ]

    delays = {"first": 0.03, "second": 0.01, "third": 0.0}

    def fake_call_embeddings(texts, _model, _dimensions):
        time.sleep(delays[texts[0]])
        return SimpleNamespace(vectors=[[float(len(texts[0]))]])

    monkeypatch.setattr(
        embeddings,
        "call_embeddings",
        fake_call_embeddings,
    )

    async def collect():
        return [
            (batch[0].text, vectors[0][0])
            async for batch, vectors in embeddings.embed_chunks(
                chunks,
                batch_size=1,
                max_concurrency=3,
            )
        ]

    results = asyncio.run(collect())

    assert dict(results) == {"first": 5.0, "second": 6.0, "third": 5.0}


def test_batched_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        embeddings.batched([], 0)
