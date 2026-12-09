"""In-memory BM25 indexing and result mappings."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

import bm25s

from rag_search.ingestion.chunking import DocumentChunk


BM25_STOPWORDS = "english_plus"


def _is_searchable_chunk(chunk: DocumentChunk) -> bool:
    path = PurePosixPath(chunk.path.lower())
    filename = path.name
    return not (
        filename == "contents.html"
        or filename == "bookindex.html"
        or filename.startswith("genindex")
        or filename == "changelog.html"
        or "whatsnew" in path.parts
    )


def tokenize(text: str) -> list[str]:
    return re.findall(r"(?u)\b\w\w+\b", text.lower())


@dataclass
class BM25Retriever:
    index: bm25s.BM25
    chunk_ids: list[str]

    @classmethod
    def build(cls, chunks: list[DocumentChunk]) -> "BM25Retriever":
        searchable_chunks = [chunk for chunk in chunks if _is_searchable_chunk(chunk)]
        if not searchable_chunks:
            return cls(index=bm25s.BM25(), chunk_ids=[])

        corpus_tokens = bm25s.tokenize(
            [chunk.text for chunk in searchable_chunks],
            stopwords=BM25_STOPWORDS,
            show_progress=False,
        )
        index = bm25s.BM25()
        index.index(corpus_tokens, show_progress=False)
        return cls(
            index=index,
            chunk_ids=[chunk.chunk_id for chunk in searchable_chunks],
        )

    def retrieve(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if not self.chunk_ids or k <= 0:
            return []

        query_tokens = bm25s.tokenize(
            [query],
            stopwords=BM25_STOPWORDS,
            show_progress=False,
        )
        positions, scores = self.index.retrieve(
            query_tokens,
            k=min(k, len(self.chunk_ids)),
            show_progress=False,
        )
        results: list[tuple[str, float]] = []
        for position, score in zip(positions[0], scores[0], strict=True):
            position = int(position)
            if position < 0 or position >= len(self.chunk_ids):
                continue
            results.append((self.chunk_ids[position], float(score)))
        return results
