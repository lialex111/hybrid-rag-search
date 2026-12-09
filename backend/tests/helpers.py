from rag_search.ingestion.chunking import DocumentChunk


def make_chunk(index: int = 0, **overrides) -> DocumentChunk:
    values = {
        "text": f"Document chunk {index}",
        "source": "python",
        "section": f"Section {index}",
        "version": "3.15",
        "path": f"section-{index}.html",
        "chunk_index": 0,
    }
    values.update(overrides)
    return DocumentChunk(**values)
