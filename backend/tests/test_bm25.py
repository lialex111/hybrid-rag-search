from rag_search.retrieval.bm25 import BM25Retriever, tokenize
from rag_search.ingestion.chunking import DocumentChunk


def test_tokenize_normalizes_case_and_words():
    assert tokenize("PostgreSQL WHERE clauses") == [
        "postgresql",
        "where",
        "clauses",
    ]


def test_bm25_retriever_maps_positions_to_chunk_ids():
    chunks = [
        DocumentChunk("PostgreSQL indexes use B-trees", "postgresql", "Indexes", "18", "indexes.html", 0),
        DocumentChunk("Python asyncio runs event loops", "python", "Asyncio", "3.15", "asyncio.html", 0),
    ]

    retriever = BM25Retriever.build(chunks)
    results = retriever.retrieve("PostgreSQL B-trees", k=2)

    assert results
    assert results[0][0] == chunks[0].chunk_id


def test_bm25_excludes_generated_index_pages():
    chunks = [
        DocumentChunk(
            "Python contents with a broad list of topics",
            "python",
            "Contents",
            "3.15",
            "contents.html",
            0,
        ),
        DocumentChunk(
            "Python exceptions are raised and handled with try and except",
            "python",
            "Errors and Exceptions",
            "3.15",
            "tutorial/errors.html",
            0,
        ),
        DocumentChunk(
            "Historical changelog about exceptions and many unrelated updates",
            "python",
            "Changelog",
            "3.15",
            "whatsnew/changelog.html",
            0,
        ),
        DocumentChunk(
            "Python 3.8 update about exception behavior",
            "python",
            "What’s New",
            "3.15",
            "whatsnew/3.8.html",
            0,
        ),
    ]

    retriever = BM25Retriever.build(chunks)
    results = retriever.retrieve("How does Python handle exceptions?", k=5)

    assert results
    assert [chunk_id for chunk_id, _ in results] == [
        chunks[1].chunk_id,
    ]
