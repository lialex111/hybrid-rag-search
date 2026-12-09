from rag_search.ingestion.chunking import chunk_corpus, chunk_html, split_text


def test_split_text_respects_limit_and_overlap():
    text = " ".join(f"word-{index}" for index in range(100))

    chunks = split_text(text, chunk_size=50, overlap=10)

    assert chunks
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert len(chunks) > 1
    assert chunks[0].split()[-1] in text


def test_chunk_html_preserves_heading_metadata(tmp_path):
    html_path = tmp_path / "example.html"
    html_path.write_text(
        "<html><body><nav><h1>Navigation</h1><p>Theme switcher</p></nav>"
        "<main><h1>Guide</h1><p>Overview text.</p>"
        "<h2>Install</h2><p>Installation text.</p></main></body></html>",
        encoding="utf-8",
    )

    chunks = chunk_html(html_path, source="python", version="3.15")

    assert chunks
    assert all(chunk.source == "python" for chunk in chunks)
    assert all(chunk.version == "3.15" for chunk in chunks)
    assert any(chunk.section == "Guide" for chunk in chunks)
    assert any(chunk.section == "Guide > Install" for chunk in chunks)
    assert all("Navigation" not in chunk.text for chunk in chunks)
    assert all("Theme switcher" not in chunk.text for chunk in chunks)


def test_chunk_corpus_stores_relative_paths(tmp_path):
    html_path = tmp_path / "guide.html"
    html_path.write_text(
        "<html><body><main><h1>Guide</h1><p>Overview.</p></main></body></html>",
        encoding="utf-8",
    )

    chunks = chunk_corpus(tmp_path, source="python", version="3.15")

    assert chunks
    assert {chunk.path for chunk in chunks} == {"guide.html"}


def test_chunk_corpus_skips_generated_and_root_contents_pages(tmp_path):
    for relative_path in (
        "index.html",
        "contents.html",
        "genindex-all.html",
        "chapter.html",
    ):
        html_path = tmp_path / relative_path
        html_path.write_text(
            f"<html><body><main><h1>{relative_path}</h1>"
            "<p>Example content.</p></main></body></html>",
            encoding="utf-8",
        )

    chunks = chunk_corpus(tmp_path, source="postgresql", version="18")

    assert chunks
    assert {chunk.path for chunk in chunks} == {"chapter.html"}


def test_chunk_html_does_not_duplicate_nested_list_paragraphs(tmp_path):
    html_path = tmp_path / "list.html"
    html_path.write_text(
        "<html><body><main><h1>Guide</h1><ul><li><p>First item.</p></li>"
        "<li><p>Second item.</p></li></ul></main></body></html>",
        encoding="utf-8",
    )

    chunks = chunk_html(html_path, source="python", version="3.15")
    text = " ".join(chunk.text for chunk in chunks)

    assert text.count("First item.") == 1
    assert text.count("Second item.") == 1
