import json

from rag_search.retrieval import query_rewriter
from rag_search.models import get_model
from rag_search.providers import CallResult


def test_rewrite_query_returns_structured_filters_and_preserves_identifiers(
    monkeypatch,
):
    request = {}

    def fake_call_model(model, prompt, temperature, response_format):
        request.update(
            model=model,
            prompt=prompt,
            temperature=temperature,
            response_format=response_format,
        )
        return CallResult(
            output=json.dumps(
                {
                    "query": "What does this setting control?",
                    "filters": {
                        "source": "postgresql",
                        "section": None,
                        "version": None,
                    },
                }
            ),
            input_tokens=20,
            output_tokens=10,
            latency_seconds=0.25,
        )

    monkeypatch.setattr(query_rewriter, "call_model", fake_call_model)

    result = query_rewriter.rewrite_query(
        "What does PostgreSQL work_mem control?",
        get_model("openai/gpt-4o-mini"),
    )

    assert "work_mem" in result.query
    assert result.filters.source == "postgresql"
    assert result.filters.section is None
    assert result.filters.version is None
    assert request["temperature"] == 0
    assert request["response_format"]["type"] == "json_schema"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert "Do not invent filter values" in request["prompt"]
