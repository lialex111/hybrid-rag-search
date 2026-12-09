import json

import pytest

from rag_search.evaluation import run
from rag_search.evaluation.eval_set import (
    load_evaluation_set,
    recall_at_k,
    validate_gold_passages,
)
from rag_search.retrieval.pipeline import SearchHit, SearchOptions, SearchResult
from tests.helpers import make_chunk


GOLD = {"source": "python", "path": "library/stdtypes.html", "section": "Sequence Types > list"}


def test_bundled_eval_set_has_seed_and_held_out_cohorts():
    seed = load_evaluation_set(cohort="seed")
    held_out = load_evaluation_set(cohort="held_out")

    assert len(seed) == 50
    assert len(held_out) == 50
    assert {question.question_id for question in seed}.isdisjoint(
        question.question_id for question in held_out
    )


def test_eval_set_rejects_duplicate_ids(tmp_path):
    row = {
        "id": "dup",
        "question_type": "exact_identifier",
        "question": "q",
        "gold_answer": "a",
        "gold_passages": [GOLD],
    }
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"version": 1, "questions": [row, row]}))

    with pytest.raises(ValueError, match="Duplicate"):
        load_evaluation_set(path)


def test_recall_matches_gold_section_as_heading_suffix():
    chunk = make_chunk(
        0,
        source="python",
        path="library\\stdtypes.html",
        section="Built-in Types > Sequence Types > List",
    )

    assert recall_at_k([chunk], [GOLD]) == 1.0
    assert recall_at_k([make_chunk(1)], [GOLD]) == 0.0


def test_recall_only_counts_the_top_k():
    chunk = make_chunk(0, source="python", path="library/stdtypes.html", section="Sequence Types > list")
    others = [make_chunk(index) for index in range(1, 6)]

    assert recall_at_k([*others, chunk], [GOLD], k=5) == 0.0
    assert recall_at_k([chunk, *others], [GOLD], k=5) == 1.0


def test_validate_gold_passages_reports_missing_labels():
    questions = load_evaluation_set(cohort="seed")[:1]

    with pytest.raises(ValueError, match="Gold passages do not match"):
        validate_gold_passages(questions, [make_chunk(0)])


def test_bootstrap_interval_is_deterministic_and_brackets_the_mean():
    values = [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0]

    first = run.bootstrap_ci(values, resamples=500)
    second = run.bootstrap_ci(values, resamples=500)

    assert first == second
    assert first[0] <= sum(values) / len(values) <= first[1]


def test_evaluate_scores_each_config_per_question():
    questions = load_evaluation_set(cohort="seed")[:2]
    gold = questions[0].gold_passages[0]
    hit_chunk = make_chunk(
        0,
        source=gold["source"],
        path=gold["path"],
        section=gold["section"],
    )

    def searcher(query, options):
        chunks = [hit_chunk] if options.rerank and query == questions[0].question else [make_chunk(9)]
        return SearchResult(
            query=query,
            retrieval_query=query,
            options=options,
            hits=[SearchHit(chunk=chunk, rank=1, retrieval_rank=1, retrieval_score=1.0) for chunk in chunks],
            timings_ms={"total": 10.0},
            cost_usd=0.001,
        )

    results = run.evaluate(
        questions,
        {
            "hybrid": SearchOptions(rerank=False, rewrite=False),
            "hybrid+rerank": SearchOptions(rewrite=False),
        },
        searcher,
    )

    assert results["summary"]["hybrid"]["recall_at_5"] == 0.0
    assert results["summary"]["hybrid+rerank"]["recall_at_5"] == 0.5
    assert results["summary"]["hybrid+rerank"]["any_gold_in_top_5"] == 1
    assert len(results["records"]["hybrid"]) == 2
