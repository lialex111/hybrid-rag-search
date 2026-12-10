import argparse
import json

import pytest

from rag_search.evaluation import compare, run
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


def _record(question_id, recall, latency_ms=100.0, cost_usd=0.001, cohort="seed"):
    return {
        "question_id": question_id,
        "cohort": cohort,
        "recall_at_5": recall,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def test_compare_records_counts_paired_outcomes():
    baseline = [
        _record("a", 0.0, latency_ms=100.0),
        _record("b", 1.0, latency_ms=100.0),
        _record("c", 0.5, latency_ms=100.0),
        _record("d", 1.0, latency_ms=100.0),
    ]
    candidate = [
        _record("d", 1.0, latency_ms=100.0),
        _record("c", 1.0, latency_ms=150.0),
        _record("b", 0.5, latency_ms=50.0),
        _record("a", 1.0, latency_ms=300.0),
    ]

    comparison = run.compare_records(baseline, candidate)

    recall = comparison["recall_at_5"]
    assert comparison["questions"] == 4
    assert (recall["wins"], recall["losses"], recall["ties"]) == (2, 1, 1)
    assert recall["mean_difference"] == pytest.approx(0.25)
    low, high = recall["difference_ci_95"]
    assert low <= 0.25 <= high
    # Lower latency is better, so only question b is a latency win.
    latency = comparison["latency_ms"]
    assert (latency["wins"], latency["losses"], latency["ties"]) == (1, 2, 1)
    assert "difference_ci_95" not in latency
    outcomes = {row["question_id"]: row["outcome"] for row in comparison["per_question"]}
    assert outcomes == {"a": "win", "b": "loss", "c": "win", "d": "tie"}


def test_compare_records_rejects_unpaired_questions():
    with pytest.raises(ValueError, match="same question IDs"):
        run.compare_records([_record("a", 1.0)], [_record("b", 1.0)])
    with pytest.raises(ValueError, match="cohort"):
        run.compare_records(
            [_record("a", 1.0, cohort="seed")],
            [_record("a", 1.0, cohort="held_out")],
        )
    with pytest.raises(ValueError, match="repeat"):
        run.compare_records([_record("a", 1.0), _record("a", 0.0)], [_record("a", 1.0)])


def test_compare_records_reproduces_published_rerank_gain():
    path = run.RESULTS_DIR / "reranker_all_baseline.json"
    if not path.exists():
        pytest.skip("Committed results are not available (the Docker image omits them).")
    legacy =json.loads(path.read_text(encoding="utf-8"))["records"]

    def records_for(mode):
        return [
            _record(
                row["question_id"],
                row["recall_at_5"],
                latency_ms=row["latency_seconds"] * 1000,
                cost_usd=row["cost_usd"],
                cohort=row["cohort"],
            )
            for row in legacy
            if row["mode"] == mode
        ]

    comparison = run.compare_records(records_for("hybrid"), records_for("hybrid_reranked"))

    recall = comparison["recall_at_5"]
    assert (recall["wins"], recall["losses"], recall["ties"]) == (11, 1, 88)
    assert recall["mean_difference"] == pytest.approx(0.105)
    assert recall["difference_ci_95"] == pytest.approx([0.045, 0.17])


def test_compare_configs_labels_each_pair():
    records = {
        "hybrid": [_record("a", 0.0)],
        "hybrid+rerank": [_record("a", 1.0)],
    }

    [comparison] = run.compare_configs(records, [("hybrid", "hybrid+rerank")])

    assert comparison["baseline"] == "hybrid"
    assert comparison["candidate"] == "hybrid+rerank"
    assert comparison["recall_at_5"]["wins"] == 1


def test_parse_comparison_validates_config_names():
    assert run.parse_comparison("hybrid:hybrid+rerank") == ("hybrid", "hybrid+rerank")
    for value in ("hybrid", "hybrid:nope", "hybrid:hybrid"):
        with pytest.raises(argparse.ArgumentTypeError):
            run.parse_comparison(value)


def test_compare_cli_loads_records_by_config(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"records": {"hybrid": [_record("a", 1.0)]}}))

    assert compare.load_records(path, "hybrid") == [_record("a", 1.0)]
    with pytest.raises(ValueError, match="no records"):
        compare.load_records(path, "bm25")
