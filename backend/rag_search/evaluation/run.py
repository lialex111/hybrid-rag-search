"""Retrieval regression check: Recall@5 for each pipeline configuration.

Runs the labelled questions through the real search pipeline and writes
per-question results plus a summary (mean Recall@5 with a 95% bootstrap
interval, latency percentiles, and estimated cost per query). Pairs of
configurations are then compared question by question: wins, losses, and ties,
the mean paired difference, and a 95% bootstrap interval for the Recall@5
difference.

This makes live embedding, rewrite, and rerank calls and may incur charges.
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import subprocess
import time

import psycopg
from psycopg.rows import dict_row

from rag_search import store
from rag_search.evaluation.eval_set import (
    BACKEND_ROOT,
    EVALUATION_COHORTS,
    EvaluationQuestion,
    load_evaluation_set,
    recall_at_k,
    validate_gold_passages,
)
from rag_search.providers import EmbeddingResult
from rag_search.retrieval.pipeline import SearchOptions, SearchResult, embed_query, search
from rag_search.retrieval.retriever import DocumentRetriever


RESULTS_DIR = BACKEND_ROOT / "results"
RECALL_K = 5
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 2026

CONFIGS: dict[str, SearchOptions] = {
    "bm25": SearchOptions(mode="bm25", rerank=False, rewrite=False),
    "vector": SearchOptions(mode="vector", rerank=False, rewrite=False),
    "hybrid": SearchOptions(mode="hybrid", rerank=False, rewrite=False),
    "hybrid+rerank": SearchOptions(mode="hybrid", rerank=True, rewrite=False),
    "hybrid+rerank+rewrite": SearchOptions(mode="hybrid", rerank=True, rewrite=True),
}

# Each pair is (baseline, candidate): the candidate adds one stage.
DEFAULT_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("bm25", "hybrid"),
    ("vector", "hybrid"),
    ("hybrid", "hybrid+rerank"),
    ("hybrid+rerank", "hybrid+rerank+rewrite"),
)
# For each compared metric, whether a higher value is better.
PAIRED_METRICS: dict[str, bool] = {
    "recall_at_5": True,
    "latency_ms": False,
    "cost_usd": False,
}

Searcher = Callable[[str, SearchOptions], SearchResult]


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_ci(
    values: Sequence[float],
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float] | None:
    """95% percentile bootstrap interval for the mean."""
    if not values:
        return None
    rng = random.Random(seed)
    size = len(values)
    means = [
        sum(rng.choice(values) for _ in range(size)) / size
        for _ in range(resamples)
    ]
    lower = percentile(means, 0.025)
    upper = percentile(means, 0.975)
    assert lower is not None and upper is not None
    return lower, upper


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    recalls = [float(record["recall_at_5"]) for record in records]
    latencies = [float(record["latency_ms"]) for record in records]
    costs = [float(record["cost_usd"]) for record in records]
    interval = bootstrap_ci(recalls)
    return {
        "questions": len(records),
        "recall_at_5": sum(recalls) / len(recalls) if recalls else None,
        "recall_at_5_ci_95": list(interval) if interval else None,
        "any_gold_in_top_5": sum(recall > 0 for recall in recalls),
        "latency_ms_p50": percentile(latencies, 0.5),
        "latency_ms_p95": percentile(latencies, 0.95),
        "average_cost_usd": sum(costs) / len(costs) if costs else None,
        "warnings": sum(len(record["warnings"]) for record in records),
    }


def mean_and_standard_error(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot summarize an empty list of values.")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


def compare_records(
    baseline: Sequence[Mapping[str, object]],
    candidate: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Compare two configurations on the same questions.

    Differences are candidate minus baseline. A win means the candidate did
    better: higher recall, or lower latency or cost.
    """
    baseline_by_id = {str(record["question_id"]): record for record in baseline}
    candidate_by_id = {str(record["question_id"]): record for record in candidate}
    if len(baseline_by_id) != len(baseline) or len(candidate_by_id) != len(candidate):
        raise ValueError("Paired records must not repeat a question ID.")
    if set(baseline_by_id) != set(candidate_by_id):
        raise ValueError("Paired records must cover the same question IDs.")
    if not baseline_by_id:
        raise ValueError("Paired records contain no questions.")
    question_ids = sorted(baseline_by_id)
    mismatched = [
        question_id
        for question_id in question_ids
        if baseline_by_id[question_id].get("cohort")
        != candidate_by_id[question_id].get("cohort")
    ]
    if mismatched:
        raise ValueError(f"Paired records disagree on cohort for: {', '.join(mismatched)}")

    metrics: dict[str, dict[str, object]] = {}
    for metric, higher_is_better in PAIRED_METRICS.items():
        differences = [
            float(candidate_by_id[question_id][metric])
            - float(baseline_by_id[question_id][metric])
            for question_id in question_ids
        ]
        improved = [
            difference > 0 if higher_is_better else difference < 0
            for difference in differences
        ]
        ties = sum(difference == 0 for difference in differences)
        mean, standard_error = mean_and_standard_error(differences)
        metrics[metric] = {
            "wins": sum(improved),
            "losses": len(differences) - sum(improved) - ties,
            "ties": ties,
            "mean_difference": mean,
            "standard_error": standard_error,
        }
        if metric == "recall_at_5":
            interval = bootstrap_ci(differences)
            metrics[metric]["difference_ci_95"] = list(interval) if interval else None

    per_question = []
    for question_id in question_ids:
        before = float(baseline_by_id[question_id]["recall_at_5"])
        after = float(candidate_by_id[question_id]["recall_at_5"])
        per_question.append(
            {
                "question_id": question_id,
                "cohort": baseline_by_id[question_id].get("cohort"),
                "baseline_recall_at_5": before,
                "candidate_recall_at_5": after,
                "outcome": "win" if after > before else "loss" if after < before else "tie",
            }
        )

    return {
        "questions": len(question_ids),
        **metrics,
        "per_question": per_question,
    }


def compare_configs(
    records: Mapping[str, Sequence[Mapping[str, object]]],
    pairs: Sequence[tuple[str, str]],
) -> list[dict[str, object]]:
    return [
        {
            "baseline": baseline,
            "candidate": candidate,
            **compare_records(records[baseline], records[candidate]),
        }
        for baseline, candidate in pairs
    ]


def evaluate(
    questions: Sequence[EvaluationQuestion],
    configs: dict[str, SearchOptions],
    searcher: Searcher,
) -> dict[str, object]:
    records: dict[str, list[dict[str, object]]] = {name: [] for name in configs}
    for index, question in enumerate(questions, start=1):
        for name, options in configs.items():
            result = searcher(question.question, options)
            records[name].append(
                {
                    "question_id": question.question_id,
                    "cohort": question.cohort,
                    "question_type": question.question_type,
                    "retrieval_query": result.retrieval_query,
                    "recall_at_5": recall_at_k(
                        result.chunks,
                        question.gold_passages,
                        RECALL_K,
                    ),
                    "retrieved": [
                        {
                            "id": hit.chunk.chunk_id,
                            "source": hit.chunk.source,
                            "path": hit.chunk.path,
                            "section": hit.chunk.section,
                        }
                        for hit in result.hits
                    ],
                    "latency_ms": result.timings_ms["total"],
                    "cost_usd": result.cost_usd,
                    "warnings": result.warnings,
                }
            )
        print(f"  {index}/{len(questions)} {question.question_id}", flush=True)
    return {
        "summary": {name: summarize(rows) for name, rows in records.items()},
        "records": records,
    }


def _git_metadata() -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                check=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def print_summary(summary: dict[str, dict[str, object]]) -> None:
    print(f"\n{'config':<24} {'recall@5':>9} {'95% CI':>15} {'p50 ms':>8} {'p95 ms':>8} {'$/query':>10}")
    for name, row in summary.items():
        ci = row["recall_at_5_ci_95"]
        ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"
        print(
            f"{name:<24} {row['recall_at_5']:>9.3f} {ci_text:>15} "
            f"{row['latency_ms_p50']:>8.0f} {row['latency_ms_p95']:>8.0f} "
            f"{row['average_cost_usd']:>10.6f}"
        )


def print_comparisons(comparisons: Sequence[Mapping[str, object]]) -> None:
    if not comparisons:
        return
    names = [f"{row['baseline']} -> {row['candidate']}" for row in comparisons]
    width = max(len("baseline -> candidate"), *(len(name) for name in names))
    print(
        f"\n{'baseline -> candidate':<{width}} {'recall Δ':>9} {'95% CI':>18} "
        f"{'W/L/T':>9} {'latency Δ ms':>13} {'cost Δ $':>10}"
    )
    for name, comparison in zip(names, comparisons, strict=True):
        recall = comparison["recall_at_5"]
        ci = recall["difference_ci_95"]
        ci_text = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"
        wlt = f"{recall['wins']}/{recall['losses']}/{recall['ties']}"
        print(
            f"{name:<{width}} {recall['mean_difference']:>+9.3f} {ci_text:>18} {wlt:>9} "
            f"{comparison['latency_ms']['mean_difference']:>+13.0f} "
            f"{comparison['cost_usd']['mean_difference']:>+10.6f}"
        )


def parse_comparison(value: str) -> tuple[str, str]:
    baseline, separator, candidate = value.partition(":")
    if not separator or baseline not in CONFIGS or candidate not in CONFIGS:
        raise argparse.ArgumentTypeError(
            f"expected BASELINE:CANDIDATE using configs from {', '.join(CONFIGS)}"
        )
    if baseline == candidate:
        raise argparse.ArgumentTypeError("baseline and candidate must differ")
    return baseline, candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cohort", choices=EVALUATION_COHORTS, default=None)
    parser.add_argument(
        "--config",
        action="append",
        choices=list(CONFIGS),
        help="configuration to evaluate (repeatable; default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N questions")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--compare",
        action="append",
        type=parse_comparison,
        metavar="BASELINE:CANDIDATE",
        help=(
            "paired comparison to report (repeatable; default: each standard "
            "pair whose configs were both evaluated)"
        ),
    )
    args = parser.parse_args()

    questions = load_evaluation_set(cohort=args.cohort)
    if args.limit is not None:
        questions = questions[: args.limit]
    configs = {name: CONFIGS[name] for name in (args.config or CONFIGS)}
    if args.compare:
        missing = sorted({name for pair in args.compare for name in pair} - set(configs))
        if missing:
            parser.error(f"--compare uses configs that are not evaluated: {', '.join(missing)}")
        comparison_pairs = args.compare
    else:
        comparison_pairs = [
            pair for pair in DEFAULT_COMPARISONS if set(pair) <= set(configs)
        ]

    chunks = store.load_document_chunks()
    validate_gold_passages(questions, chunks)
    retriever = DocumentRetriever.build(chunks)

    # Configurations that search with the same text reuse one embedding.
    cached_embed: Callable[[str], EmbeddingResult] = lru_cache(maxsize=None)(embed_query)

    print(f"Evaluating {len(questions)} questions x {len(configs)} configs")
    started = time.perf_counter()
    with psycopg.connect(store.get_database_url(), row_factory=dict_row) as connection:
        results = evaluate(
            questions,
            configs,
            lambda query, options: search(
                retriever,
                connection,
                query,
                options,
                embedder=cached_embed,
            ),
        )

    comparisons = compare_configs(results["records"], comparison_pairs)

    label = args.cohort or "all"
    output = args.output or RESULTS_DIR / f"eval_{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_metadata(),
        "cohort": label,
        "configs": {name: asdict(options) for name, options in configs.items()},
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "summary": results["summary"],
        "comparisons": comparisons,
        "records": results["records"],
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(results["summary"])
    print_comparisons(comparisons)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
