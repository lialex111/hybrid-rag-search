"""The labelled retrieval eval set and Recall@k matching.

Gold passages are identified by source, page path, and section heading rather
than chunk IDs, so the labels survive re-chunking.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import re

from rag_search.ingestion.chunking import DocumentChunk


BACKEND_ROOT = Path(__file__).resolve().parents[2]
EVAL_PATH = BACKEND_ROOT / "data" / "retrieval_eval.json"
EVALUATION_COHORTS = ("seed", "held_out")

PassageKey = tuple[str, str, tuple[str, ...]]


@dataclass(frozen=True)
class EvaluationQuestion:
    question_id: str
    question_type: str
    question: str
    gold_answer: str
    gold_passages: list[dict[str, str]]
    cohort: str = "seed"


def load_evaluation_set(
    path: Path = EVAL_PATH,
    cohort: str | None = None,
) -> list[EvaluationQuestion]:
    if cohort is not None and cohort not in EVALUATION_COHORTS:
        raise ValueError(
            f"Unknown evaluation cohort {cohort!r}; expected one of "
            f"{', '.join(EVALUATION_COHORTS)}."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load retrieval eval set at {path}: {exc}") from exc

    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"Unsupported retrieval eval set format in {path}.")
    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError(f"Retrieval eval set at {path} has no questions.")

    questions: list[EvaluationQuestion] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(raw_questions, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Eval question {index} must be an object.")
        question_id = row.get("id")
        question_type = row.get("question_type")
        question = row.get("question")
        gold_answer = row.get("gold_answer")
        question_cohort = row.get("cohort", "seed")
        passages = row.get("gold_passages")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                question_id,
                question_type,
                question,
                gold_answer,
                question_cohort,
            )
        ):
            raise ValueError(
                f"Eval question {index} needs non-empty id, question_type, "
                "question, gold_answer, and cohort strings."
            )
        if question_cohort not in EVALUATION_COHORTS:
            raise ValueError(
                f"Eval question {question_id} has unknown cohort "
                f"{question_cohort!r}."
            )
        if question_id in seen_ids:
            raise ValueError(f"Duplicate eval question ID: {question_id}")
        seen_ids.add(question_id)
        if not isinstance(passages, list) or not passages:
            raise ValueError(
                f"Eval question {question_id} must have at least one gold passage."
            )

        gold_passages: list[dict[str, str]] = []
        for passage_index, passage in enumerate(passages, start=1):
            if not isinstance(passage, dict) or any(
                not isinstance(passage.get(field), str)
                or not passage[field].strip()
                for field in ("source", "path", "section")
            ):
                raise ValueError(
                    f"Gold passage {passage_index} for {question_id} needs "
                    "non-empty source, path, and section strings."
                )
            gold_passages.append(
                {
                    "source": passage["source"],
                    "path": passage["path"],
                    "section": passage["section"],
                }
            )
        questions.append(
            EvaluationQuestion(
                question_id=question_id,
                question_type=question_type,
                question=question,
                gold_answer=gold_answer,
                gold_passages=gold_passages,
                cohort=question_cohort,
            )
        )

    selected = (
        [question for question in questions if question.cohort == cohort]
        if cohort is not None
        else questions
    )
    if not selected:
        raise ValueError(
            f"Retrieval eval set at {path} has no questions in the {cohort!r} cohort."
        )
    return selected


def _normalize_section(value: str) -> tuple[str, ...]:
    value = (
        value.replace("#", "")
        .replace("\ufffd", "")
        .replace("\u00b6", "")
        .replace("\u2014", ">")
    )
    value = re.sub(r"\s*-\s*", "-", value)
    return tuple(
        re.sub(r"\s+", " ", part).strip().lower()
        for part in re.split(r"\s*>\s*", value)
        if part.strip()
    )


def _normalize_path(value: str) -> str:
    return str(PurePosixPath(value.replace("\\", "/")))


def passage_key(passage: Mapping[str, str]) -> PassageKey:
    return (
        passage["source"],
        _normalize_path(passage["path"]),
        _normalize_section(passage["section"]),
    )


def passage_matches(key: PassageKey, chunk: DocumentChunk) -> bool:
    """A chunk matches when source and path agree and its heading path ends
    with the gold section (so a gold parent section matches its own text)."""
    source, path, gold_section = key
    actual_section = _normalize_section(chunk.section)
    return (
        source == chunk.source
        and path == _normalize_path(chunk.path)
        and len(actual_section) >= len(gold_section)
        and actual_section[-len(gold_section):] == gold_section
    )


def recall_at_k(
    retrieved: Sequence[DocumentChunk],
    gold_passages: Sequence[Mapping[str, str]],
    k: int = 5,
) -> float:
    gold_keys = {passage_key(passage) for passage in gold_passages}
    if not gold_keys:
        raise ValueError("Each question must have at least one gold passage.")
    hits = {
        key
        for key in gold_keys
        if any(passage_matches(key, chunk) for chunk in retrieved[:k])
    }
    return len(hits) / len(gold_keys)


def validate_gold_passages(
    questions: Sequence[EvaluationQuestion],
    chunks: Sequence[DocumentChunk],
) -> None:
    """Fail fast if a label points at a passage the corpus does not contain."""
    missing = [
        (question.question_id, passage)
        for question in questions
        for passage in question.gold_passages
        if not any(passage_matches(passage_key(passage), chunk) for chunk in chunks)
    ]
    if missing:
        details = "; ".join(
            f"{question_id}: {passage['source']}/{passage['path']} "
            f"section {passage['section']!r}"
            for question_id, passage in missing
        )
        raise ValueError("Gold passages do not match the ingested corpus: " + details)
