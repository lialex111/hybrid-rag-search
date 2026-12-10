"""Paired comparison of two saved eval runs.

Use this when a change cannot be expressed as a configuration in one run, such
as new chunking or a different prompt: run the eval before and after the
change, then compare the two result files question by question. No model or
database calls are made.
"""

import argparse
import json
from pathlib import Path

from rag_search.evaluation.run import CONFIGS, compare_records, print_comparisons


def load_records(path: Path, config: str) -> list[dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load eval results at {path}: {exc}") from exc
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, dict) or config not in records:
        raise ValueError(f"{path} has no records for config {config!r}.")
    return records[config]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path, help="eval results before the change")
    parser.add_argument("candidate", type=Path, help="eval results after the change")
    parser.add_argument("--config", required=True, choices=list(CONFIGS))
    parser.add_argument(
        "--candidate-config",
        choices=list(CONFIGS),
        default=None,
        help="config to read from the candidate file (default: same as --config)",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    candidate_config = args.candidate_config or args.config
    comparison = {
        "baseline": f"{args.baseline.name}:{args.config}",
        "candidate": f"{args.candidate.name}:{candidate_config}",
        **compare_records(
            load_records(args.baseline, args.config),
            load_records(args.candidate, candidate_config),
        ),
    }
    print_comparisons([comparison])
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
