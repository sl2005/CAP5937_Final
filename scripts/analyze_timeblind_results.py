#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import load_trials
from experiments.timeblind.diagnostics import build_diagnostics_summary
from experiments.timeblind.policies import (
    DECISION_POLICIES,
    apply_decision_policy,
    ensure_allowed_decision_policy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and optionally rerank a TimeBlind run from its score_details.json output."
    )
    parser.add_argument(
        "--score-details-file",
        type=Path,
        required=True,
        help="Path to the score_details.json file emitted by run_timeblind_baseline.py.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=ROOT / "benchmark",
        help="Path containing the upstream TimeBlind benchmark repo.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl",
        help="Path to the TimeBlind JSONL dataset.",
    )
    parser.add_argument(
        "--decision-policy",
        choices=DECISION_POLICIES,
        default="independent",
        help="Decision policy used to convert candidate scores into final answers.",
    )
    parser.add_argument(
        "--yes-no-positive-bias",
        type=float,
        default=0.0,
        help="Optional additive bias applied to the positive yes/no candidate during decision making.",
    )
    parser.add_argument(
        "--multiple-choice-positive-bias",
        type=float,
        default=0.0,
        help="Optional additive bias applied to the positive A candidate during decision making.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of instance-preserving folds used for variance reporting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used when building fold assignments.",
    )
    parser.add_argument(
        "--top-failures-limit",
        type=int,
        default=25,
        help="How many confident failures to include in the diagnostics JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path for the diagnostics summary JSON.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Optional path for reranked benchmark-compatible predictions.",
    )
    parser.add_argument(
        "--output-score-details-file",
        type=Path,
        default=None,
        help="Optional path for annotated score details after applying the decision policy.",
    )
    parser.add_argument(
        "--allow-public-template-policy",
        action="store_true",
        help="Allow decision policies that exploit the fixed public-set role template. Debugging only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_allowed_decision_policy(
        args.decision_policy,
        allow_public_template_policy=args.allow_public_template_policy,
    )
    with args.score_details_file.open("r", encoding="utf-8") as handle:
        raw_score_details = json.load(handle)

    annotated_score_details, predictions = apply_decision_policy(
        raw_score_details,
        decision_policy=args.decision_policy,
        yes_no_positive_bias=args.yes_no_positive_bias,
        multiple_choice_positive_bias=args.multiple_choice_positive_bias,
    )
    trials = load_trials(args.dataset_path, args.benchmark_root)
    summary = build_diagnostics_summary(
        trials,
        annotated_score_details,
        decision_policy=args.decision_policy,
        num_folds=args.num_folds,
        seed=args.seed,
        top_failures_limit=args.top_failures_limit,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        with args.output_file.open("w", encoding="utf-8") as handle:
            json.dump(predictions, handle, indent=2)

    if args.output_score_details_file is not None:
        args.output_score_details_file.parent.mkdir(parents=True, exist_ok=True)
        with args.output_score_details_file.open("w", encoding="utf-8") as handle:
            json.dump(annotated_score_details, handle, indent=2)

    print(json.dumps(summary["overall"], indent=2))
    print(json.dumps(summary["by_answer_type"], indent=2))
    print(json.dumps(summary["pattern_audit"], indent=2))
    if args.output_json is not None:
        print(f"Wrote diagnostics to {args.output_json}")
    if args.output_file is not None:
        print(f"Wrote predictions to {args.output_file}")
    if args.output_score_details_file is not None:
        print(f"Wrote annotated score details to {args.output_score_details_file}")


if __name__ == "__main__":
    main()
