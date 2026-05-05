#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.reranker import (
    CONTEXT_MODES,
    FEATURE_SETS,
    MODEL_TYPES,
    evaluate_pairwise_reranker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a swap-safe TimeBlind reranker with grouped cross-validation "
            "from existing score_details.json artifacts."
        )
    )
    parser.add_argument(
        "--molmo-score-details-file",
        type=Path,
        required=True,
        help="Primary score_details.json file providing Molmo candidate evidence.",
    )
    parser.add_argument(
        "--vjepa-score-details-file",
        type=Path,
        default=None,
        help="Optional score_details.json file providing V-JEPA summaries or temporal signals.",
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
        "--feature-set",
        choices=(*FEATURE_SETS, "all"),
        default="all",
        help="Which reranker feature family to evaluate.",
    )
    parser.add_argument(
        "--model-type",
        choices=MODEL_TYPES,
        default="logistic",
        help="Reranker model family.",
    )
    parser.add_argument(
        "--context-mode",
        choices=CONTEXT_MODES,
        default="delta_only",
        help="Whether to use pure pair deltas or pair deltas plus question-context interactions.",
    )
    parser.add_argument(
        "--num-folds",
        type=int,
        default=5,
        help="Number of grouped CV folds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for grouped CV splitting.",
    )
    parser.add_argument(
        "--top-failures-limit",
        type=int,
        default=25,
        help="How many confident failures to keep in diagnostics summaries.",
    )
    parser.add_argument(
        "--split-by-answer-type",
        action="store_true",
        help="Train separate reranker models for yes/no and multiple-choice pairs within each CV fold.",
    )
    parser.add_argument(
        "--split-by-special-yesno-buckets",
        action="store_true",
        help=(
            "Further specialize yes/no rerankers for the weakest buckets "
            "(duration, speed, order_alignment)."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional summary JSON path for all evaluated feature sets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory where per-feature-set summaries, predictions, and score details "
            "will be written."
        ),
    )
    return parser.parse_args()


def _compact_result(result: dict[str, object]) -> dict[str, object]:
    diagnostics = result["diagnostics"]
    assert isinstance(diagnostics, dict)
    return {
        "feature_set": result["feature_set"],
        "model_type": result["model_type"],
        "context_mode": result["context_mode"],
        "split_by_answer_type": result["split_by_answer_type"],
        "split_by_special_yesno_buckets": result["split_by_special_yesno_buckets"],
        "num_pairs": result["num_pairs"],
        "pair_accuracy": result["pair_accuracy"],
        "swap_consistency": result["swap_consistency"],
        "folds": result["folds"],
        "diagnostics": diagnostics,
        "feature_names": result["feature_names"],
    }


def main() -> None:
    args = parse_args()
    feature_sets = FEATURE_SETS if args.feature_set == "all" else (args.feature_set,)

    all_results: dict[str, dict[str, object]] = {}
    for feature_set in feature_sets:
        result = evaluate_pairwise_reranker(
            molmo_score_details_file=args.molmo_score_details_file,
            vjepa_score_details_file=args.vjepa_score_details_file,
            benchmark_root=args.benchmark_root,
            dataset_path=args.dataset_path,
            feature_set=feature_set,
            model_type=args.model_type,
            context_mode=args.context_mode,
            num_folds=args.num_folds,
            seed=args.seed,
            top_failures_limit=args.top_failures_limit,
            split_by_answer_type=args.split_by_answer_type,
            split_by_special_yesno_buckets=args.split_by_special_yesno_buckets,
        )
        all_results[feature_set] = _compact_result(result)

        overall = result["diagnostics"]["overall"]
        print(
            json.dumps(
                {
                    "feature_set": feature_set,
                    "context_mode": result["context_mode"],
                    "split_by_answer_type": result["split_by_answer_type"],
                    "split_by_special_yesno_buckets": result["split_by_special_yesno_buckets"],
                    "pair_accuracy": result["pair_accuracy"],
                    "swap_consistency": result["swap_consistency"],
                    "overall": overall,
                },
                indent=2,
            )
        )

        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            summary_path = args.output_dir / f"summary-{feature_set}.json"
            predictions_path = args.output_dir / f"predictions-{feature_set}.json"
            score_details_path = args.output_dir / f"score_details-{feature_set}.json"
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(all_results[feature_set], handle, indent=2)
            with predictions_path.open("w", encoding="utf-8") as handle:
                json.dump(result["predictions"], handle, indent=2)
            with score_details_path.open("w", encoding="utf-8") as handle:
                json.dump(result["score_details"], handle, indent=2)
            print(f"Wrote summary to {summary_path}")
            print(f"Wrote predictions to {predictions_path}")
            print(f"Wrote score details to {score_details_path}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(all_results, handle, indent=2)
        print(f"Wrote summary to {args.output_json}")


if __name__ == "__main__":
    main()
