#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.molmo_temporal_adapter import (
    TEMPORAL_ADAPTER_MODEL_TYPES,
    evaluate_temporal_adapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a lightweight frozen-feature Molmo temporal attention adapter "
            "for TimeBlind under grouped cross-validation."
        )
    )
    parser.add_argument(
        "--molmo-score-details-file",
        type=Path,
        required=True,
        help="Primary score_details.json file providing Molmo candidate evidence.",
    )
    parser.add_argument(
        "--temporal-feature-dir",
        type=Path,
        required=True,
        help="Directory produced by extract_timeblind_molmo_temporal_features.py.",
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
        "--model-type",
        choices=TEMPORAL_ADAPTER_MODEL_TYPES,
        default="question_conditioned_attention",
        help="Temporal adapter model family.",
    )
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-failures-limit", type=int, default=25)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-epochs", type=int, default=80)
    parser.add_argument("--ranking-margin", type=float, default=0.5)
    parser.add_argument("--classification-weight", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.5)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_temporal_adapter(
        molmo_score_details_file=args.molmo_score_details_file,
        temporal_feature_dir=args.temporal_feature_dir,
        benchmark_root=args.benchmark_root,
        dataset_path=args.dataset_path,
        model_type=args.model_type,
        num_folds=args.num_folds,
        seed=args.seed,
        top_failures_limit=args.top_failures_limit,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        ranking_margin=args.ranking_margin,
        classification_weight=args.classification_weight,
        ranking_weight=args.ranking_weight,
    )
    compact_result = {
        "model_type": result["model_type"],
        "num_pairs": result["num_pairs"],
        "pair_accuracy": result["pair_accuracy"],
        "swap_consistency": result["swap_consistency"],
        "folds": result["folds"],
        "diagnostics": result["diagnostics"],
        "feature_manifest": result["feature_manifest"],
        "training_config": result["training_config"],
    }
    print(
        json.dumps(
            {
                "model_type": result["model_type"],
                "pair_accuracy": result["pair_accuracy"],
                "swap_consistency": result["swap_consistency"],
                "overall": result["diagnostics"]["overall"],
            },
            indent=2,
        )
    )

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = args.output_dir / "summary.json"
        predictions_path = args.output_dir / "predictions.json"
        score_details_path = args.output_dir / "score_details.json"
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(compact_result, handle, indent=2)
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
            json.dump(compact_result, handle, indent=2)
        print(f"Wrote summary to {args.output_json}")


if __name__ == "__main__":
    main()
