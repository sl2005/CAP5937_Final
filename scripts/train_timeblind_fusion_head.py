#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.fusion_head import FUSION_MODEL_TYPES, evaluate_fusion_head
from experiments.timeblind.reranker import FEATURE_SETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a compact frozen-feature TimeBlind fusion head with grouped CV "
            "from existing Molmo/V-JEPA score detail artifacts."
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
        choices=FEATURE_SETS,
        default="fused",
        help="Which compact feature family to train on.",
    )
    parser.add_argument(
        "--model-type",
        choices=FUSION_MODEL_TYPES,
        default="symmetric_mlp",
        help="Fusion head model family.",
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
        help="Random seed for grouped CV splitting and training.",
    )
    parser.add_argument(
        "--top-failures-limit",
        type=int,
        default=25,
        help="How many confident failures to keep in diagnostics summaries.",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=32,
        help="Hidden width for the symmetric MLP head.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=200,
        help="Training epochs per CV fold.",
    )
    parser.add_argument(
        "--ranking-margin",
        type=float,
        default=0.5,
        help="Margin used by the pairwise ranking loss.",
    )
    parser.add_argument(
        "--classification-weight",
        type=float,
        default=1.0,
        help="Weight applied to the classification loss.",
    )
    parser.add_argument(
        "--ranking-weight",
        type=float,
        default=0.5,
        help="Weight applied to the ranking loss.",
    )
    parser.add_argument(
        "--swap-weight",
        type=float,
        default=0.25,
        help="Weight applied to the swap-consistency loss.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional summary JSON path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory where summary, predictions, and score details will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_fusion_head(
        molmo_score_details_file=args.molmo_score_details_file,
        vjepa_score_details_file=args.vjepa_score_details_file,
        benchmark_root=args.benchmark_root,
        dataset_path=args.dataset_path,
        feature_set=args.feature_set,
        model_type=args.model_type,
        num_folds=args.num_folds,
        seed=args.seed,
        top_failures_limit=args.top_failures_limit,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        ranking_margin=args.ranking_margin,
        classification_weight=args.classification_weight,
        ranking_weight=args.ranking_weight,
        swap_weight=args.swap_weight,
    )
    compact_result = {
        "feature_set": result["feature_set"],
        "model_type": result["model_type"],
        "num_pairs": result["num_pairs"],
        "pair_accuracy": result["pair_accuracy"],
        "swap_consistency": result["swap_consistency"],
        "folds": result["folds"],
        "diagnostics": result["diagnostics"],
        "feature_names": result["feature_names"],
        "training_config": result["training_config"],
    }
    print(
        json.dumps(
            {
                "feature_set": result["feature_set"],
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
