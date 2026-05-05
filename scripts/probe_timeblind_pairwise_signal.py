#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import group_instances, load_trials
from experiments.timeblind.policies import answer_to_value
from experiments.timeblind.question_features import detect_question_buckets, extract_question_semantic_features
from experiments.timeblind.reranker import QUESTION_PAIR_ROLES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Probe how much public TimeBlind pairwise performance comes from context leakage "
            "versus actual paired-video evidence."
        )
    )
    parser.add_argument(
        "--score-details-file",
        type=Path,
        required=True,
        help="score_details.json file providing per-trial candidate margins.",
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
        "--num-folds",
        type=int,
        default=5,
        help="Number of grouped CV folds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for grouped CV.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for the probe summary JSON.",
    )
    return parser.parse_args()


def read_json(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_pair_rows(
    *,
    trials,
    score_details: list[dict[str, object]],
) -> list[dict[str, object]]:
    score_details_by_index = {int(item["index"]): item for item in score_details}
    all_buckets = tuple(
        [
            "speed",
            "duration",
            "repetition_count",
            "order_alignment",
            "direction_trajectory",
            "state_change",
            "force_magnitude",
            "other",
        ]
    )
    rows: list[dict[str, object]] = []
    for instance in group_instances(trials):
        for pair_slot, (left_role, right_role) in enumerate(QUESTION_PAIR_ROLES):
            left = instance.trials[left_role]
            right = instance.trials[right_role]
            left_detail = score_details_by_index[left.index]
            right_detail = score_details_by_index[right.index]
            semantics = extract_question_semantic_features(left.raw_question)
            buckets = detect_question_buckets(left.raw_question)
            left_margin = float(left_detail.get("candidate_margin", 0.0))
            right_margin = float(right_detail.get("candidate_margin", 0.0))
            left_wins = answer_to_value(left.answer_type, left.answer)
            rows.append(
                {
                    "sample_id": instance.sample_id,
                    "answer_type": left.answer_type,
                    "pair_slot": pair_slot,
                    "left_wins": left_wins,
                    "question_pattern": "".join(
                        str(answer_to_value(trial.answer_type, trial.answer))
                        for trial in instance.trials
                    ),
                    "pair_slot_vector": [float(pair_slot)],
                    "context_vector": [
                        *(float(semantics[name]) for name in semantics),
                        *(1.0 if left.answer_type == answer_type else 0.0 for answer_type in ("yes_no", "multiple_choice")),
                        *(1.0 if bucket in buckets else 0.0 for bucket in all_buckets),
                    ],
                    "margin_rule_prediction": int(left_margin >= right_margin),
                    "margin_vector": [
                        left_margin - right_margin,
                        abs(left_margin) - abs(right_margin),
                    ],
                }
            )
    return rows


def grouped_cv_accuracy(*, X, y, labels, groups, seed: int, num_folds: int) -> dict[str, object]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    fold_scores: list[float] = []
    for train_idx, test_idx in splitter.split(X, labels, groups):
        classifier = LogisticRegression(
            fit_intercept=False,
            solver="liblinear",
            max_iter=5000,
            random_state=seed,
        )
        classifier.fit(X[train_idx], y[train_idx])
        predictions = classifier.predict(X[test_idx])
        fold_scores.append(float((predictions == y[test_idx]).mean()))
    return {
        "pair_accuracy": float(np.mean(fold_scores)),
        "folds": fold_scores,
    }


def margin_rule_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    num_instances = len(rows) // 2
    question_score = 0
    video_score = 0
    binary_score = 0
    instance_score = 0

    for offset in range(0, len(rows), 2):
        left_pair = rows[offset]
        right_pair = rows[offset + 1]
        predicted_values = (
            int(left_pair["margin_rule_prediction"]),
            1 - int(left_pair["margin_rule_prediction"]),
            int(right_pair["margin_rule_prediction"]),
            1 - int(right_pair["margin_rule_prediction"]),
        )
        expected_values = (
            int(left_pair["left_wins"]),
            1 - int(left_pair["left_wins"]),
            int(right_pair["left_wins"]),
            1 - int(right_pair["left_wins"]),
        )
        binary_score += sum(int(predicted == expected) for predicted, expected in zip(predicted_values, expected_values))
        question_score += int(predicted_values[0] == expected_values[0] and predicted_values[1] == expected_values[1])
        question_score += int(predicted_values[2] == expected_values[2] and predicted_values[3] == expected_values[3])
        video_score += int(predicted_values[0] == expected_values[0] and predicted_values[2] == expected_values[2])
        video_score += int(predicted_values[1] == expected_values[1] and predicted_values[3] == expected_values[3])
        instance_score += int(predicted_values == expected_values)

    return {
        "Q_Acc": question_score / (num_instances * 2),
        "V_Acc": video_score / (num_instances * 2),
        "Acc": binary_score / (num_instances * 4),
        "I_Acc": instance_score / num_instances,
    }


def main() -> None:
    import numpy as np

    args = parse_args()
    trials = load_trials(args.dataset_path, args.benchmark_root)
    score_details = read_json(args.score_details_file)
    rows = build_pair_rows(trials=trials, score_details=score_details)

    y = np.asarray([int(row["left_wins"]) for row in rows], dtype=int)
    groups = np.asarray([int(row["sample_id"]) for row in rows], dtype=int)
    labels = np.asarray([f"{row['answer_type']}:{row['left_wins']}" for row in rows], dtype=object)

    pair_slot_only = np.asarray([row["pair_slot_vector"] for row in rows], dtype=float)
    context_only = np.asarray([row["context_vector"] for row in rows], dtype=float)
    context_plus_pair_slot = np.asarray(
        [row["context_vector"] + row["pair_slot_vector"] for row in rows],
        dtype=float,
    )
    margin_only = np.asarray([row["margin_vector"] for row in rows], dtype=float)

    summary = {
        "dataset_probe": {
            "num_instances": len(rows) // 2,
            "patterns": sorted({str(row["question_pattern"]) for row in rows}),
            "pair_slot_left_wins_rate": {
                "pair_0": float(np.mean([row["left_wins"] for row in rows[0::2]])),
                "pair_1": float(np.mean([row["left_wins"] for row in rows[1::2]])),
            },
        },
        "leakage_probes": {
            "pair_slot_only": grouped_cv_accuracy(
                X=pair_slot_only,
                y=y,
                labels=labels,
                groups=groups,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
            "context_only": grouped_cv_accuracy(
                X=context_only,
                y=y,
                labels=labels,
                groups=groups,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
            "context_plus_pair_slot": grouped_cv_accuracy(
                X=context_plus_pair_slot,
                y=y,
                labels=labels,
                groups=groups,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
        },
        "margin_signal": {
            "margin_logistic_cv": grouped_cv_accuracy(
                X=margin_only,
                y=y,
                labels=labels,
                groups=groups,
                seed=args.seed,
                num_folds=args.num_folds,
            ),
            "margin_rule_pair_accuracy": float(
                np.mean([int(row["margin_rule_prediction"]) == int(row["left_wins"]) for row in rows])
            ),
            "margin_rule_metrics": margin_rule_metrics(rows),
        },
    }

    print(json.dumps(summary, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Wrote probe summary to {args.output_json}")


if __name__ == "__main__":
    main()
