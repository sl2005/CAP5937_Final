#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


METRICS = ("I_Acc", "Acc", "Q_Acc", "V_Acc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two TimeBlind diagnostics summaries and highlight regressions."
    )
    parser.add_argument("--left-file", type=Path, required=True, help="Reference diagnostics JSON.")
    parser.add_argument("--right-file", type=Path, required=True, help="Comparison diagnostics JSON.")
    parser.add_argument("--left-label", type=str, default="left", help="Label for the reference run.")
    parser.add_argument("--right-label", type=str, default="right", help="Label for the comparison run.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many bucket deltas to print for best and worst changes.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path for the structured comparison JSON.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_diagnostics(payload: dict[str, object]) -> dict[str, object]:
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, dict):
        return diagnostics
    return payload


def metric_delta(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(right.get(metric, 0.0)) - float(left.get(metric, 0.0))
        for metric in METRICS
    }


def compare_grouped_metrics(
    left_grouped: dict[str, dict[str, float]],
    right_grouped: dict[str, dict[str, float]],
) -> list[dict[str, object]]:
    keys = sorted(set(left_grouped) | set(right_grouped))
    rows: list[dict[str, object]] = []
    for key in keys:
        left_metrics = left_grouped.get(key, {})
        right_metrics = right_grouped.get(key, {})
        row = {
            "name": key,
            "left": {metric: float(left_metrics.get(metric, 0.0)) for metric in METRICS},
            "right": {metric: float(right_metrics.get(metric, 0.0)) for metric in METRICS},
            "delta": metric_delta(left_metrics, right_metrics),
        }
        rows.append(row)
    return rows


def compare_pattern_audit(
    left_pattern: dict[str, object],
    right_pattern: dict[str, object],
) -> dict[str, object]:
    tracked_fields = (
        "dominant_expected_pattern_rate",
        "dominant_predicted_pattern_rate",
        "predicted_match_dominant_expected_pattern_rate",
        "predicted_match_inverse_dominant_expected_pattern_rate",
        "predicted_within_expected_orientation_family_rate",
        "predicted_question_pair_opposite_rate",
        "predicted_all_question_pairs_opposite_rate",
        "predicted_video_pair_opposite_rate",
        "predicted_all_video_pairs_opposite_rate",
    )
    return {
        "left_dominant_expected_pattern": left_pattern.get("dominant_expected_pattern"),
        "right_dominant_expected_pattern": right_pattern.get("dominant_expected_pattern"),
        "left_dominant_predicted_pattern": left_pattern.get("dominant_predicted_pattern"),
        "right_dominant_predicted_pattern": right_pattern.get("dominant_predicted_pattern"),
        "delta": {
            field: float(right_pattern.get(field, 0.0)) - float(left_pattern.get(field, 0.0))
            for field in tracked_fields
        },
    }


def print_metric_block(name: str, left_label: str, right_label: str, delta: dict[str, float]) -> None:
    print(
        json.dumps(
            {
                "name": name,
                left_label: delta["left"],
                right_label: delta["right"],
                "delta": delta["delta"],
            },
            indent=2,
        )
    )


def main() -> None:
    args = parse_args()
    left = extract_diagnostics(read_json(args.left_file))
    right = extract_diagnostics(read_json(args.right_file))

    overall = {
        "left": {metric: float(left["overall"].get(metric, 0.0)) for metric in METRICS},
        "right": {metric: float(right["overall"].get(metric, 0.0)) for metric in METRICS},
        "delta": metric_delta(left["overall"], right["overall"]),
    }
    answer_type_rows = compare_grouped_metrics(left["by_answer_type"], right["by_answer_type"])
    bucket_rows = compare_grouped_metrics(left["by_question_bucket"], right["by_question_bucket"])
    bucket_rows.sort(key=lambda row: row["delta"]["I_Acc"])
    pattern = compare_pattern_audit(
        left.get("pattern_audit", {}),
        right.get("pattern_audit", {}),
    )

    print(
        json.dumps(
            {
                args.left_label: overall["left"],
                args.right_label: overall["right"],
                "delta": overall["delta"],
            },
            indent=2,
        )
    )
    for row in answer_type_rows:
        print_metric_block(row["name"], args.left_label, args.right_label, row)

    print("Worst bucket deltas by I_Acc:")
    for row in bucket_rows[: args.top_k]:
        print_metric_block(row["name"], args.left_label, args.right_label, row)

    print("Best bucket deltas by I_Acc:")
    for row in reversed(bucket_rows[-args.top_k :]):
        print_metric_block(row["name"], args.left_label, args.right_label, row)

    print(json.dumps({"pattern_audit_delta": pattern}, indent=2))

    result = {
        "left_label": args.left_label,
        "right_label": args.right_label,
        "overall": overall,
        "by_answer_type": answer_type_rows,
        "by_question_bucket": bucket_rows,
        "pattern_audit": pattern,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote comparison to {args.output_json}")


if __name__ == "__main__":
    main()
