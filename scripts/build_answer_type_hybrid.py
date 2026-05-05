#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_by_sample(path: Path) -> dict[int, list[dict]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["sample_id"])].append(row)
    for sample_id in grouped:
        grouped[sample_id].sort(key=lambda row: int(row["role"]))
    return grouped


def _final_model_output(row: dict) -> str:
    selected_value = int(row["selected_value"])
    return row["positive_candidate"] if selected_value == 1 else row["negative_candidate"]


def _merge_rows(
    yes_no_rows: dict[int, list[dict]],
    multiple_choice_rows: dict[int, list[dict]],
) -> tuple[list[dict], list[dict]]:
    if set(yes_no_rows) != set(multiple_choice_rows):
        raise ValueError("Answer-type sources do not cover the same sample IDs")

    merged_rows: list[dict] = []
    predictions: list[dict] = []
    for sample_id in sorted(yes_no_rows):
        yn_group = yes_no_rows[sample_id]
        mc_group = multiple_choice_rows[sample_id]
        chosen_group = yn_group if yn_group[0]["answer_type"] == "yes_no" else mc_group
        if chosen_group[0]["answer_type"] != "yes_no":
            chosen_group = mc_group
        source_name = "yes_no_source" if chosen_group[0]["answer_type"] == "yes_no" else "multiple_choice_source"
        for row in chosen_group:
            out_row = dict(row)
            out_row["hybrid_source"] = source_name
            out_row["hybrid_policy"] = "answer-type split"
            out_row["final_model_output"] = _final_model_output(row)
            merged_rows.append(out_row)
            predictions.append(
                {
                    "index": row["index"],
                    "video_path": row["video_path"],
                    "question": row["question"],
                    "model_output": out_row["final_model_output"],
                }
            )

    merged_rows.sort(key=lambda row: int(row["index"]))
    predictions.sort(key=lambda row: int(row["index"]))
    return merged_rows, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge TimeBlind score_details by answer type.")
    parser.add_argument("--yes-no-score-details", type=Path, required=True)
    parser.add_argument("--multiple-choice-score-details", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmark")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl",
    )
    parser.add_argument("--decision-policy", type=str, default="pairwise-margin")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yes_no_rows = _load_by_sample(args.yes_no_score_details)
    multiple_choice_rows = _load_by_sample(args.multiple_choice_score_details)
    merged_rows, predictions = _merge_rows(yes_no_rows, multiple_choice_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_details_path = args.out_dir / "score_details.json"
    predictions_path = args.out_dir / "predictions.json"
    diagnostics_path = args.out_dir / "diagnostics.json"
    score_summary_path = args.out_dir / "score_predictions.json"

    score_details_path.write_text(json.dumps(merged_rows, indent=2), encoding="utf-8")
    predictions_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmark" / "utils.py"),
            "--results_dir",
            str(predictions_path),
            "--dataset_path",
            str(args.dataset_path),
        ],
        check=True,
    )
    generated_score_summary_path = predictions_path.with_name(f"score_{predictions_path.stem}.json")
    if generated_score_summary_path != score_summary_path:
        generated_score_summary_path.replace(score_summary_path)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_timeblind_results.py"),
            "--score-details-file",
            str(score_details_path),
            "--benchmark-root",
            str(args.benchmark_root),
            "--dataset-path",
            str(args.dataset_path),
            "--decision-policy",
            args.decision_policy,
            "--output-json",
            str(diagnostics_path),
        ],
        check=True,
    )

    print(f"Wrote {score_details_path}")
    print(f"Wrote {predictions_path}")
    print(f"Wrote {score_summary_path}")
    print(f"Wrote {diagnostics_path}")


if __name__ == "__main__":
    main()
