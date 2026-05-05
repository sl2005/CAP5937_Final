#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import load_trials
from experiments.timeblind.diagnostics import build_diagnostics_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit TimeBlind score_details artifacts for public-template alignment and "
            "hidden-test-validity risk signals."
        )
    )
    parser.add_argument(
        "--score-details-file",
        type=Path,
        action="append",
        default=None,
        help="Specific score_details JSON artifact to audit. Can be passed multiple times.",
    )
    parser.add_argument(
        "--scan-dir",
        type=Path,
        default=ROOT / "outputs",
        help="Directory scanned recursively for score_details artifacts when none are specified.",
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
        help="Number of folds used by diagnostics variance reporting.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used by diagnostics variance reporting.",
    )
    parser.add_argument(
        "--top-failures-limit",
        type=int,
        default=5,
        help="How many confident failures to keep per audited run.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for the compact audit matrix JSON.",
    )
    return parser.parse_args()


def discover_score_detail_files(
    *,
    score_detail_files: list[Path] | None,
    scan_dir: Path,
) -> list[Path]:
    if score_detail_files:
        return sorted({path.resolve() for path in score_detail_files})
    return sorted(path.resolve() for path in scan_dir.rglob("score_details*.json"))


def infer_decision_policy(score_details: list[dict[str, object]]) -> str:
    if not score_details:
        return "unknown"
    policy_counts = Counter(str(item.get("decision_policy", "unknown")) for item in score_details)
    return policy_counts.most_common(1)[0][0]


def infer_top_decision_pattern(summary: dict[str, object]) -> str | None:
    decision_patterns = summary.get("decision_patterns")
    if not isinstance(decision_patterns, dict) or not decision_patterns:
        return None
    top_pattern = max(
        decision_patterns.items(),
        key=lambda item: int(item[1]["count"]),
    )
    return str(top_pattern[0])


def audit_score_details(
    *,
    score_details_file: Path,
    trials: list,
    num_folds: int,
    seed: int,
    top_failures_limit: int,
) -> dict[str, object]:
    with score_details_file.open("r", encoding="utf-8") as handle:
        score_details = json.load(handle)

    decision_policy = infer_decision_policy(score_details)
    summary = build_diagnostics_summary(
        trials,
        score_details,
        decision_policy=decision_policy,
        num_folds=num_folds,
        seed=seed,
        top_failures_limit=top_failures_limit,
    )
    overall = summary["overall"]
    pattern_audit = summary["pattern_audit"]
    return {
        "path": str(score_details_file.relative_to(ROOT)),
        "decision_policy": decision_policy,
        "top_decision_pattern": infer_top_decision_pattern(summary),
        "I_Acc": overall["I_Acc"],
        "Acc": overall["Acc"],
        "Q_Acc": overall["Q_Acc"],
        "V_Acc": overall["V_Acc"],
        "dominant_expected_pattern": pattern_audit["dominant_expected_pattern"],
        "dominant_expected_pattern_rate": pattern_audit["dominant_expected_pattern_rate"],
        "dominant_predicted_pattern": pattern_audit["dominant_predicted_pattern"],
        "dominant_predicted_pattern_rate": pattern_audit["dominant_predicted_pattern_rate"],
        "predicted_match_dominant_expected_pattern_rate": (
            pattern_audit["predicted_match_dominant_expected_pattern_rate"]
        ),
        "predicted_match_inverse_dominant_expected_pattern_rate": (
            pattern_audit["predicted_match_inverse_dominant_expected_pattern_rate"]
        ),
        "predicted_within_expected_orientation_family_rate": (
            pattern_audit["predicted_within_expected_orientation_family_rate"]
        ),
        "predicted_question_pair_opposite_rate": pattern_audit["predicted_question_pair_opposite_rate"],
        "predicted_all_question_pairs_opposite_rate": (
            pattern_audit["predicted_all_question_pairs_opposite_rate"]
        ),
        "predicted_video_pair_opposite_rate": pattern_audit["predicted_video_pair_opposite_rate"],
        "predicted_all_video_pairs_opposite_rate": (
            pattern_audit["predicted_all_video_pairs_opposite_rate"]
        ),
    }


def print_audit_matrix(rows: list[dict[str, object]]) -> None:
    headers = (
        "path",
        "I_Acc",
        "Acc",
        "decision_policy",
        "top_decision_pattern",
        "dominant_expected_pattern",
        "dominant_predicted_pattern",
        "predicted_within_expected_orientation_family_rate",
        "predicted_all_question_pairs_opposite_rate",
        "predicted_all_video_pairs_opposite_rate",
    )
    print("\t".join(headers))
    for row in rows:
        print("\t".join(str(row[header]) for header in headers))


def main() -> None:
    args = parse_args()
    score_detail_files = discover_score_detail_files(
        score_detail_files=args.score_details_file,
        scan_dir=args.scan_dir,
    )
    if not score_detail_files:
        raise SystemExit("No score_details artifacts were found to audit.")

    trials = load_trials(args.dataset_path, args.benchmark_root)
    rows = [
        audit_score_details(
            score_details_file=path,
            trials=trials,
            num_folds=args.num_folds,
            seed=args.seed,
            top_failures_limit=args.top_failures_limit,
        )
        for path in score_detail_files
    ]
    rows.sort(key=lambda row: (-float(row["I_Acc"]), str(row["path"])))
    print_audit_matrix(rows)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2)
        print(f"Wrote audit matrix to {args.output_json}")


if __name__ == "__main__":
    main()
