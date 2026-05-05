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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether a TimeBlind temporal score_details artifact is complete for a dataset slice."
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
        "--output-file",
        type=Path,
        required=True,
        help="Temporal artifact JSON file to inspect.",
    )
    parser.add_argument(
        "--limit-instances",
        type=int,
        default=None,
        help="Restrict the expected dataset slice to the first N four-trial instances.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trials = load_trials(args.dataset_path, args.benchmark_root)
    instances = group_instances(trials)
    if args.limit_instances is not None:
        instances = instances[: args.limit_instances]
    expected_trials = [trial for instance in instances for trial in instance.trials]
    expected_indices = {trial.index for trial in expected_trials}

    summary: dict[str, object] = {
        "output_file": str(args.output_file),
        "expected_trials": len(expected_indices),
    }
    if not args.output_file.exists():
        summary["status"] = "missing"
        print(json.dumps(summary, indent=2))
        raise SystemExit(1)

    with args.output_file.open("r", encoding="utf-8") as handle:
        raw_details = json.load(handle)
    if not isinstance(raw_details, list):
        summary["status"] = "invalid"
        summary["error"] = "artifact must contain a JSON list"
        print(json.dumps(summary, indent=2))
        raise SystemExit(2)

    observed_indices = [int(item["index"]) for item in raw_details if isinstance(item, dict) and "index" in item]
    observed_set = set(observed_indices)
    duplicate_count = len(observed_indices) - len(observed_set)
    missing_indices = sorted(expected_indices - observed_set)
    unexpected_indices = sorted(observed_set - expected_indices)

    summary.update(
        {
            "status": "complete" if not missing_indices and not unexpected_indices and duplicate_count == 0 else "incomplete",
            "records": len(raw_details),
            "unique_indices": len(observed_set),
            "duplicate_indices": duplicate_count,
            "missing_count": len(missing_indices),
            "unexpected_count": len(unexpected_indices),
        }
    )
    if missing_indices:
        summary["missing_head"] = missing_indices[:10]
    if unexpected_indices:
        summary["unexpected_head"] = unexpected_indices[:10]

    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["status"] == "complete" else 1)


if __name__ == "__main__":
    main()
