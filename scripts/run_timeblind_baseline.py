#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import PROMPT_STYLES, group_instances, load_trials
from experiments.timeblind.policies import (
    DECISION_POLICIES,
    apply_decision_policy,
    ensure_allowed_decision_policy,
)
from experiments.timeblind.scorers import build_scorer


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp_path.replace(path)


def sort_score_details(details: list[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(details, key=lambda item: int(item["index"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a TimeBlind baseline and emit benchmark-compatible predictions."
    )
    parser.add_argument(
        "--backend",
        choices=(
            "dummy",
            "molmo2",
            "molmo2_vjepa2",
            "molmo2_polarity_contrastive",
            "molmo2_semantic_contrastive",
        ),
        default="dummy",
        help="Scoring backend to use.",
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
        default=ROOT / "outputs" / "dummy_predictions.json",
        help="Where to write the official prediction JSON file.",
    )
    parser.add_argument(
        "--score-details-file",
        type=Path,
        default=None,
        help="Optional sidecar JSON file with per-candidate scores.",
    )
    parser.add_argument(
        "--limit-instances",
        type=int,
        default=None,
        help="Only run the first N four-trial instances.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="allenai/Molmo2-8B",
        help="Model ID for the Molmo2 semantic branch.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Transformers device_map passed to Molmo2.",
    )
    parser.add_argument(
        "--max-fps",
        type=float,
        default=1.0,
        help="Optional max_fps passed to Molmo2 video loading.",
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=ROOT / "outputs" / "hf-cache",
        help="Directory used for Hugging Face caches when downloading model weights.",
    )
    parser.add_argument(
        "--torch-home",
        type=Path,
        default=ROOT / "outputs" / "torch-hub",
        help="Directory used for torch.hub caches and checkpoints.",
    )
    parser.add_argument(
        "--vjepa-model-id",
        type=str,
        default="torchhub:vjepa2_1_vit_gigantic_384",
        help="Model ID for the V-JEPA temporal branch when using the molmo2_vjepa2 backend.",
    )
    parser.add_argument(
        "--vjepa-frames-per-clip",
        type=int,
        default=64,
        help="Number of frames sampled per clip for V-JEPA.",
    )
    parser.add_argument(
        "--molmo-weight",
        type=float,
        default=1.0,
        help="Weight applied to Molmo2 candidate deltas in the hybrid backend.",
    )
    parser.add_argument(
        "--vjepa-weight",
        type=float,
        default=0.35,
        help="Weight applied to V-JEPA temporal deltas in the hybrid backend.",
    )
    parser.add_argument(
        "--decision-policy",
        choices=DECISION_POLICIES,
        default="independent",
        help="How to convert per-trial candidate scores into final answers.",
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
        "--allow-public-template-policy",
        action="store_true",
        help="Allow decision policies that exploit the fixed public-set role template. Debugging only.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=PROMPT_STYLES,
        default="default",
        help="Prompt template used for the Molmo trial question.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N processed trials. Set to 0 to disable.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200,
        help=(
            "Write a checkpoint copy of the score-details file every N processed trials for resume support. "
            "Set to 0 to disable."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_allowed_decision_policy(
        args.decision_policy,
        allow_public_template_policy=args.allow_public_template_policy,
    )

    trials = load_trials(args.dataset_path, args.benchmark_root, prompt_style=args.prompt_style)
    instances = group_instances(trials)
    if args.limit_instances is not None:
        instances = instances[: args.limit_instances]
    total_trials = len(instances) * 4

    args.hf_home.mkdir(parents=True, exist_ok=True)
    args.torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(args.hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(args.torch_home))

    scorer = build_scorer(
        args.backend,
        model_id=args.model_id,
        device_map=args.device_map,
        max_fps=args.max_fps,
        vjepa_model_id=args.vjepa_model_id,
        vjepa_frames_per_clip=args.vjepa_frames_per_clip,
        molmo_weight=args.molmo_weight,
        vjepa_weight=args.vjepa_weight,
    )

    raw_score_details: list[dict[str, object]] = []
    processed_indices: set[int] = set()
    seen_videos: set[str] = set()
    if args.score_details_file is not None and args.score_details_file.exists():
        with args.score_details_file.open("r", encoding="utf-8") as handle:
            loaded_details = json.load(handle)
        if not isinstance(loaded_details, list):
            raise RuntimeError(f"Expected {args.score_details_file} to contain a JSON list for resume support")
        raw_score_details = [
            detail
            for detail in loaded_details
            if isinstance(detail, dict) and "index" in detail and "candidate_scores" in detail
        ]
        processed_indices = {int(detail["index"]) for detail in raw_score_details}
        seen_videos = {
            str(detail["video_path"])
            for detail in raw_score_details
            if "video_path" in detail
        }
        print(
            {
                "resume_file": str(args.score_details_file),
                "existing_records": len(raw_score_details),
                "remaining_trials": total_trials - len(processed_indices),
                "processed_unique_videos": len(seen_videos),
            },
            flush=True,
        )

    pending_instances = [
        instance
        for instance in instances
        if any(trial.index not in processed_indices for trial in instance.trials)
    ]

    for instance in pending_instances:
        instance_predictions = scorer.score_instance(instance)
        for trial, prediction in zip(instance.trials, instance_predictions):
            if trial.index in processed_indices:
                continue
            raw_score_details.append(
                {
                    "index": trial.index,
                    "sample_id": trial.sample_id,
                    "role": trial.role,
                    "video_path": trial.video_relpath,
                    "question": trial.prompt_question,
                    "answer_type": trial.answer_type,
                    "candidate_scores": prediction.candidate_scores,
                    "model_output": prediction.model_output,
                    "backend": args.backend,
                    "model_id": args.model_id,
                    "prompt_style": args.prompt_style,
                }
                | prediction.metadata
            )
            processed_indices.add(trial.index)
            seen_videos.add(str(trial.video_relpath))

        processed_total = len(processed_indices)
        if args.progress_every > 0 and (
            processed_total % args.progress_every == 0 or processed_total == total_trials
        ):
            print(
                {
                    "processed_trials": processed_total,
                    "total_trials": total_trials,
                    "processed_unique_videos": len(seen_videos),
                    "latest_index": instance.trials[-1].index,
                },
                flush=True,
            )

        if (
            args.score_details_file is not None
            and args.checkpoint_every > 0
            and processed_total % args.checkpoint_every == 0
        ):
            write_json(args.score_details_file, sort_score_details(raw_score_details))
            print(
                {
                    "checkpoint_written": str(args.score_details_file),
                    "processed_trials": processed_total,
                },
                flush=True,
            )

    raw_score_details = sort_score_details(raw_score_details)

    score_details, predictions = apply_decision_policy(
        raw_score_details,
        decision_policy=args.decision_policy,
        yes_no_positive_bias=args.yes_no_positive_bias,
        multiple_choice_positive_bias=args.multiple_choice_positive_bias,
    )

    write_json(args.output_file, predictions)

    if args.score_details_file is not None:
        write_json(args.score_details_file, score_details)

    print(f"Wrote {len(predictions)} predictions to {args.output_file}")
    print(f"Applied decision policy: {args.decision_policy}")
    if args.score_details_file is not None:
        print(f"Wrote score details to {args.score_details_file}")


if __name__ == "__main__":
    main()
