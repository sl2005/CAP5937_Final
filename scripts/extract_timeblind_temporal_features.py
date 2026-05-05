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

from experiments.timeblind.dataset import group_instances, load_trials
from experiments.timeblind.vjepa import (
    TEMPORAL_FEATURE_FIELDS,
    VJepaTemporalEncoder,
    extract_temporal_feature_scores,
    temporal_candidate_delta_from_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract independent V-JEPA temporal summaries and question-conditioned temporal "
            "features for the TimeBlind dataset."
        )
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
        help="Where to write the temporal feature JSON artifact.",
    )
    parser.add_argument(
        "--limit-instances",
        type=int,
        default=None,
        help="Only process the first N four-trial instances.",
    )
    parser.add_argument(
        "--vjepa-model-id",
        type=str,
        default="torchhub:vjepa2_1_vit_gigantic_384",
        help="Model ID for the V-JEPA temporal branch.",
    )
    parser.add_argument(
        "--vjepa-frames-per-clip",
        type=int,
        default=64,
        help="Number of frames sampled per clip for V-JEPA.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device to use (for example: auto, cuda, cuda:0, cpu).",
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
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N processed trials.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=200,
        help="Write a checkpoint copy of the output file every N processed trials. Set to 0 to disable.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> object:
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def write_details(path: Path, details: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(details, handle, indent=2)
    tmp_path.replace(path)


def main() -> None:
    args = parse_args()

    args.hf_home.mkdir(parents=True, exist_ok=True)
    args.torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(args.hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(args.torch_home))

    trials = load_trials(args.dataset_path, args.benchmark_root)
    instances = group_instances(trials)
    if args.limit_instances is not None:
        instances = instances[: args.limit_instances]
    selected_trials = [trial for instance in instances for trial in instance.trials]
    total_trials = len(selected_trials)
    total_unique_videos = len({trial.video_relpath for trial in selected_trials})

    details: list[dict[str, object]] = []
    processed_indices: set[int] = set()
    seen_videos: set[str] = set()
    if args.output_file.exists():
        with args.output_file.open("r", encoding="utf-8") as handle:
            loaded_details = json.load(handle)
        if not isinstance(loaded_details, list):
            raise RuntimeError(f"Expected {args.output_file} to contain a JSON list for resume support")
        details = loaded_details
        processed_indices = {
            int(detail["index"])
            for detail in details
            if isinstance(detail, dict) and "index" in detail
        }
        seen_videos = {
            str(detail["video_path"])
            for detail in details
            if isinstance(detail, dict) and "video_path" in detail
        }
        selected_trials = [trial for trial in selected_trials if trial.index not in processed_indices]
        print(
            {
                "resume_file": str(args.output_file),
                "existing_records": len(details),
                "remaining_trials": len(selected_trials),
                "processed_unique_videos": len(seen_videos),
                "total_unique_videos": total_unique_videos,
            },
            flush=True,
        )

    if not selected_trials:
        write_details(args.output_file, details)
        print(
            {
                "already_complete": str(args.output_file),
                "records": len(details),
                "total_trials": total_trials,
            },
            flush=True,
        )
        return

    encoder = VJepaTemporalEncoder(
        args.vjepa_model_id,
        device=resolve_device(args.device),
        frames_per_clip=args.vjepa_frames_per_clip,
    )

    starting_count = len(details)
    for remaining_index, trial in enumerate(selected_trials, start=1):
        summary = encoder.summarize_video(trial.video_path)
        seen_videos.add(str(trial.video_relpath))
        feature_scores = extract_temporal_feature_scores(summary, trial.raw_question)
        details.append(
            {
                "index": trial.index,
                "sample_id": trial.sample_id,
                "role": trial.role,
                "video_path": trial.video_relpath,
                "question": trial.prompt_question,
                "answer_type": trial.answer_type,
                "backend": "vjepa_temporal",
                "model_id": args.vjepa_model_id,
                "vjepa_delta": temporal_candidate_delta_from_summary(
                    summary,
                    question=trial.raw_question,
                    answer_type=trial.answer_type,
                ),
                "vjepa_summary": {
                    "motion_energy": summary.motion_energy,
                    "temporal_span": summary.temporal_span,
                    "phase_shift": summary.phase_shift,
                    "active_ratio": summary.active_ratio,
                    "peak_ratio": summary.peak_ratio,
                },
                "temporal_feature_scores": {
                    name: float(feature_scores[name])
                    for name in TEMPORAL_FEATURE_FIELDS
                },
                "temporal_signal_source": "independent_summary",
            }
        )
        processed_total = starting_count + remaining_index
        if args.progress_every > 0 and (processed_total % args.progress_every == 0 or processed_total == total_trials):
            print(
                {
                    "processed_trials": processed_total,
                    "total_trials": total_trials,
                    "processed_unique_videos": len(seen_videos),
                    "total_unique_videos": total_unique_videos,
                    "latest_index": trial.index,
                },
                flush=True,
            )
        if args.checkpoint_every > 0 and processed_total % args.checkpoint_every == 0:
            write_details(args.output_file, details)
            print(
                {
                    "checkpoint_written": str(args.output_file),
                    "processed_trials": processed_total,
                },
                flush=True,
            )

    write_details(args.output_file, details)

    print(f"Wrote {len(details)} temporal feature records to {args.output_file}")


if __name__ == "__main__":
    main()
