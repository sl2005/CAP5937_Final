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

from experiments.timeblind.dataset import load_trials


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp_path.replace(path)


def write_npz_atomic(path: Path, *, np: object, **arrays: object) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract frozen Molmo2 per-frame temporal features for a lightweight question-conditioned "
            "attention adapter."
        )
    )
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmark")
    parser.add_argument("--dataset-path", type=Path, default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default="allenai/Molmo2-4B")
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--max-fps", type=float, default=32.0)
    parser.add_argument(
        "--adapter-max-frames",
        type=int,
        default=96,
        help="Keep at most this many evenly-spaced frame embeddings per trial.",
    )
    parser.add_argument("--limit-instances", type=int, default=None)
    parser.add_argument("--hf-home", type=Path, default=ROOT / "outputs" / "hf-cache")
    parser.add_argument("--torch-home", type=Path, default=ROOT / "outputs" / "torch-hub")
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def _trial_feature_path(output_dir: Path, index: int) -> Path:
    return output_dir / "trials" / f"{index:06d}.npz"


def _select_frame_indices(*, np: object, num_frames: int, max_frames: int) -> object:
    if num_frames <= max_frames:
        return np.arange(num_frames, dtype=np.int64)
    return np.linspace(0, num_frames - 1, num=max_frames, dtype=np.int64)


def main() -> None:
    args = parse_args()
    try:
        import numpy as np
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("Missing dependencies for Molmo temporal feature extraction") from exc

    args.hf_home.mkdir(parents=True, exist_ok=True)
    args.torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(args.hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(args.torch_home))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    trials = load_trials(args.dataset_path, args.benchmark_root)
    if args.limit_instances is not None:
        trials = [trial for trial in trials if trial.sample_id < args.limit_instances]

    trial_dir = args.output_dir / "trials"
    trial_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    summary_path = args.output_dir / "summary.json"

    processor = AutoProcessor.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype="auto",
        device_map=args.device_map,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        dtype="auto",
        device_map=args.device_map,
    )
    model.eval()
    device = next(model.parameters()).device
    tokenizer = processor.tokenizer
    embedding_layer = model.get_input_embeddings()

    manifest = {
        "model_id": args.model_id,
        "max_fps": args.max_fps,
        "adapter_max_frames": args.adapter_max_frames,
        "num_trials": len(trials),
    }
    write_json(manifest_path, manifest)

    existing = sorted(trial_dir.glob("*.npz"))
    processed_indices = {int(path.stem) for path in existing if path.stem.isdigit()}
    print(
        {
            "output_dir": str(args.output_dir),
            "existing_records": len(processed_indices),
            "remaining_trials": len([trial for trial in trials if trial.index not in processed_indices]),
        },
        flush=True,
    )

    extracted = 0
    for trial in trials:
        feature_path = _trial_feature_path(args.output_dir, trial.index)
        if feature_path.exists():
            continue

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": trial.prompt_question},
                    {"type": "video", "video": str(trial.video_path)},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            videos_kwargs={"max_fps": args.max_fps},
        )
        model_inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        question_inputs = tokenizer(
            trial.prompt_question,
            return_tensors="pt",
            add_special_tokens=False,
        )
        question_ids = question_inputs["input_ids"].to(device)

        with torch.inference_mode():
            outputs = model(
                **model_inputs,
                output_hidden_states=False,
                use_cache=False,
                logits_to_keep=1,
            )
            if outputs.image_hidden_states is None:
                raise RuntimeError(f"Molmo did not return image_hidden_states for trial {trial.index}")
            image_hidden_states = outputs.image_hidden_states.detach()
            question_embedding = embedding_layer(question_ids).mean(dim=1).squeeze(0).detach()

        video_grids = inputs.get("video_grids")
        if video_grids is None:
            raise RuntimeError(f"Molmo inputs are missing video_grids for trial {trial.index}")
        num_frames = int(video_grids[0, 0].item())
        pooled_h = int(video_grids[0, 1].item())
        pooled_w = int(video_grids[0, 2].item())
        tokens_per_frame = pooled_h * pooled_w
        if image_hidden_states.shape[0] != num_frames * tokens_per_frame:
            raise RuntimeError(
                "Unexpected Molmo image_hidden_states length for trial "
                f"{trial.index}: got {tuple(image_hidden_states.shape)}, "
                f"expected first dim {num_frames * tokens_per_frame}"
            )
        frame_features = image_hidden_states.reshape(num_frames, tokens_per_frame, -1).mean(dim=1)
        selected_indices = _select_frame_indices(np=np, num_frames=num_frames, max_frames=args.adapter_max_frames)
        selected_frame_features = frame_features[selected_indices]

        padded_frames = torch.zeros(
            (args.adapter_max_frames, selected_frame_features.shape[-1]),
            dtype=selected_frame_features.dtype,
            device=selected_frame_features.device,
        )
        padded_mask = torch.zeros(args.adapter_max_frames, dtype=torch.bool, device=selected_frame_features.device)
        keep = min(args.adapter_max_frames, selected_frame_features.shape[0])
        padded_frames[:keep] = selected_frame_features[:keep]
        padded_mask[:keep] = True

        write_npz_atomic(
            feature_path,
            np=np,
            index=np.asarray(trial.index, dtype=np.int64),
            sample_id=np.asarray(trial.sample_id, dtype=np.int64),
            role=np.asarray(trial.role, dtype=np.int64),
            answer_type=np.asarray(trial.answer_type),
            num_frames=np.asarray(num_frames, dtype=np.int64),
            frame_features=padded_frames.cpu().numpy().astype(np.float16),
            frame_mask=padded_mask.cpu().numpy().astype(bool),
            question_embedding=question_embedding.cpu().numpy().astype(np.float16),
        )
        extracted += 1
        if args.progress_every > 0 and extracted % args.progress_every == 0:
            print(
                {
                    "extracted_trials": extracted,
                    "last_index": trial.index,
                    "sample_id": trial.sample_id,
                    "num_frames": num_frames,
                },
                flush=True,
            )

    completed = len(list(trial_dir.glob("*.npz")))
    write_json(
        summary_path,
        {
            **manifest,
            "completed_records": completed,
            "trial_dir": str(trial_dir),
        },
    )
    print(f"Wrote {completed} temporal feature records to {trial_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
