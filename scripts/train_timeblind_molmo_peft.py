#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import PROMPT_STYLES, TrialSample, group_instances, load_trials  # noqa: E402


@dataclass(frozen=True)
class TrainExample:
    sample_id: int
    index: int
    prompt_text: str
    video_path: Path
    answer_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Molmo2 with LoRA/DoRA for TimeBlind on a selected answer type."
    )
    parser.add_argument("--model-id", type=str, default="allenai/Molmo2-4B")
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmark")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, default=ROOT / "outputs" / "hf-cache")
    parser.add_argument("--torch-home", type=Path, default=ROOT / "outputs" / "torch-hub")
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="default")
    parser.add_argument("--answer-type", choices=("yes_no", "multiple_choice"), default="multiple_choice")
    parser.add_argument(
        "--train-task",
        choices=("answer", "yn_polarity_contrastive"),
        default="answer",
        help=(
            "Training objective. 'answer' imitates per-trial labels; "
            "'yn_polarity_contrastive' trains per-video paired YN polarity completions."
        ),
    )
    parser.add_argument("--method", choices=("lora", "dora"), default="lora")
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional Transformers device_map for model sharding, e.g. 'auto' for multi-GPU inference/training.",
    )
    parser.add_argument("--max-fps", type=float, default=32.0)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--target-modules", type=str, default="att_proj,attn_out")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_examples(
    dataset_path: Path,
    benchmark_root: Path,
    *,
    prompt_style: str,
    answer_type: str,
    train_limit: int | None,
) -> list[TrainExample]:
    trials = load_trials(dataset_path, benchmark_root, prompt_style=prompt_style)
    examples = [
        TrainExample(
            sample_id=trial.sample_id,
            index=trial.index,
            prompt_text=trial.prompt_question,
            video_path=trial.video_path,
            answer_text=str(trial.answer),
        )
        for trial in trials
        if trial.answer_type == answer_type and trial.answer is not None
    ]
    if train_limit is not None:
        return examples[:train_limit]
    return examples


def _format_yn_polarity_candidate(q1_answer: str, q2_answer: str) -> str:
    return f"Q1: {q1_answer}, Q2: {q2_answer}"


def _build_yn_polarity_prompt(q1_text: str, q2_text: str) -> str:
    return (
        "Below are two related yes/no questions about the SAME video. They describe "
        "opposite scenarios, so exactly one question should be answered Yes and the "
        "other should be answered No. Read both questions carefully and choose the "
        "coherent polarity assignment.\n\n"
        f"Question 1: {q1_text}\n"
        f"Question 2: {q2_text}\n\n"
        "Output your answer in this exact format: 'Q1: <Yes or No>, Q2: <Yes or No>'."
    )


def build_yn_polarity_examples(
    dataset_path: Path,
    benchmark_root: Path,
    *,
    prompt_style: str,
    train_limit: int | None,
) -> list[TrainExample]:
    if prompt_style != "default":
        raise ValueError("yn_polarity_contrastive uses raw paired questions; use --prompt-style default.")
    trials = load_trials(dataset_path, benchmark_root, prompt_style=prompt_style)
    examples: list[TrainExample] = []
    for instance in group_instances(trials):
        group = instance.trials
        if any(t.answer_type != "yes_no" for t in group):
            continue
        if not (
            group[0].video_path == group[2].video_path
            and group[1].video_path == group[3].video_path
            and group[0].raw_question == group[1].raw_question
            and group[2].raw_question == group[3].raw_question
            and group[0].raw_question != group[2].raw_question
        ):
            continue
        for q1_trial, q2_trial in ((group[0], group[2]), (group[1], group[3])):
            if q1_trial.answer is None or q2_trial.answer is None:
                continue
            q1 = "Yes" if str(q1_trial.answer).lower() == "yes" else "No"
            q2 = "Yes" if str(q2_trial.answer).lower() == "yes" else "No"
            examples.append(
                TrainExample(
                    sample_id=q1_trial.sample_id,
                    index=q1_trial.index,
                    prompt_text=_build_yn_polarity_prompt(q1_trial.raw_question, q2_trial.raw_question),
                    video_path=q1_trial.video_path,
                    answer_text=_format_yn_polarity_candidate(q1, q2),
                )
            )
    if train_limit is not None:
        return examples[:train_limit]
    return examples


def make_messages(example: TrainExample, answer_text: str | None = None) -> list[dict[str, Any]]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": example.prompt_text},
                {"type": "video", "video": str(example.video_path)},
            ],
        }
    ]
    if answer_text is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer_text}],
            }
        )
    return messages


def tokenize_example(
    processor: Any,
    device: torch.device,
    example: TrainExample,
    *,
    max_fps: float | None,
) -> tuple[dict[str, Any], torch.Tensor]:
    processor_kwargs: dict[str, Any] = {
        "tokenize": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    if max_fps is not None:
        processor_kwargs["videos_kwargs"] = {"max_fps": max_fps}

    answer_inputs = processor.apply_chat_template(
        make_messages(example, example.answer_text),
        add_generation_prompt=False,
        **processor_kwargs,
    )
    input_ids = answer_inputs["input_ids"]
    answer_token_ids = processor.tokenizer.encode(example.answer_text, add_special_tokens=False)
    if not answer_token_ids:
        raise RuntimeError(
            f"Answer text produced no tokens for sample_id={example.sample_id} index={example.index}:"
            f" {example.answer_text!r}"
        )
    if input_ids.shape[1] < len(answer_token_ids):
        raise RuntimeError(
            f"Tokenized input shorter than answer suffix for sample_id={example.sample_id}"
            f" index={example.index}: input_len={input_ids.shape[1]} answer_len={len(answer_token_ids)}"
        )
    answer_suffix = input_ids[0, -len(answer_token_ids) :].tolist()
    if answer_suffix != answer_token_ids:
        raise RuntimeError(
            f"Answer suffix mismatch for sample_id={example.sample_id} index={example.index}:"
            f" expected={answer_token_ids} got={answer_suffix}"
        )
    labels = torch.full_like(input_ids, -100)
    labels[:, -len(answer_token_ids) :] = input_ids[:, -len(answer_token_ids) :]
    supervised_tokens = int((labels != -100).sum().item())
    if supervised_tokens <= 0:
        raise RuntimeError(
            f"No supervised answer tokens for sample_id={example.sample_id} index={example.index}"
        )
    model_inputs = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in answer_inputs.items()
    }
    return model_inputs, labels.to(device)


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def get_vision_backbone(model: Any) -> torch.nn.Module:
    candidates = [
        getattr(getattr(model, "model", None), "vision_backbone", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "vision_backbone", None),
        getattr(
            getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None),
            "vision_backbone",
            None,
        ),
    ]
    for candidate in candidates:
        if candidate is not None:
            return candidate
    raise RuntimeError("Could not locate Molmo vision_backbone for freezing.")


def freeze_module(module: torch.nn.Module) -> None:
    module.requires_grad_(False)
    module.eval()


def install_no_grad_forward(module: torch.nn.Module) -> None:
    original_forward = module.forward

    def wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        with torch.no_grad():
            return original_forward(*args, **kwargs)

    module.forward = wrapped_forward  # type: ignore[assignment]


def install_safe_build_input_embeddings(model: Any) -> None:
    target = getattr(model, "model", None)
    if target is None or not hasattr(target, "build_input_embeddings"):
        raise RuntimeError("Could not locate Molmo multimodal model for safe embedding patch.")
    if getattr(target, "_copilot_safe_build_input_embeddings", False):
        return

    def safe_build_input_embeddings(
        self: Any,
        input_ids: torch.LongTensor,
        images: torch.FloatTensor | None = None,
        token_pooling: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_ids_clean = input_ids * (input_ids != -1).to(input_ids.dtype)
        x = self.transformer.wte(input_ids_clean)

        image_features: torch.Tensor | None = None
        if images is not None:
            image_features = self.vision_backbone(images, token_pooling).to(x.device)
            is_image_patch = input_ids_clean.view(-1) == self.config.image_patch_id
            assert int(is_image_patch.sum().item()) == len(image_features)
            flat = x.reshape(-1, x.shape[-1]).clone()
            flat[is_image_patch] = flat[is_image_patch] + image_features.to(flat.dtype)
            x = flat.view_as(x)

        x = self.transformer.emb_drop(x)
        return x, image_features

    target.build_input_embeddings = MethodType(safe_build_input_embeddings, target)
    target._copilot_safe_build_input_embeddings = True


def save_processor_pretrained(processor: Any, save_directory: Path) -> None:
    if not hasattr(processor, "audio_tokenizer"):
        processor.audio_tokenizer = None
    processor.save_pretrained(save_directory)


def main() -> None:
    args = parse_args()
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor, get_linear_schedule_with_warmup
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PEFT training dependencies are missing. Install the environment from environment.yml."
        ) from exc

    args.hf_home.mkdir(parents=True, exist_ok=True)
    args.torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(args.hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(args.torch_home))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Molmo PEFT training.")
    input_device = torch.device("cuda:0")
    dtype = torch.bfloat16
    set_seed(args.seed)

    if args.train_task == "yn_polarity_contrastive":
        examples = build_yn_polarity_examples(
            args.dataset_path,
            args.benchmark_root,
            prompt_style=args.prompt_style,
            train_limit=args.train_limit,
        )
    else:
        examples = build_examples(
            args.dataset_path,
            args.benchmark_root,
            prompt_style=args.prompt_style,
            answer_type=args.answer_type,
            train_limit=args.train_limit,
        )
    if not examples:
        raise RuntimeError("No training examples found for the selected answer type.")

    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    model_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
    if args.device_map is not None:
        model_kwargs["device_map"] = args.device_map
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, **model_kwargs)
    if args.device_map is None:
        model.to(input_device)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    install_safe_build_input_embeddings(model)

    vision_backbone = get_vision_backbone(model)
    freeze_module(vision_backbone)
    install_no_grad_forward(vision_backbone)

    target_modules = [module.strip() for module in args.target_modules.split(",") if module.strip()]
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM,
        use_dora=(args.method == "dora"),
    )
    model = get_peft_model(model, peft_config)
    model.train()
    freeze_module(get_vision_backbone(model))

    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total_params = sum(param.numel() for param in model.parameters())
    print(
        json.dumps(
            {
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_fraction": trainable_params / total_params,
            }
        ),
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(len(examples) / args.gradient_accumulation_steps)
    total_optimizer_steps = max(1, updates_per_epoch * args.num_epochs)
    warmup_steps = int(total_optimizer_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    run_dir = args.output_dir
    model_out_dir = run_dir / "model"
    run_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    optimizer_steps = 0
    train_log: list[dict[str, float | int]] = []
    for epoch in range(args.num_epochs):
        epoch_examples = list(examples)
        random.shuffle(epoch_examples)
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_index, example in enumerate(epoch_examples, start=1):
            model_inputs, labels = tokenize_example(
                processor,
                input_device,
                example,
                max_fps=args.max_fps,
            )
            outputs = model(**model_inputs, labels=labels)
            if not torch.isfinite(outputs.loss.detach()):
                raise RuntimeError(
                    f"Non-finite loss for sample_id={example.sample_id} index={example.index}"
                    f" answer={example.answer_text!r}"
                )
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            running_loss += float(outputs.loss.detach().float().item())

            del model_inputs, labels, outputs

            should_step = step_index % args.gradient_accumulation_steps == 0 or step_index == len(epoch_examples)
            if not should_step:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

            if optimizer_steps % args.log_every == 0 or optimizer_steps == total_optimizer_steps:
                mean_loss = running_loss / min(args.log_every * args.gradient_accumulation_steps, step_index)
                train_log.append(
                    {
                        "epoch": epoch + 1,
                        "optimizer_step": optimizer_steps,
                        "loss": mean_loss,
                        "lr": float(scheduler.get_last_lr()[0]),
                    }
                )
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "optimizer_step": optimizer_steps,
                            "total_optimizer_steps": total_optimizer_steps,
                            "loss": round(mean_loss, 6),
                            "lr": scheduler.get_last_lr()[0],
                        }
                    ),
                    flush=True,
                )
                running_loss = 0.0

    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(model_out_dir, safe_serialization=True)
    save_processor_pretrained(processor, model_out_dir)

    summary = {
        "method": args.method,
        "model_id": args.model_id,
        "train_task": args.train_task,
        "answer_type": args.answer_type,
        "device_map": args.device_map,
        "num_examples": len(examples),
        "num_epochs": args.num_epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "gradient_checkpointing": True,
        "frozen_vision": True,
        "train_log": train_log,
        "elapsed_seconds": time.time() - start_time,
        "model_dir": str(model_out_dir),
    }
    save_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
