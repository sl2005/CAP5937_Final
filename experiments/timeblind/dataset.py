from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ANSWER_OPTIONS = {
    "yes_no": ("Yes", "No"),
    "multiple_choice": ("A", "B"),
}

PROMPT_STYLES = ("default", "temporal-guidance")


def _temporal_guidance_prefix() -> str:
    return (
        "Analyze the full temporal sequence of the video, especially motion, speed, duration, "
        "order, repetition, trajectory, and visible state changes. Then answer the question: "
    )


def format_question(question: str, answer_type: str, *, prompt_style: str = "default") -> str:
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"Unsupported prompt style: {prompt_style}")
    prompt_body = question if prompt_style == "default" else f"{_temporal_guidance_prefix()}{question}"
    if answer_type == "yes_no":
        return f"{prompt_body} Please output Yes or No only."
    if answer_type == "multiple_choice":
        return f"{prompt_body} Please output A or B only."
    raise ValueError(f"Unsupported answer type: {answer_type}")


@dataclass(frozen=True)
class TrialSample:
    index: int
    sample_id: int
    role: int
    video_relpath: str
    video_path: Path
    raw_question: str
    prompt_question: str
    answer_type: str
    answer: str | None

    @property
    def candidate_answers(self) -> tuple[str, ...]:
        return ANSWER_OPTIONS[self.answer_type]


@dataclass(frozen=True)
class InstanceBatch:
    sample_id: int
    trials: tuple[TrialSample, TrialSample, TrialSample, TrialSample]


def load_trials(dataset_path: Path, benchmark_root: Path, *, prompt_style: str = "default") -> list[TrialSample]:
    trials: list[TrialSample] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            index = int(item["index"])
            answer_type = item["type"]
            video_relpath = item["video_path"]
            trials.append(
                TrialSample(
                    index=index,
                    sample_id=index // 4,
                    role=index % 4,
                    video_relpath=video_relpath,
                    video_path=benchmark_root / video_relpath,
                    raw_question=item["question"],
                    prompt_question=format_question(item["question"], answer_type, prompt_style=prompt_style),
                    answer_type=answer_type,
                    answer=item.get("answer"),
                )
            )
    return trials


def group_instances(trials: Iterable[TrialSample]) -> list[InstanceBatch]:
    grouped: dict[int, dict[int, TrialSample]] = {}
    for trial in trials:
        grouped.setdefault(trial.sample_id, {})[trial.role] = trial

    instances: list[InstanceBatch] = []
    for sample_id in sorted(grouped):
        role_map = grouped[sample_id]
        if set(role_map) != {0, 1, 2, 3}:
            raise ValueError(f"Sample {sample_id} is incomplete: roles={sorted(role_map)}")
        instances.append(
            InstanceBatch(
                sample_id=sample_id,
                trials=(role_map[0], role_map[1], role_map[2], role_map[3]),
            )
        )
    return instances
