from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.timeblind.question_features import (
    detect_question_buckets,
    extract_question_semantic_features,
    split_multiple_choice_options,
)

HUB_MODEL_SPECS = {
    "vjepa2_1_vit_gigantic_384": {
        "checkpoint": "vjepa2_1_vitG_384",
        "checkpoint_key": "target_encoder",
        "crop_size": 384,
        "frames_per_clip": 64,
    },
}

SUMMARY_FIELDS: tuple[str, ...] = (
    "motion_energy",
    "temporal_span",
    "phase_shift",
    "active_ratio",
    "peak_ratio",
)
TEMPORAL_PROFILE_FIELDS: tuple[str, ...] = (
    "motion_profile",
    "duration_profile",
    "repetition_profile",
    "order_profile",
    "trajectory_profile",
    "state_profile",
    "force_profile",
    "event_profile",
)
TEMPORAL_SIGNAL_FIELDS: tuple[str, ...] = (
    "speed_signal",
    "duration_signal",
    "repetition_signal",
    "order_signal",
    "trajectory_signal",
    "state_signal",
    "force_signal",
    "event_signal",
)
TEMPORAL_FEATURE_FIELDS: tuple[str, ...] = TEMPORAL_PROFILE_FIELDS + TEMPORAL_SIGNAL_FIELDS


@dataclass(frozen=True)
class VideoTemporalSummary:
    motion_energy: float
    temporal_span: float
    phase_shift: float
    active_ratio: float
    peak_ratio: float


def _direction_from_text(
    text: str,
    *,
    positive_terms: tuple[str, ...],
    negative_terms: tuple[str, ...],
) -> float:
    positive_match = any(term in text for term in positive_terms)
    negative_match = any(term in text for term in negative_terms)
    if positive_match and not negative_match:
        return 1.0
    if negative_match and not positive_match:
        return -1.0
    return 1.0


def _duration_direction(text: str) -> float:
    if any(term in text for term in ("shorter", "brief", "briefly")):
        return -1.0
    if any(term in text for term in ("longer", "long", "approximately", "for ")) and not re.search(
        r"\b(?:1|2|3|4|5|6)\s*seconds?\b",
        text,
    ):
        return 1.0

    numbers = [float(match) for match in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        return 1.0
    return 1.0 if max(numbers) >= 7.0 else -1.0


def extract_temporal_feature_scores(summary: VideoTemporalSummary, text: str) -> dict[str, float]:
    lowered = text.lower()
    buckets = detect_question_buckets(text)
    semantics = extract_question_semantic_features(text)

    profiles = {
        "motion_profile": summary.motion_energy + 0.5 * summary.peak_ratio,
        "duration_profile": summary.active_ratio + 0.4 * summary.motion_energy,
        "repetition_profile": summary.peak_ratio + 0.5 * summary.active_ratio,
        "order_profile": summary.phase_shift + 0.5 * summary.temporal_span,
        "trajectory_profile": 0.8 * summary.temporal_span + 0.4 * summary.phase_shift,
        "state_profile": (
            0.7 * summary.temporal_span + 0.35 * summary.phase_shift + 0.2 * summary.motion_energy
        ),
        "force_profile": 0.6 * summary.motion_energy + 0.6 * summary.temporal_span,
        "event_profile": (
            0.4 * summary.motion_energy
            + 0.3 * summary.temporal_span
            + 0.2 * summary.active_ratio
            + 0.1 * summary.peak_ratio
        ),
    }

    order_direction = semantics["order_polarity"]
    if math.isclose(order_direction, 0.0, abs_tol=1e-6):
        order_direction = -1.0 if semantics["simultaneity"] > 0.0 else 1.0
    trajectory_direction = semantics["distance_polarity"] or 1.0
    state_direction = semantics["open_closed_polarity"] or 1.0

    signals = {
        "speed_signal": 0.0,
        "duration_signal": 0.0,
        "repetition_signal": 0.0,
        "order_signal": 0.0,
        "trajectory_signal": 0.0,
        "state_signal": 0.0,
        "force_signal": 0.0,
        "event_signal": 0.0,
    }

    if "speed" in buckets:
        speed_direction = semantics["speed_polarity"] or _direction_from_text(
            lowered,
            positive_terms=("faster", "quick", "rapid"),
            negative_terms=("slower", "slow"),
        )
        signals["speed_signal"] = speed_direction * profiles["motion_profile"]

    if "duration" in buckets:
        signals["duration_signal"] = _duration_direction(lowered) * profiles["duration_profile"]

    if "repetition_count" in buckets:
        repetition_direction = _direction_from_text(
            lowered,
            positive_terms=("second", "third", "again", "repeat", "twice", "times"),
            negative_terms=("first", "once"),
        )
        signals["repetition_signal"] = repetition_direction * profiles["repetition_profile"]

    if "order_alignment" in buckets:
        signals["order_signal"] = order_direction * profiles["order_profile"]

    if "direction_trajectory" in buckets:
        signals["trajectory_signal"] = trajectory_direction * profiles["trajectory_profile"]

    if "state_change" in buckets:
        signals["state_signal"] = state_direction * profiles["state_profile"]

    if "force_magnitude" in buckets:
        force_direction = _direction_from_text(
            lowered,
            positive_terms=("harder", "stronger", "farther", "higher", "bigger", "moves"),
            negative_terms=("softer", "weaker", "closer", "lower", "smaller", "without", "does not"),
        )
        signals["force_signal"] = force_direction * profiles["force_profile"]

    if buckets == ("other",):
        signals["event_signal"] = profiles["event_profile"]

    return profiles | signals


def temporal_statement_score(summary: VideoTemporalSummary, text: str) -> float:
    feature_scores = extract_temporal_feature_scores(summary, text)
    score = sum(feature_scores[name] for name in TEMPORAL_SIGNAL_FIELDS)
    if math.isclose(score, 0.0, abs_tol=1e-6):
        score = feature_scores["event_profile"]
    return float(score)


def temporal_candidate_delta_from_summary(
    summary: VideoTemporalSummary,
    *,
    question: str,
    answer_type: str,
) -> float:
    if answer_type == "multiple_choice":
        option_a, option_b = split_multiple_choice_options(question)
        if option_a and option_b:
            return temporal_statement_score(summary, option_a) - temporal_statement_score(summary, option_b)
    return temporal_statement_score(summary, question)


class VJepaTemporalEncoder:
    def __init__(
        self,
        model_id: str,
        *,
        device: Any,
        frames_per_clip: int | None = None,
    ) -> None:
        try:
            import numpy as np
            import torch
            from decord import VideoReader, cpu
            from transformers import AutoModel, AutoVideoProcessor
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise RuntimeError(
                "V-JEPA dependencies are missing. Ensure transformers and decord are available "
                "before using the molmo2_vjepa2 backend."
            ) from exc

        self._np = np
        self._torch = torch
        self._video_reader_cls = VideoReader
        self._cpu = cpu
        self._device = device
        self._processor = None
        self._hub_crop_size: int | None = None
        self._decode_height: int = -1
        self._decode_width: int = -1
        self._decode_num_threads = max(
            1,
            int(
                os.environ.get(
                    "TIMEBLIND_VJEPA_DECODE_THREADS",
                    os.environ.get("SLURM_CPUS_PER_TASK", "4"),
                )
            ),
        )

        hub_entry = self._maybe_hub_entry(model_id)
        if hub_entry is not None:
            self._model, hub_frames, tubelet_size, crop_size = self._load_torchhub_model(hub_entry)
            self._hub_crop_size = crop_size
            decode_size = int(round(crop_size * 256 / 224))
            self._decode_height = decode_size
            self._decode_width = decode_size
            self._frames_per_clip = frames_per_clip or hub_frames
            self._tubelet_size = tubelet_size
        else:
            self._processor = AutoVideoProcessor.from_pretrained(model_id)
            self._model = AutoModel.from_pretrained(model_id, dtype="auto")
            self._frames_per_clip = frames_per_clip or getattr(self._model.config, "frames_per_clip", None) or 64
            self._tubelet_size = max(1, int(getattr(self._model.config, "tubelet_size", 2)))

        self._model.to(self._device)
        self._model.eval()
        self._summary_cache: dict[Path, VideoTemporalSummary] = {}

    def summarize_video(self, video_path: Path) -> VideoTemporalSummary:
        cached = self._summary_cache.get(video_path)
        if cached is not None:
            return cached

        features = self._encode_video(video_path)

        summary = self._summarize_features(features)
        self._summary_cache[video_path] = summary
        return summary

    def candidate_delta(self, summary: VideoTemporalSummary, *, question: str, answer_type: str) -> float:
        return temporal_candidate_delta_from_summary(
            summary,
            question=question,
            answer_type=answer_type,
        )

    def _sample_frames(self, video_path: Path) -> Any:
        reader = self._video_reader_cls(
            str(video_path),
            ctx=self._cpu(0),
            width=self._decode_width,
            height=self._decode_height,
            num_threads=self._decode_num_threads,
        )
        total_frames = len(reader)
        if total_frames <= 0:
            raise RuntimeError(f"Video {video_path} has no readable frames")
        indices = self._np.linspace(0, total_frames - 1, self._frames_per_clip, dtype=int)
        return reader.get_batch(indices.tolist()).asnumpy()

    def _encode_video(self, video_path: Path) -> Any:
        frames = self._sample_frames(video_path)
        if self._hub_crop_size is not None:
            processed = self._preprocess_torchhub_frames(frames, crop_size=self._hub_crop_size)
            with self._torch.inference_mode():
                return self._model(processed)

        assert self._processor is not None
        inputs = self._processor(frames, return_tensors="pt")
        inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self._torch.inference_mode():
            return self._model.get_vision_features(**inputs)

    def _summarize_features(self, features: Any) -> VideoTemporalSummary:
        temporal_states = self._to_temporal_states(features).float()
        if temporal_states.shape[0] == 1:
            temporal_states = temporal_states.repeat(2, 1)

        diffs = temporal_states[1:] - temporal_states[:-1]
        diff_norms = diffs.norm(dim=-1)
        motion_energy = float(diff_norms.mean().item()) if diff_norms.numel() else 0.0
        temporal_span = float((temporal_states[-1] - temporal_states[0]).norm().item())
        midpoint = max(1, temporal_states.shape[0] // 2)
        phase_shift = float(
            (temporal_states[:midpoint].mean(dim=0) - temporal_states[midpoint:].mean(dim=0)).norm().item()
        )
        active_ratio = float((diff_norms > diff_norms.mean()).float().mean().item()) if diff_norms.numel() else 0.0
        std = float(diff_norms.std(unbiased=False).item()) if diff_norms.numel() > 1 else 0.0
        peak_threshold = motion_energy + std
        peak_ratio = (
            float((diff_norms > peak_threshold).float().mean().item())
            if diff_norms.numel()
            else 0.0
        )
        return VideoTemporalSummary(
            motion_energy=motion_energy,
            temporal_span=temporal_span,
            phase_shift=phase_shift,
            active_ratio=active_ratio,
            peak_ratio=peak_ratio,
        )

    def _to_temporal_states(self, features: Any) -> Any:
        tensor = features[0] if isinstance(features, (tuple, list)) else features
        if getattr(tensor, "shape", None) is None:
            raise RuntimeError("Unexpected V-JEPA feature output")

        if tensor.ndim >= 1 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim == 1:
            return tensor.unsqueeze(0)
        if tensor.ndim == 2:
            target_steps = min(
                max(4, self._frames_per_clip // self._tubelet_size),
                int(tensor.shape[0]),
            )
            chunk = max(1, int(tensor.shape[0]) // target_steps)
            return tensor[: target_steps * chunk].reshape(target_steps, chunk, tensor.shape[-1]).mean(dim=1)

        hidden_axis = tensor.ndim - 1
        expected_steps = max(4, self._frames_per_clip // self._tubelet_size)
        time_axis = min(
            range(tensor.ndim - 1),
            key=lambda axis: abs(int(tensor.shape[axis]) - expected_steps),
        )
        permuted_axes = [time_axis] + [axis for axis in range(tensor.ndim - 1) if axis != time_axis] + [hidden_axis]
        tensor = tensor.permute(*permuted_axes)
        return tensor.reshape(tensor.shape[0], -1, tensor.shape[-1]).mean(dim=1)

    def _maybe_hub_entry(self, model_id: str) -> str | None:
        if model_id.startswith("torchhub:"):
            return model_id.split(":", 1)[1]
        if model_id in HUB_MODEL_SPECS:
            return model_id
        return None

    def _load_torchhub_model(self, hub_entry: str) -> tuple[Any, Any, int, int]:
        spec = HUB_MODEL_SPECS.get(hub_entry)
        if spec is None:
            raise ValueError(f"Unsupported torch.hub V-JEPA entry: {hub_entry}")

        encoder, _predictor = self._torch.hub.load(
            "facebookresearch/vjepa2",
            hub_entry,
            pretrained=False,
            trust_repo=True,
        )
        checkpoint_url = f"https://dl.fbaipublicfiles.com/vjepa2/{spec['checkpoint']}.pt"
        state_dict = self._torch.hub.load_state_dict_from_url(checkpoint_url, map_location="cpu")
        checkpoint_key = str(spec["checkpoint_key"])
        encoder_state_dict = self._clean_backbone_key(state_dict[checkpoint_key])
        encoder.load_state_dict(encoder_state_dict, strict=True)
        return (
            encoder,
            int(spec["frames_per_clip"]),
            int(getattr(encoder, "tubelet_size", 2)),
            int(spec["crop_size"]),
        )

    def _clean_backbone_key(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in state_dict.items():
            cleaned[key.replace("module.", "").replace("backbone.", "")] = value
        return cleaned

    def _preprocess_torchhub_frames(self, frames: Any, *, crop_size: int) -> Any:
        tensor = self._torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
        _, _, height, width = tensor.shape
        short_side = int(crop_size * 256 / 224)
        scale = short_side / float(min(height, width))
        resized_height = max(crop_size, int(round(height * scale)))
        resized_width = max(crop_size, int(round(width * scale)))
        tensor = self._torch.nn.functional.interpolate(
            tensor,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        top = max(0, (resized_height - crop_size) // 2)
        left = max(0, (resized_width - crop_size) // 2)
        tensor = tensor[:, :, top : top + crop_size, left : left + crop_size]

        mean = self._torch.tensor((0.485, 0.456, 0.406), dtype=tensor.dtype).view(1, 3, 1, 1)
        std = self._torch.tensor((0.229, 0.224, 0.225), dtype=tensor.dtype).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor.permute(1, 0, 2, 3).unsqueeze(0).to(self._device)
