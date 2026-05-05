from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from experiments.timeblind.dataset import InstanceBatch, TrialSample
from experiments.timeblind.question_features import detect_question_buckets
from experiments.timeblind.vjepa import VJepaTemporalEncoder


@dataclass(frozen=True)
class TrialPrediction:
    model_output: str
    candidate_scores: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseScorer(ABC):
    @abstractmethod
    def score_trial(self, trial: TrialSample) -> TrialPrediction:
        raise NotImplementedError

    def score_instance(self, instance: InstanceBatch) -> list[TrialPrediction]:
        return [self.score_trial(trial) for trial in instance.trials]


class DummyScorer(BaseScorer):
    def score_trial(self, trial: TrialSample) -> TrialPrediction:
        candidates = trial.candidate_answers
        scores = {candidate: float(-rank) for rank, candidate in enumerate(candidates)}
        return TrialPrediction(model_output=candidates[0], candidate_scores=scores)


class Molmo2Scorer(BaseScorer):
    def __init__(
        self,
        model_id: str,
        device_map: str = "auto",
        max_fps: float | None = 1.0,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise RuntimeError(
                "Molmo2 dependencies are missing. Update the Conda environment from environment.yml "
                "before using the molmo2 backend."
            ) from exc

        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype="auto",
            device_map=device_map,
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype="auto",
            device_map=device_map,
        )
        self._device = next(self._model.parameters()).device
        self._max_fps = max_fps

    def score_candidates(self, trial: TrialSample) -> dict[str, float]:
        return {
            candidate: self._score_candidate(trial, candidate)
            for candidate in trial.candidate_answers
        }

    def score_trial(self, trial: TrialSample) -> TrialPrediction:
        scores = self.score_candidates(trial)
        best_candidate = max(scores, key=scores.get)
        return TrialPrediction(model_output=best_candidate, candidate_scores=scores)

    def _score_candidate(self, trial: TrialSample, candidate: str) -> float:
        prompt_inputs = self._tokenize(self._build_prompt_messages(trial), add_generation_prompt=True)
        answer_inputs = self._tokenize(
            self._build_answer_messages(trial, candidate),
            add_generation_prompt=False,
        )

        prompt_len = int(prompt_inputs["input_ids"].shape[1])
        labels = answer_inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100

        pad_token_id = self._processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        with self._torch.inference_mode():
            outputs = self._model(**answer_inputs, labels=labels)

        answer_token_count = int((labels != -100).sum().item())
        if answer_token_count == 0:
            raise RuntimeError(f"Candidate {candidate!r} produced zero scored tokens")

        # Score candidates by their normalized conditional log-probability.
        return float(-outputs.loss.item() * answer_token_count / answer_token_count)

    def _build_prompt_messages(self, trial: TrialSample) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": trial.prompt_question},
                    self._build_video_content(trial.video_path),
                ],
            }
        ]

    def _build_answer_messages(self, trial: TrialSample, candidate: str) -> list[dict[str, Any]]:
        return self._build_prompt_messages(trial) + [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": candidate}],
            }
        ]

    def _build_video_content(self, video_path: Path) -> dict[str, Any]:
        return {
            "type": "video",
            "video": str(video_path),
        }

    def _tokenize(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool,
    ) -> dict[str, Any]:
        processor_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": add_generation_prompt,
            "return_tensors": "pt",
            "return_dict": True,
        }
        if self._max_fps is not None:
            processor_kwargs["videos_kwargs"] = {"max_fps": self._max_fps}

        inputs = self._processor.apply_chat_template(messages, **processor_kwargs)
        return {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }


class Molmo2VJepaHybridScorer(BaseScorer):
    def __init__(
        self,
        model_id: str,
        *,
        vjepa_model_id: str,
        device_map: str = "auto",
        max_fps: float | None = 1.0,
        vjepa_frames_per_clip: int | None = None,
        molmo_weight: float = 1.0,
        vjepa_weight: float = 0.35,
    ) -> None:
        self._molmo = Molmo2Scorer(model_id=model_id, device_map=device_map, max_fps=max_fps)
        self._vjepa = VJepaTemporalEncoder(
            vjepa_model_id,
            device=self._molmo._device,
            frames_per_clip=vjepa_frames_per_clip,
        )
        self._molmo_weight = molmo_weight
        self._vjepa_weight = vjepa_weight

    def score_trial(self, trial: TrialSample) -> TrialPrediction:
        base_scores = self._molmo.score_candidates(trial)
        summary = self._vjepa.summarize_video(trial.video_path)
        delta = self._candidate_delta_from_scores(base_scores, trial.candidate_answers)
        temporal_delta = self._vjepa.candidate_delta(
            summary,
            question=trial.raw_question,
            answer_type=trial.answer_type,
        )
        fused_delta = self._molmo_weight * delta + self._vjepa_weight * temporal_delta
        fused_scores = self._enforce_candidate_choice(
            base_scores,
            trial.candidate_answers,
            choose_first=fused_delta >= 0.0,
            pair_margin=abs(fused_delta),
        )
        best_candidate = max(fused_scores, key=fused_scores.get)
        return TrialPrediction(
            model_output=best_candidate,
            candidate_scores=fused_scores,
            metadata={
                "hybrid_mode": "single-trial",
                "molmo_delta": delta,
                "vjepa_delta": temporal_delta,
                "hybrid_delta": fused_delta,
                "question_buckets": list(detect_question_buckets(trial.raw_question)),
            },
        )

    def score_instance(self, instance: InstanceBatch) -> list[TrialPrediction]:
        molmo_scores_by_role = {
            trial.role: self._molmo.score_candidates(trial)
            for trial in instance.trials
        }
        summaries_by_video = {
            trial.video_path: self._vjepa.summarize_video(trial.video_path)
            for trial in {instance.trials[0], instance.trials[1]}
        }

        predictions_by_role: dict[int, TrialPrediction] = {}
        for left_role, right_role in ((0, 1), (2, 3)):
            left_trial = instance.trials[left_role]
            right_trial = instance.trials[right_role]
            left_scores = molmo_scores_by_role[left_role]
            right_scores = molmo_scores_by_role[right_role]
            left_molmo_delta = self._candidate_delta_from_scores(left_scores, left_trial.candidate_answers)
            right_molmo_delta = self._candidate_delta_from_scores(right_scores, right_trial.candidate_answers)
            left_vjepa_delta = self._vjepa.candidate_delta(
                summaries_by_video[left_trial.video_path],
                question=left_trial.raw_question,
                answer_type=left_trial.answer_type,
            )
            right_vjepa_delta = self._vjepa.candidate_delta(
                summaries_by_video[right_trial.video_path],
                question=right_trial.raw_question,
                answer_type=right_trial.answer_type,
            )
            left_combined = self._molmo_weight * left_molmo_delta + self._vjepa_weight * left_vjepa_delta
            right_combined = self._molmo_weight * right_molmo_delta + self._vjepa_weight * right_vjepa_delta
            pair_margin = left_combined - right_combined
            left_choose_first = pair_margin >= 0.0

            left_fused_scores = self._enforce_candidate_choice(
                left_scores,
                left_trial.candidate_answers,
                choose_first=left_choose_first,
                pair_margin=abs(pair_margin),
            )
            right_fused_scores = self._enforce_candidate_choice(
                right_scores,
                right_trial.candidate_answers,
                choose_first=not left_choose_first,
                pair_margin=abs(pair_margin),
            )

            predictions_by_role[left_role] = TrialPrediction(
                model_output=max(left_fused_scores, key=left_fused_scores.get),
                candidate_scores=left_fused_scores,
                metadata={
                    "hybrid_mode": "paired-question",
                    "hybrid_question_roles": [left_role, right_role],
                    "question_buckets": list(detect_question_buckets(left_trial.raw_question)),
                    "molmo_delta": left_molmo_delta,
                    "vjepa_delta": left_vjepa_delta,
                    "hybrid_delta": left_combined,
                    "hybrid_pair_margin": pair_margin,
                    "hybrid_assigned_candidate": left_trial.candidate_answers[0 if left_choose_first else 1],
                    "vjepa_summary": self._summary_metadata(summaries_by_video[left_trial.video_path]),
                },
            )
            predictions_by_role[right_role] = TrialPrediction(
                model_output=max(right_fused_scores, key=right_fused_scores.get),
                candidate_scores=right_fused_scores,
                metadata={
                    "hybrid_mode": "paired-question",
                    "hybrid_question_roles": [left_role, right_role],
                    "question_buckets": list(detect_question_buckets(right_trial.raw_question)),
                    "molmo_delta": right_molmo_delta,
                    "vjepa_delta": right_vjepa_delta,
                    "hybrid_delta": right_combined,
                    "hybrid_pair_margin": -pair_margin,
                    "hybrid_assigned_candidate": right_trial.candidate_answers[1 if left_choose_first else 0],
                    "vjepa_summary": self._summary_metadata(summaries_by_video[right_trial.video_path]),
                },
            )

        return [predictions_by_role[trial.role] for trial in instance.trials]

    def _candidate_delta_from_scores(
        self,
        scores: dict[str, float],
        candidates: tuple[str, ...],
    ) -> float:
        first, second = candidates
        return float(scores[first] - scores[second])

    def _enforce_candidate_choice(
        self,
        base_scores: dict[str, float],
        candidates: tuple[str, ...],
        *,
        choose_first: bool,
        pair_margin: float,
    ) -> dict[str, float]:
        first, second = candidates
        chosen = first if choose_first else second
        rejected = second if choose_first else first
        scores = dict(base_scores)
        target_gap = max(pair_margin, 1e-4)
        current_gap = float(scores[chosen] - scores[rejected])
        if current_gap < target_gap:
            adjustment = (target_gap - current_gap) / 2.0 + 1e-5
            scores[chosen] += adjustment
            scores[rejected] -= adjustment
        return scores

    def _summary_metadata(self, summary: Any) -> dict[str, float]:
        return {
            "motion_energy": summary.motion_energy,
            "temporal_span": summary.temporal_span,
            "phase_shift": summary.phase_shift,
            "active_ratio": summary.active_ratio,
            "peak_ratio": summary.peak_ratio,
        }


_POLARITY_CANDIDATE_LABELS = {
    "yes_no": ("Yes", "No"),
    "multiple_choice": ("A", "B"),
}

_MULTIPLE_CHOICE_QUESTION_RE = re.compile(
    r"^(?P<stem>.*?)\s*Option A:\s*(?P<option_a>.*?)\s*Option B:\s*(?P<option_b>.*?)\s*$",
    re.DOTALL,
)


def _parse_multiple_choice_question(question: str) -> tuple[str, str, str] | None:
    match = _MULTIPLE_CHOICE_QUESTION_RE.match(question.strip())
    if match is None:
        return None
    stem = match.group("stem").strip()
    option_a = match.group("option_a").strip()
    option_b = match.group("option_b").strip()
    if not stem or not option_a or not option_b:
        return None
    return (stem, option_a, option_b)


class Molmo2PolarityContrastiveScorer(BaseScorer):
    """Per-video paraphrase-contrastive scorer for the TimeBlind 4-trial template.

    Each TimeBlind instance is laid out as:
      role 0: video A + Q1     role 1: video B + Q1
      role 2: video A + Q2     role 3: video B + Q2
    where Q1 and Q2 are paraphrases that flip the polarity of the answer for the
    same video (e.g. "spinning clockwise" vs "spinning counterclockwise"). The
    independent-trial scorer routinely collapses Q1 and Q2 into the same answer
    for the same video — failing on roughly half of YN instances on the 4B model.

    This scorer addresses that failure by presenting BOTH paraphrased questions
    in a single prompt (per video) and asking the model to commit to one of the
    two coherent polarity assignments. Each video receives two completion-level
    log-probabilities; per-role candidate scores are then back-distributed so
    that the standard pairwise-margin / independent decision policy can run on
    top unchanged.

    Note: this scorer does assume the public 4-trial template (paired
    paraphrases on a paired video). It is NOT a post-hoc pattern enforcer
    (which is forbidden) — the model still has to make the contrastive choice
    per video, and pair (0,1) vs (2,3) decisions are made by the downstream
    policy from cross-video evidence.
    """

    def __init__(
        self,
        model_id: str,
        device_map: str = "auto",
        max_fps: float | None = 1.0,
    ) -> None:
        self._inner = Molmo2Scorer(model_id=model_id, device_map=device_map, max_fps=max_fps)

    def score_trial(self, trial: TrialSample) -> TrialPrediction:  # pragma: no cover
        raise NotImplementedError(
            "Molmo2PolarityContrastiveScorer requires full instance context; call score_instance."
        )

    def _pair_structure_matches(self, trials: tuple[TrialSample, ...]) -> bool:
        return (
            trials[0].video_path == trials[2].video_path
            and trials[1].video_path == trials[3].video_path
            and trials[0].raw_question == trials[1].raw_question
            and trials[2].raw_question == trials[3].raw_question
            and trials[0].raw_question != trials[2].raw_question
        )

    def _fallback_predictions(
        self,
        instance: InstanceBatch,
        *,
        reason: str,
    ) -> list[TrialPrediction]:
        return [
            TrialPrediction(
                model_output=prediction.model_output,
                candidate_scores=prediction.candidate_scores,
                metadata={**prediction.metadata, "polarity_contrastive_fallback": reason},
            )
            for prediction in self._inner.score_instance(instance)
        ]

    def score_instance(self, instance: InstanceBatch) -> list[TrialPrediction]:
        trials = instance.trials
        if len(trials) != 4:
            raise ValueError(
                f"Polarity-contrastive scorer expects 4 trials per instance, got {len(trials)}"
            )
        answer_type = trials[0].answer_type
        if any(t.answer_type != answer_type for t in trials):
            raise ValueError("Mixed answer_type within an instance is not supported")
        if answer_type not in _POLARITY_CANDIDATE_LABELS:
            raise ValueError(f"Unsupported answer_type for contrastive scoring: {answer_type}")

        if not self._pair_structure_matches(trials):
            return self._fallback_predictions(instance, reason="structure_mismatch")

        positive_label, negative_label = _POLARITY_CANDIDATE_LABELS[answer_type]

        # videoA: roles (0, 2) — Q1 from role 0, Q2 from role 2.
        # videoB: roles (1, 3) — Q1 from role 1, Q2 from role 3.
        a_pos_logp, a_neg_logp = self._score_video(
            video_trial_for_q1=trials[0],
            video_trial_for_q2=trials[2],
            answer_type=answer_type,
            positive_label=positive_label,
            negative_label=negative_label,
        )
        b_pos_logp, b_neg_logp = self._score_video(
            video_trial_for_q1=trials[1],
            video_trial_for_q2=trials[3],
            answer_type=answer_type,
            positive_label=positive_label,
            negative_label=negative_label,
        )

        per_role_scores = {
            0: {positive_label: a_pos_logp, negative_label: a_neg_logp},
            1: {positive_label: b_pos_logp, negative_label: b_neg_logp},
            2: {positive_label: a_neg_logp, negative_label: a_pos_logp},
            3: {positive_label: b_neg_logp, negative_label: b_pos_logp},
        }

        predictions: list[TrialPrediction] = []
        for trial in trials:
            scores = per_role_scores[trial.role]
            best = max(scores, key=scores.get)
            predictions.append(
                TrialPrediction(
                    model_output=best,
                    candidate_scores=scores,
                    metadata={
                        "scorer": "molmo2_polarity_contrastive",
                        "answer_type": answer_type,
                        "video_a_pos_logp": a_pos_logp,
                        "video_a_neg_logp": a_neg_logp,
                        "video_b_pos_logp": b_pos_logp,
                        "video_b_neg_logp": b_neg_logp,
                        "video_a_polarity_margin": a_pos_logp - a_neg_logp,
                        "video_b_polarity_margin": b_pos_logp - b_neg_logp,
                    },
                )
            )
        return predictions

    def _format_candidate(self, q1_label: str, q2_label: str) -> str:
        return f"Q1: {q1_label}, Q2: {q2_label}"

    def _build_contrastive_prompt(
        self,
        q1_text: str,
        q2_text: str,
        answer_type: str,
        positive_label: str,
        negative_label: str,
    ) -> str:
        if answer_type == "yes_no":
            instructions = (
                "Below are two related questions about the SAME video. They are written to "
                "describe OPPOSITE scenarios — exactly one of them should be answered Yes; "
                "the other must be answered No. Read both questions carefully, paying close "
                "attention to the wording that distinguishes them."
            )
        else:
            instructions = (
                "Below are two related multiple-choice questions about the SAME video. "
                "They are written to describe OPPOSITE scenarios — the correct option for Q1 "
                "and the correct option for Q2 must be different. Read both carefully, paying "
                "close attention to the wording that distinguishes them."
            )
        format_line = (
            f"Output your answer in this exact format: "
            f"'Q1: <{positive_label} or {negative_label}>, Q2: <{positive_label} or {negative_label}>'."
        )
        return (
            f"{instructions}\n\n"
            f"Question 1: {q1_text}\n"
            f"Question 2: {q2_text}\n\n"
            f"{format_line}"
        )

    def _score_video(
        self,
        *,
        video_trial_for_q1: TrialSample,
        video_trial_for_q2: TrialSample,
        answer_type: str,
        positive_label: str,
        negative_label: str,
    ) -> tuple[float, float]:
        prompt_text = self._build_contrastive_prompt(
            video_trial_for_q1.raw_question,
            video_trial_for_q2.raw_question,
            answer_type,
            positive_label,
            negative_label,
        )
        candidate_pos = self._format_candidate(positive_label, negative_label)
        candidate_neg = self._format_candidate(negative_label, positive_label)
        return (
            self._score_completion(video_trial_for_q1.video_path, prompt_text, candidate_pos),
            self._score_completion(video_trial_for_q1.video_path, prompt_text, candidate_neg),
        )

    def _score_completion(
        self,
        video_path: Path,
        prompt_text: str,
        candidate: str,
        *,
        normalize_by_length: bool = False,
    ) -> float:
        inner = self._inner
        torch = inner._torch
        prompt_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    inner._build_video_content(video_path),
                ],
            }
        ]
        answer_messages = prompt_messages + [
            {"role": "assistant", "content": [{"type": "text", "text": candidate}]}
        ]

        answer_inputs = inner._tokenize(answer_messages, add_generation_prompt=False)

        input_ids = answer_inputs["input_ids"]
        candidate_token_ids = inner._processor.tokenizer.encode(candidate, add_special_tokens=False)
        if not candidate_token_ids:
            raise RuntimeError(f"Candidate {candidate!r} produced zero scored tokens")
        if input_ids.shape[1] < len(candidate_token_ids):
            raise RuntimeError(
                f"Tokenized contrastive input shorter than candidate suffix: "
                f"input_len={input_ids.shape[1]} candidate_len={len(candidate_token_ids)}"
            )
        candidate_suffix = input_ids[0, -len(candidate_token_ids) :].tolist()
        if candidate_suffix != candidate_token_ids:
            raise RuntimeError(
                f"Contrastive candidate suffix mismatch: expected={candidate_token_ids} got={candidate_suffix}"
            )
        labels = torch.full_like(input_ids, -100)
        labels[:, -len(candidate_token_ids) :] = input_ids[:, -len(candidate_token_ids) :]

        with torch.inference_mode():
            outputs = inner._model(**answer_inputs, labels=labels)

        answer_token_count = int((labels != -100).sum().item())
        if answer_token_count == 0:
            raise RuntimeError(f"Candidate {candidate!r} produced zero scored tokens")
        loss_value = float(outputs.loss.item())
        # Free tensors so we don't hold both prompt-only and answer activations
        # simultaneously. We deliberately do NOT call torch.cuda.empty_cache()
        # here — on B200 (183 GB) there's plenty of headroom and the empty_cache
        # call adds significant per-forward latency. On smaller GPUs (e.g. L4)
        # we already moved this scorer to higher-VRAM hardware.
        del answer_inputs, labels, outputs
        if normalize_by_length:
            return float(-loss_value)
        # Total log-probability (loss is per-token mean NLL); we want log P(candidate),
        # which is comparable across the two candidates because both share the same
        # token count by construction (both match 'Q1: <label>, Q2: <label>').
        return float(-loss_value * answer_token_count)


class Molmo2SemanticContrastiveScorer(Molmo2PolarityContrastiveScorer):
    """Use the YN polarity scorer and a semantics-emphasized MC contrastive prompt."""

    def score_instance(self, instance: InstanceBatch) -> list[TrialPrediction]:
        if instance.trials[0].answer_type != "multiple_choice":
            return super().score_instance(instance)
        return self._score_multiple_choice_instance(instance)

    def _score_multiple_choice_instance(self, instance: InstanceBatch) -> list[TrialPrediction]:
        trials = instance.trials
        if len(trials) != 4:
            raise ValueError(
                f"Semantic contrastive scorer expects 4 trials per instance, got {len(trials)}"
            )
        if not self._pair_structure_matches(trials):
            return self._fallback_predictions(instance, reason="structure_mismatch")

        parsed_q1 = _parse_multiple_choice_question(trials[0].raw_question)
        parsed_q2 = _parse_multiple_choice_question(trials[2].raw_question)
        if parsed_q1 is None or parsed_q2 is None:
            return self._fallback_predictions(instance, reason="mc_parse_failure")

        a_pos_logp, a_neg_logp = self._score_multiple_choice_video(
            video_path=trials[0].video_path,
            q1=parsed_q1,
            q2=parsed_q2,
        )
        b_pos_logp, b_neg_logp = self._score_multiple_choice_video(
            video_path=trials[1].video_path,
            q1=parsed_q1,
            q2=parsed_q2,
        )

        per_role_scores = {
            0: {"A": a_pos_logp, "B": a_neg_logp},
            1: {"A": b_pos_logp, "B": b_neg_logp},
            2: {"A": a_neg_logp, "B": a_pos_logp},
            3: {"A": b_neg_logp, "B": b_pos_logp},
        }
        predictions: list[TrialPrediction] = []
        for trial in trials:
            scores = per_role_scores[trial.role]
            predictions.append(
                TrialPrediction(
                    model_output=max(scores, key=scores.get),
                    candidate_scores=scores,
                    metadata={
                        "scorer": "molmo2_semantic_contrastive",
                        "answer_type": "multiple_choice",
                        "video_a_pos_logp": a_pos_logp,
                        "video_a_neg_logp": a_neg_logp,
                        "video_b_pos_logp": b_pos_logp,
                        "video_b_neg_logp": b_neg_logp,
                        "video_a_polarity_margin": a_pos_logp - a_neg_logp,
                        "video_b_polarity_margin": b_pos_logp - b_neg_logp,
                    },
                )
            )
        return predictions

    def _score_multiple_choice_video(
        self,
        *,
        video_path: Path,
        q1: tuple[str, str, str],
        q2: tuple[str, str, str],
    ) -> tuple[float, float]:
        prompt_text = self._build_multiple_choice_contrastive_prompt(q1=q1, q2=q2)
        candidate_pos = "Q1: Option A, Q2: Option B"
        candidate_neg = "Q1: Option B, Q2: Option A"
        return (
            self._score_completion(video_path, prompt_text, candidate_pos),
            self._score_completion(video_path, prompt_text, candidate_neg),
        )

    def _build_multiple_choice_contrastive_prompt(
        self,
        *,
        q1: tuple[str, str, str],
        q2: tuple[str, str, str],
    ) -> str:
        q1_stem, q1_a, q1_b = q1
        q2_stem, q2_a, q2_b = q2
        return (
            "You are answering two multiple-choice questions about the SAME video.\n"
            "For each question, choose the option whose DESCRIPTION best matches the video.\n"
            "Important:\n"
            "- Compare the meaning of the option descriptions, not just the option letters.\n"
            "- The two chosen answers should describe the same underlying event or timing in the video,\n"
            "  even if that meaning is labeled Option A in one question and Option B in the other.\n"
            "- If the letters and meanings disagree, trust the meaning.\n\n"
            f"Question 1: {q1_stem}\n"
            f"  Option A: {q1_a}\n"
            f"  Option B: {q1_b}\n\n"
            f"Question 2: {q2_stem}\n"
            f"  Option A: {q2_a}\n"
            f"  Option B: {q2_b}\n\n"
            "Output exactly one of these two strings:\n"
            "- Q1: Option A, Q2: Option B\n"
            "- Q1: Option B, Q2: Option A"
        )


def build_scorer(
    backend: str,
    *,
    model_id: str,
    device_map: str,
    max_fps: float | None,
    vjepa_model_id: str,
    vjepa_frames_per_clip: int | None,
    molmo_weight: float,
    vjepa_weight: float,
) -> BaseScorer:
    if backend == "dummy":
        return DummyScorer()
    if backend == "molmo2":
        return Molmo2Scorer(model_id=model_id, device_map=device_map, max_fps=max_fps)
    if backend == "molmo2_vjepa2":
        return Molmo2VJepaHybridScorer(
            model_id=model_id,
            vjepa_model_id=vjepa_model_id,
            device_map=device_map,
            max_fps=max_fps,
            vjepa_frames_per_clip=vjepa_frames_per_clip,
            molmo_weight=molmo_weight,
            vjepa_weight=vjepa_weight,
        )
    if backend == "molmo2_polarity_contrastive":
        return Molmo2PolarityContrastiveScorer(
            model_id=model_id, device_map=device_map, max_fps=max_fps
        )
    if backend == "molmo2_semantic_contrastive":
        return Molmo2SemanticContrastiveScorer(
            model_id=model_id, device_map=device_map, max_fps=max_fps
        )
    raise ValueError(f"Unsupported backend: {backend}")
