from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from experiments.timeblind.diagnostics import build_diagnostics_summary
from experiments.timeblind.reranker import (
    ALL_BUCKETS,
    ANSWER_TYPES,
    NEGATIVE_CANDIDATES,
    POSITIVE_CANDIDATES,
    PairSample,
    TrialSignals,
    build_trial_signals,
    load_score_details,
)


TEMPORAL_ADAPTER_MODEL_TYPES: tuple[str, ...] = ("question_conditioned_attention",)


@dataclass(frozen=True)
class TemporalFeatureRecord:
    index: int
    sample_id: int
    role: int
    answer_type: str
    num_frames: int
    frame_features: Any
    frame_mask: Any
    question_embedding: Any


def load_temporal_feature_manifest(features_dir: Path) -> dict[str, object]:
    manifest_path = features_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing temporal feature manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise ValueError(f"Temporal feature manifest must be a JSON object: {manifest_path}")
    return manifest


def load_temporal_feature_records(features_dir: Path) -> tuple[dict[str, object], dict[int, TemporalFeatureRecord]]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("numpy is required for temporal adapter feature loading") from exc

    manifest = load_temporal_feature_manifest(features_dir)
    trial_dir = features_dir / "trials"
    if not trial_dir.exists():
        raise FileNotFoundError(f"Missing temporal feature trial directory: {trial_dir}")

    records: dict[int, TemporalFeatureRecord] = {}
    for feature_path in sorted(trial_dir.glob("*.npz")):
        with np.load(feature_path, allow_pickle=False) as payload:
            index = int(payload["index"])
            records[index] = TemporalFeatureRecord(
                index=index,
                sample_id=int(payload["sample_id"]),
                role=int(payload["role"]),
                answer_type=str(payload["answer_type"].item()),
                num_frames=int(payload["num_frames"]),
                frame_features=payload["frame_features"].astype(np.float32),
                frame_mask=payload["frame_mask"].astype(bool),
                question_embedding=payload["question_embedding"].astype(np.float32),
            )
    return manifest, records


def _context_vector(signals: TrialSignals) -> list[float]:
    values = list(float(value) for value in signals.semantic_features)
    values.extend(1.0 if signals.answer_type == answer_type else 0.0 for answer_type in ANSWER_TYPES)
    values.extend(1.0 if bucket in signals.question_buckets else 0.0 for bucket in ALL_BUCKETS)
    return values


def _build_pair_samples(
    trial_signals: Mapping[int, TrialSignals],
) -> list[PairSample]:
    from experiments.timeblind.dataset import InstanceBatch, TrialSample

    role_map: dict[int, dict[int, TrialSample]] = {}
    for signals in trial_signals.values():
        role_map.setdefault(signals.sample_id, {})[signals.role] = TrialSample(
            index=signals.index,
            sample_id=signals.sample_id,
            role=signals.role,
            video_relpath=signals.video_path,
            video_path=Path(signals.video_path),
            raw_question=signals.question,
            prompt_question=signals.question,
            answer_type=signals.answer_type,
            answer=None,
        )

    instances = [
        InstanceBatch(
            sample_id=sample_id,
            trials=(roles[0], roles[1], roles[2], roles[3]),
        )
        for sample_id, roles in sorted(role_map.items())
        if set(roles) == {0, 1, 2, 3}
    ]

    pair_samples: list[PairSample] = []
    for instance in instances:
        for pair_slot, (left_role, right_role) in enumerate(((0, 1), (2, 3))):
            left_signals = trial_signals[instance.trials[left_role].index]
            right_signals = trial_signals[instance.trials[right_role].index]
            left_wins = left_signals.positive_label
            if right_signals.positive_label != 1 - left_wins:
                raise ValueError(f"Sample {instance.sample_id} question pair {pair_slot} is not complementary")
            pair_samples.append(
                PairSample(
                    sample_id=instance.sample_id,
                    pair_slot=pair_slot,
                    answer_type=left_signals.answer_type,
                    question=left_signals.question,
                    question_buckets=left_signals.question_buckets,
                    left_index=left_signals.index,
                    right_index=right_signals.index,
                    left_wins=left_wins,
                )
            )
    return pair_samples


def _annotate_trial_detail(
    detail: dict[str, object],
    *,
    answer_type: str,
    selected_value: int,
    fold_index: int,
    pair_score: float,
    probability_left: float,
    model_type: str,
    left_trial_score: float,
    right_trial_score: float,
) -> dict[str, object]:
    annotated = dict(detail)
    annotated["selected_value"] = selected_value
    annotated["model_output"] = (
        POSITIVE_CANDIDATES[answer_type]
        if selected_value == 1
        else NEGATIVE_CANDIDATES[answer_type]
    )
    annotated["decision_policy"] = "temporal_attention_adapter_cv"
    annotated["decision_pattern"] = model_type
    annotated["decision_score"] = abs(pair_score)
    annotated["decision_margin"] = abs(pair_score)
    annotated["temporal_adapter_model_type"] = model_type
    annotated["temporal_adapter_fold"] = fold_index
    annotated["temporal_adapter_pair_score"] = pair_score
    annotated["temporal_adapter_pair_probability_left"] = probability_left
    annotated["temporal_adapter_left_trial_score"] = left_trial_score
    annotated["temporal_adapter_right_trial_score"] = right_trial_score
    annotated["temporal_adapter_swap_consistent"] = True
    return annotated


class _QuestionConditionedTemporalAdapter:  # pragma: no cover - exercised through training pipeline
    def __init__(
        self,
        *,
        input_dim: int,
        question_dim: int,
        context_dim: int,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        torch: Any,
    ) -> None:
        self._torch = torch
        self.model = torch.nn.ModuleDict(
            {
                "frame_norm": torch.nn.LayerNorm(input_dim),
                "question_norm": torch.nn.LayerNorm(question_dim),
                "frame_proj": torch.nn.Linear(input_dim, hidden_dim, bias=False),
                "question_proj": torch.nn.Linear(question_dim, hidden_dim, bias=False),
                "attention": torch.nn.MultiheadAttention(
                    embed_dim=hidden_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                "norm1": torch.nn.LayerNorm(hidden_dim),
                "ffn": torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim, hidden_dim * 2, bias=False),
                    torch.nn.GELU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden_dim * 2, hidden_dim, bias=False),
                ),
                "norm2": torch.nn.LayerNorm(hidden_dim),
                "score_head": torch.nn.Sequential(
                    torch.nn.Linear(hidden_dim + 1 + context_dim, hidden_dim, bias=False),
                    torch.nn.Tanh(),
                    torch.nn.Linear(hidden_dim, 1, bias=False),
                ),
            }
        )

    def parameters(self) -> Any:
        return self.model.parameters()

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()

    def _score_trial(
        self,
        frame_features: Any,
        frame_mask: Any,
        question_embedding: Any,
        molmo_margin: Any,
        context_vector: Any,
    ) -> Any:
        torch = self._torch
        frame_tokens = self.model["frame_proj"](self.model["frame_norm"](frame_features))
        query = self.model["question_proj"](self.model["question_norm"](question_embedding)).unsqueeze(1)
        key_padding_mask = ~frame_mask.to(dtype=torch.bool)
        attention_output, _ = self.model["attention"](
            query=query,
            key=frame_tokens,
            value=frame_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        pooled = self.model["norm1"](query + attention_output)
        pooled = self.model["norm2"](pooled + self.model["ffn"](pooled))
        combined = torch.cat(
            [
                pooled.squeeze(1),
                molmo_margin.unsqueeze(-1),
                context_vector,
            ],
            dim=-1,
        )
        return self.model["score_head"](combined).squeeze(-1)

    def score_pair(self, batch: Mapping[str, Any]) -> tuple[Any, Any, Any]:
        left_trial_score = self._score_trial(
            batch["left_frame_features"],
            batch["left_frame_mask"],
            batch["left_question_embedding"],
            batch["left_molmo_margin"],
            batch["left_context_vector"],
        )
        right_trial_score = self._score_trial(
            batch["right_frame_features"],
            batch["right_frame_mask"],
            batch["right_question_embedding"],
            batch["right_molmo_margin"],
            batch["right_context_vector"],
        )
        pair_score = left_trial_score - right_trial_score
        return pair_score, left_trial_score, right_trial_score


def _sigmoid(value: float) -> float:
    import math

    if value >= 0:
        exp_term = math.exp(-value)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(value)
    return exp_term / (1.0 + exp_term)


def _prepare_pair_arrays(
    pair_samples: list[PairSample],
    *,
    trial_signals: Mapping[int, TrialSignals],
    feature_records: Mapping[int, TemporalFeatureRecord],
) -> dict[str, Any]:
    import numpy as np

    missing = {
        index
        for pair in pair_samples
        for index in (pair.left_index, pair.right_index)
        if index not in feature_records
    }
    if missing:
        raise ValueError(
            f"Temporal feature directory is missing {len(missing)} required trial records, "
            f"starting with index {min(missing)}"
        )

    first_record = next(iter(feature_records.values()))
    max_frames = int(first_record.frame_features.shape[0])
    input_dim = int(first_record.frame_features.shape[1])
    question_dim = int(first_record.question_embedding.shape[0])
    context_dim = len(_context_vector(trial_signals[pair_samples[0].left_index])) if pair_samples else 0

    arrays: dict[str, Any] = {
        "left_frame_features": np.zeros((len(pair_samples), max_frames, input_dim), dtype=np.float32),
        "right_frame_features": np.zeros((len(pair_samples), max_frames, input_dim), dtype=np.float32),
        "left_frame_mask": np.zeros((len(pair_samples), max_frames), dtype=bool),
        "right_frame_mask": np.zeros((len(pair_samples), max_frames), dtype=bool),
        "left_question_embedding": np.zeros((len(pair_samples), question_dim), dtype=np.float32),
        "right_question_embedding": np.zeros((len(pair_samples), question_dim), dtype=np.float32),
        "left_molmo_margin": np.zeros(len(pair_samples), dtype=np.float32),
        "right_molmo_margin": np.zeros(len(pair_samples), dtype=np.float32),
        "left_context_vector": np.zeros((len(pair_samples), context_dim), dtype=np.float32),
        "right_context_vector": np.zeros((len(pair_samples), context_dim), dtype=np.float32),
        "labels": np.asarray([pair.left_wins for pair in pair_samples], dtype=np.float32),
    }

    for row_index, pair in enumerate(pair_samples):
        left_record = feature_records[pair.left_index]
        right_record = feature_records[pair.right_index]
        left_signals = trial_signals[pair.left_index]
        right_signals = trial_signals[pair.right_index]
        arrays["left_frame_features"][row_index] = left_record.frame_features
        arrays["right_frame_features"][row_index] = right_record.frame_features
        arrays["left_frame_mask"][row_index] = left_record.frame_mask
        arrays["right_frame_mask"][row_index] = right_record.frame_mask
        arrays["left_question_embedding"][row_index] = left_record.question_embedding
        arrays["right_question_embedding"][row_index] = right_record.question_embedding
        arrays["left_molmo_margin"][row_index] = left_signals.molmo_margin
        arrays["right_molmo_margin"][row_index] = right_signals.molmo_margin
        arrays["left_context_vector"][row_index] = np.asarray(_context_vector(left_signals), dtype=np.float32)
        arrays["right_context_vector"][row_index] = np.asarray(_context_vector(right_signals), dtype=np.float32)

    arrays["input_dim"] = input_dim
    arrays["question_dim"] = question_dim
    arrays["context_dim"] = context_dim
    return arrays


def _batch_to_torch(arrays: Mapping[str, Any], indices: Any, *, torch: Any) -> dict[str, Any]:
    return {
        key: torch.tensor(value[indices], dtype=(torch.bool if "mask" in key else torch.float32))
        for key, value in arrays.items()
        if key
        not in {
            "labels",
            "input_dim",
            "question_dim",
            "context_dim",
        }
    } | {"labels": torch.tensor(arrays["labels"][indices], dtype=torch.float32)}


def _fit_temporal_adapter(
    arrays: Mapping[str, Any],
    *,
    train_idx: Any,
    seed: int,
    hidden_dim: int,
    num_heads: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    num_epochs: int,
    ranking_margin: float,
    classification_weight: float,
    ranking_weight: float,
) -> Any:
    import numpy as np
    import torch

    torch.manual_seed(seed)
    model = _QuestionConditionedTemporalAdapter(
        input_dim=int(arrays["input_dim"]),
        question_dim=int(arrays["question_dim"]),
        context_dim=int(arrays["context_dim"]),
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=dropout,
        torch=torch,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    bce_loss = torch.nn.BCEWithLogitsLoss()
    train_idx = np.asarray(train_idx, dtype=int)

    for _epoch in range(num_epochs):
        permutation = np.random.default_rng(seed + _epoch).permutation(train_idx)
        model.train()
        for start in range(0, len(permutation), batch_size):
            batch_indices = permutation[start : start + batch_size]
            batch = _batch_to_torch(arrays, batch_indices, torch=torch)
            pair_score, _, _ = model.score_pair(batch)
            labels = batch["labels"]
            signed_scores = (labels * 2.0 - 1.0) * pair_score
            classification_loss = bce_loss(pair_score, labels)
            ranking_loss = torch.relu(ranking_margin - signed_scores).mean()
            loss = classification_weight * classification_loss + ranking_weight * ranking_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def evaluate_temporal_adapter(
    *,
    molmo_score_details_file: Path,
    temporal_feature_dir: Path,
    benchmark_root: Path,
    dataset_path: Path,
    model_type: str,
    num_folds: int,
    seed: int,
    top_failures_limit: int,
    hidden_dim: int,
    num_heads: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    num_epochs: int,
    ranking_margin: float,
    classification_weight: float,
    ranking_weight: float,
) -> dict[str, object]:
    if model_type not in TEMPORAL_ADAPTER_MODEL_TYPES:
        raise ValueError(f"Unsupported temporal adapter model type: {model_type!r}")

    import numpy as np
    import torch
    from sklearn.model_selection import StratifiedGroupKFold

    from experiments.timeblind.dataset import load_trials

    trials = load_trials(dataset_path, benchmark_root)
    molmo_score_details = load_score_details(molmo_score_details_file)
    trial_signals, merged_details = build_trial_signals(trials, molmo_score_details)
    manifest, feature_records = load_temporal_feature_records(temporal_feature_dir)
    pair_samples = _build_pair_samples(trial_signals)
    arrays = _prepare_pair_arrays(pair_samples, trial_signals=trial_signals, feature_records=feature_records)

    y = np.asarray([pair.left_wins for pair in pair_samples], dtype=np.float32)
    groups = np.asarray([pair.sample_id for pair in pair_samples], dtype=int)
    stratify_labels = np.asarray([f"{pair.answer_type}:{pair.left_wins}" for pair in pair_samples], dtype=object)
    splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)

    fold_summaries: list[dict[str, object]] = []
    out_of_fold_details: dict[int, dict[str, object]] = {}
    total_pair_correct = 0

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(np.zeros_like(y), stratify_labels, groups)):
        model = _fit_temporal_adapter(
            arrays,
            train_idx=train_idx,
            seed=seed + fold_index,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            num_epochs=num_epochs,
            ranking_margin=ranking_margin,
            classification_weight=classification_weight,
            ranking_weight=ranking_weight,
        )

        batch = _batch_to_torch(arrays, np.asarray(test_idx, dtype=int), torch=torch)
        with torch.inference_mode():
            fold_scores, left_trial_scores, right_trial_scores = model.score_pair(batch)
        fold_scores_np = fold_scores.cpu().numpy()
        left_trial_scores_np = left_trial_scores.cpu().numpy()
        right_trial_scores_np = right_trial_scores.cpu().numpy()
        fold_predictions = (fold_scores_np >= 0.0).astype(int)
        total_pair_correct += int((fold_predictions == y[test_idx]).sum())
        fold_summaries.append(
            {
                "fold": fold_index,
                "num_pairs": int(len(test_idx)),
                "pair_accuracy": float((fold_predictions == y[test_idx]).mean()),
                "swap_consistency": 1.0,
            }
        )

        for row_offset, pair_index in enumerate(test_idx):
            pair = pair_samples[pair_index]
            score = float(fold_scores_np[row_offset])
            probability_left = _sigmoid(score)
            left_wins = int(fold_predictions[row_offset])
            right_wins = 1 - left_wins
            left_detail = _annotate_trial_detail(
                merged_details[pair.left_index],
                answer_type=pair.answer_type,
                selected_value=left_wins,
                fold_index=fold_index,
                pair_score=score,
                probability_left=probability_left,
                model_type=model_type,
                left_trial_score=float(left_trial_scores_np[row_offset]),
                right_trial_score=float(right_trial_scores_np[row_offset]),
            )
            right_detail = _annotate_trial_detail(
                merged_details[pair.right_index],
                answer_type=pair.answer_type,
                selected_value=right_wins,
                fold_index=fold_index,
                pair_score=-score,
                probability_left=1.0 - probability_left,
                model_type=model_type,
                left_trial_score=float(right_trial_scores_np[row_offset]),
                right_trial_score=float(left_trial_scores_np[row_offset]),
            )
            out_of_fold_details[pair.left_index] = left_detail
            out_of_fold_details[pair.right_index] = right_detail

    score_details = [out_of_fold_details[index] for index in sorted(out_of_fold_details)]
    diagnostics = build_diagnostics_summary(
        trials,
        score_details,
        decision_policy="temporal_attention_adapter_cv",
        num_folds=num_folds,
        seed=seed,
        top_failures_limit=top_failures_limit,
    )
    predictions = [str(item["model_output"]) for item in score_details]

    return {
        "model_type": model_type,
        "num_pairs": len(pair_samples),
        "pair_accuracy": total_pair_correct / len(pair_samples) if pair_samples else 0.0,
        "swap_consistency": 1.0,
        "folds": fold_summaries,
        "diagnostics": diagnostics,
        "predictions": predictions,
        "score_details": score_details,
        "feature_manifest": manifest,
        "training_config": {
            "hidden_dim": hidden_dim,
            "num_heads": num_heads,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "ranking_margin": ranking_margin,
            "classification_weight": classification_weight,
            "ranking_weight": ranking_weight,
        },
    }
