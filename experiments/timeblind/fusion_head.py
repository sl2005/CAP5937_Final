from __future__ import annotations

from pathlib import Path
from typing import Any

from experiments.timeblind.diagnostics import build_diagnostics_summary
from experiments.timeblind.reranker import (
    FEATURE_SETS,
    NEGATIVE_CANDIDATES,
    POSITIVE_CANDIDATES,
    PairSample,
    build_pair_dataset,
    build_trial_signals,
    load_score_details,
)

FUSION_MODEL_TYPES: tuple[str, ...] = ("symmetric_mlp",)


def _sigmoid(value: float) -> float:
    import math

    if value >= 0:
        exp_term = math.exp(-value)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(value)
    return exp_term / (1.0 + exp_term)


def _annotate_trial_detail(
    detail: dict[str, object],
    *,
    answer_type: str,
    selected_value: int,
    fold_index: int,
    pair_score: float,
    pair_probability: float,
    feature_set: str,
    model_type: str,
    swap_consistent: bool,
) -> dict[str, object]:
    annotated = dict(detail)
    annotated["selected_value"] = selected_value
    annotated["model_output"] = (
        POSITIVE_CANDIDATES[answer_type]
        if selected_value == 1
        else NEGATIVE_CANDIDATES[answer_type]
    )
    annotated["decision_policy"] = "fusion_head_cv"
    annotated["decision_pattern"] = f"{model_type}_{feature_set}"
    annotated["decision_score"] = abs(pair_score)
    annotated["decision_margin"] = abs(pair_score)
    annotated["fusion_head_model_type"] = model_type
    annotated["fusion_head_feature_set"] = feature_set
    annotated["fusion_head_fold"] = fold_index
    annotated["fusion_head_pair_score"] = pair_score
    annotated["fusion_head_pair_probability_left"] = pair_probability
    annotated["fusion_head_swap_consistent"] = swap_consistent
    return annotated


def _fit_standardizer(X_train: Any) -> tuple[Any, Any]:
    import numpy as np

    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def _apply_standardizer(X: Any, mean: Any, std: Any) -> Any:
    return (X - mean) / std


def _build_symmetric_head(
    input_dim: int,
    *,
    hidden_dim: int,
    torch: Any,
) -> Any:
    # Bias-free linear + tanh preserves odd symmetry: f(-x) = -f(x).
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim, bias=False),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_dim, hidden_dim, bias=False),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_dim, 1, bias=False),
    )


def _train_symmetric_mlp(
    X_train: Any,
    y_train: Any,
    *,
    seed: int,
    hidden_dim: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    num_epochs: int,
    ranking_margin: float,
    classification_weight: float,
    ranking_weight: float,
    swap_weight: float,
) -> tuple[Any, Any, Any]:
    import numpy as np
    import torch

    mean, std = _fit_standardizer(X_train)
    X_scaled = _apply_standardizer(X_train, mean, std)
    X_train_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)

    torch.manual_seed(seed)
    model = _build_symmetric_head(X_train_tensor.shape[1], hidden_dim=hidden_dim, torch=torch)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    bce_loss = torch.nn.BCEWithLogitsLoss()

    num_items = X_train_tensor.shape[0]
    for _epoch in range(num_epochs):
        permutation = torch.randperm(num_items)
        for start in range(0, num_items, batch_size):
            batch_indices = permutation[start : start + batch_size]
            batch_x = X_train_tensor[batch_indices]
            batch_y = y_train_tensor[batch_indices]
            logits = model(batch_x)
            signed_logits = (batch_y * 2.0 - 1.0) * logits
            classification_loss = bce_loss(logits, batch_y)
            ranking_loss = torch.relu(ranking_margin - signed_logits).mean()
            swap_logits = model(-batch_x)
            swap_loss = torch.nn.functional.mse_loss(logits + swap_logits, torch.zeros_like(logits))
            loss = (
                classification_weight * classification_loss
                + ranking_weight * ranking_loss
                + swap_weight * swap_loss
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return model, mean, std


def evaluate_fusion_head(
    *,
    molmo_score_details_file: Path,
    vjepa_score_details_file: Path | None,
    benchmark_root: Path,
    dataset_path: Path,
    feature_set: str,
    model_type: str,
    num_folds: int,
    seed: int,
    top_failures_limit: int,
    hidden_dim: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    num_epochs: int,
    ranking_margin: float,
    classification_weight: float,
    ranking_weight: float,
    swap_weight: float,
) -> dict[str, object]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature_set {feature_set!r}")
    if model_type not in FUSION_MODEL_TYPES:
        raise ValueError(f"Unsupported fusion head model type {model_type!r}")

    import numpy as np
    import torch
    from sklearn.model_selection import StratifiedGroupKFold

    from experiments.timeblind.dataset import load_trials

    trials = load_trials(dataset_path, benchmark_root)
    molmo_score_details = load_score_details(molmo_score_details_file)
    vjepa_score_details = (
        load_score_details(vjepa_score_details_file)
        if vjepa_score_details_file is not None
        else None
    )
    trial_signals, merged_details = build_trial_signals(
        trials,
        molmo_score_details,
        vjepa_details=vjepa_score_details,
    )
    pair_samples, X, feature_names = build_pair_dataset(
        trials,
        trial_signals,
        feature_set=feature_set,
    )
    y = np.asarray([sample.left_wins for sample in pair_samples], dtype=np.float32)
    groups = np.asarray([sample.sample_id for sample in pair_samples], dtype=int)
    stratify_labels = np.asarray(
        [f"{sample.answer_type}:{sample.left_wins}" for sample in pair_samples],
        dtype=object,
    )
    splitter = StratifiedGroupKFold(
        n_splits=num_folds,
        shuffle=True,
        random_state=seed,
    )

    fold_summaries: list[dict[str, object]] = []
    out_of_fold_details: dict[int, dict[str, object]] = {}
    total_pair_correct = 0
    total_swap_consistent = 0

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(X, stratify_labels, groups)):
        X_train = X[train_idx]
        y_train = y[train_idx]
        X_train_augmented = np.concatenate([X_train, -X_train], axis=0)
        y_train_augmented = np.concatenate([y_train, 1.0 - y_train], axis=0)
        model, mean, std = _train_symmetric_mlp(
            X_train_augmented,
            y_train_augmented,
            seed=seed + fold_index,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            num_epochs=num_epochs,
            ranking_margin=ranking_margin,
            classification_weight=classification_weight,
            ranking_weight=ranking_weight,
            swap_weight=swap_weight,
        )

        X_test_scaled = _apply_standardizer(X[test_idx], mean, std)
        X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
        with torch.inference_mode():
            fold_scores = model(X_test_tensor).squeeze(-1).cpu().numpy()
            swap_scores = model(-X_test_tensor).squeeze(-1).cpu().numpy()
        fold_predictions = (fold_scores >= 0.0).astype(int)
        swap_predictions = (swap_scores >= 0.0).astype(int)
        swap_consistency = (fold_predictions == (1 - swap_predictions)).astype(int)
        total_pair_correct += int((fold_predictions == y[test_idx]).sum())
        total_swap_consistent += int(swap_consistency.sum())
        fold_summaries.append(
            {
                "fold": fold_index,
                "num_pairs": int(len(test_idx)),
                "pair_accuracy": float((fold_predictions == y[test_idx]).mean()),
                "swap_consistency": float(swap_consistency.mean()),
            }
        )

        for row_offset, pair_index in enumerate(test_idx):
            pair: PairSample = pair_samples[pair_index]
            score = float(fold_scores[row_offset])
            probability_left = _sigmoid(score)
            left_wins = int(fold_predictions[row_offset])
            right_wins = 1 - left_wins
            left_detail = _annotate_trial_detail(
                merged_details[pair.left_index],
                answer_type=pair.answer_type,
                selected_value=left_wins,
                fold_index=fold_index,
                pair_score=score,
                pair_probability=probability_left,
                feature_set=feature_set,
                model_type=model_type,
                swap_consistent=bool(swap_consistency[row_offset]),
            )
            right_detail = _annotate_trial_detail(
                merged_details[pair.right_index],
                answer_type=pair.answer_type,
                selected_value=right_wins,
                fold_index=fold_index,
                pair_score=-score,
                pair_probability=1.0 - probability_left,
                feature_set=feature_set,
                model_type=model_type,
                swap_consistent=bool(swap_consistency[row_offset]),
            )
            out_of_fold_details[pair.left_index] = left_detail
            out_of_fold_details[pair.right_index] = right_detail

    annotated_score_details = [out_of_fold_details[index] for index in sorted(out_of_fold_details)]
    diagnostics = build_diagnostics_summary(
        trials,
        annotated_score_details,
        decision_policy="fusion_head_cv",
        num_folds=num_folds,
        seed=seed,
        top_failures_limit=top_failures_limit,
    )
    predictions = [
        {
            "index": int(item["index"]),
            "video_path": item["video_path"],
            "question": item["question"],
            "model_output": item["model_output"],
        }
        for item in annotated_score_details
    ]
    return {
        "feature_set": feature_set,
        "model_type": model_type,
        "num_pairs": len(pair_samples),
        "pair_accuracy": total_pair_correct / len(pair_samples) if pair_samples else 0.0,
        "swap_consistency": total_swap_consistent / len(pair_samples) if pair_samples else 0.0,
        "feature_names": feature_names,
        "folds": fold_summaries,
        "diagnostics": diagnostics,
        "score_details": annotated_score_details,
        "predictions": predictions,
        "training_config": {
            "hidden_dim": hidden_dim,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "ranking_margin": ranking_margin,
            "classification_weight": classification_weight,
            "ranking_weight": ranking_weight,
            "swap_weight": swap_weight,
        },
    }
