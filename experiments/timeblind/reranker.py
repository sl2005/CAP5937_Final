from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from experiments.timeblind.dataset import TrialSample, group_instances, load_trials
from experiments.timeblind.diagnostics import build_diagnostics_summary
from experiments.timeblind.policies import UNSAFE_PUBLIC_TEMPLATE_POLICIES, answer_to_value
from experiments.timeblind.question_features import (
    QUESTION_BUCKET_PATTERNS,
    SEMANTIC_FEATURE_NAMES,
    detect_question_buckets,
    extract_question_semantic_features,
)
from experiments.timeblind.vjepa import (
    SUMMARY_FIELDS,
    TEMPORAL_FEATURE_FIELDS,
    VideoTemporalSummary,
    extract_temporal_feature_scores,
    temporal_candidate_delta_from_summary,
)

QUESTION_PAIR_ROLES: tuple[tuple[int, int], ...] = ((0, 1), (2, 3))
FEATURE_SETS: tuple[str, ...] = ("molmo", "vjepa", "fused")
MODEL_TYPES: tuple[str, ...] = ("logistic",)
CONTEXT_MODES: tuple[str, ...] = ("delta_only", "delta_with_context")
ANSWER_TYPES: tuple[str, ...] = ("yes_no", "multiple_choice")
ALL_BUCKETS: tuple[str, ...] = tuple(name for name, _ in QUESTION_BUCKET_PATTERNS) + ("other",)
SEMANTIC_FIELDS: tuple[str, ...] = tuple(SEMANTIC_FEATURE_NAMES)
SPECIALIZED_YESNO_BUCKETS: tuple[str, ...] = ("duration", "speed", "order_alignment")
POSITIVE_CANDIDATES = {
    "yes_no": "Yes",
    "multiple_choice": "A",
}
NEGATIVE_CANDIDATES = {
    "yes_no": "No",
    "multiple_choice": "B",
}


@dataclass(frozen=True)
class TrialSignals:
    index: int
    sample_id: int
    role: int
    answer_type: str
    question: str
    video_path: str
    positive_label: int
    question_buckets: tuple[str, ...]
    semantic_features: tuple[float, ...]
    molmo_margin: float
    vjepa_delta: float | None
    vjepa_summary: VideoTemporalSummary | None
    temporal_features: tuple[float, ...]


@dataclass(frozen=True)
class PairSample:
    sample_id: int
    pair_slot: int
    answer_type: str
    question: str
    question_buckets: tuple[str, ...]
    left_index: int
    right_index: int
    left_wins: int


def load_score_details(path: Path) -> list[dict[str, object]]:
    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _detail_by_index(score_details: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    return {
        int(item["index"]): item
        for item in score_details
    }


def _candidate_scores(detail: Mapping[str, object]) -> dict[str, float]:
    scores = detail.get("candidate_scores")
    if not isinstance(scores, dict):
        raise ValueError(f"Score detail for index {detail.get('index')} is missing candidate_scores")
    return {str(key): float(value) for key, value in scores.items()}


def _candidate_margin(detail: Mapping[str, object], *, answer_type: str) -> float:
    raw_margin = detail.get("molmo_delta")
    if raw_margin is not None:
        return float(raw_margin)
    raw_margin = detail.get("candidate_margin")
    if raw_margin is not None:
        return float(raw_margin)
    scores = _candidate_scores(detail)
    positive = POSITIVE_CANDIDATES[answer_type]
    negative = NEGATIVE_CANDIDATES[answer_type]
    return float(scores[positive] - scores[negative])


def _validate_molmo_sources(score_details: list[dict[str, object]]) -> None:
    unsafe_policies = {
        str(item.get("decision_policy"))
        for item in score_details
        if item.get("decision_policy") in UNSAFE_PUBLIC_TEMPLATE_POLICIES
    }
    if unsafe_policies:
        raise ValueError(
            "Molmo score details include unsafe public-template decision policies: "
            f"{sorted(unsafe_policies)}. Use clean independent candidate evidence instead."
        )


def _vjepa_delta(detail: Mapping[str, object] | None) -> float | None:
    if detail is None:
        return None
    value = detail.get("vjepa_delta")
    if value is None:
        return None
    return float(value)


def _vjepa_summary(detail: Mapping[str, object] | None) -> VideoTemporalSummary | None:
    if detail is None:
        return None
    summary = detail.get("vjepa_summary")
    if not isinstance(summary, dict):
        return None
    return VideoTemporalSummary(
        motion_energy=float(summary.get("motion_energy", 0.0)),
        temporal_span=float(summary.get("temporal_span", 0.0)),
        phase_shift=float(summary.get("phase_shift", 0.0)),
        active_ratio=float(summary.get("active_ratio", 0.0)),
        peak_ratio=float(summary.get("peak_ratio", 0.0)),
    )


def _summary_values(summary: VideoTemporalSummary | None) -> tuple[float, ...]:
    if summary is None:
        return tuple(0.0 for _ in SUMMARY_FIELDS)
    return tuple(float(getattr(summary, field)) for field in SUMMARY_FIELDS)


def _temporal_features(
    summary: VideoTemporalSummary | None,
    *,
    question: str,
) -> tuple[float, ...]:
    if summary is None:
        return tuple(0.0 for _ in TEMPORAL_FEATURE_FIELDS)
    feature_scores = extract_temporal_feature_scores(summary, question)
    return tuple(float(feature_scores[name]) for name in TEMPORAL_FEATURE_FIELDS)


def _safe_vjepa_delta(
    detail: Mapping[str, object] | None,
    *,
    summary: VideoTemporalSummary | None,
    question: str,
    answer_type: str,
) -> tuple[float | None, str]:
    if summary is not None:
        structured_mode = str(detail.get("hybrid_mode", "")) if detail is not None else ""
        decision_policy = str(detail.get("decision_policy", "")) if detail is not None else ""
        if structured_mode == "paired-question" or decision_policy in UNSAFE_PUBLIC_TEMPLATE_POLICIES:
            return (
                temporal_candidate_delta_from_summary(
                    summary,
                    question=question,
                    answer_type=answer_type,
                ),
                "recomputed_from_structured_summary",
            )
        return (
            temporal_candidate_delta_from_summary(
                summary,
                question=question,
                answer_type=answer_type,
            ),
            "recomputed_from_summary",
        )
    artifact_delta = _vjepa_delta(detail)
    if artifact_delta is None:
        return None, "missing"
    return artifact_delta, "artifact_delta_only"


def _merge_detail_sources(
    molmo_details: list[dict[str, object]],
    *,
    vjepa_details: list[dict[str, object]] | None = None,
) -> dict[int, dict[str, object]]:
    molmo_by_index = _detail_by_index(molmo_details)
    vjepa_by_index = _detail_by_index(vjepa_details or [])
    merged: dict[int, dict[str, object]] = {}
    for index, detail in molmo_by_index.items():
        item = dict(detail)
        vjepa_detail = vjepa_by_index.get(index)
        if vjepa_detail is not None:
            for key in ("vjepa_delta", "vjepa_summary"):
                if key in vjepa_detail and key not in item:
                    item[key] = vjepa_detail[key]
        merged[index] = item
    return merged


def build_trial_signals(
    trials: list[TrialSample],
    molmo_details: list[dict[str, object]],
    *,
    vjepa_details: list[dict[str, object]] | None = None,
) -> tuple[dict[int, TrialSignals], dict[int, dict[str, object]]]:
    _validate_molmo_sources(molmo_details)
    molmo_by_index = _detail_by_index(molmo_details)
    vjepa_by_index = _detail_by_index(vjepa_details or [])
    merged_details = _merge_detail_sources(molmo_details, vjepa_details=vjepa_details)
    signals: dict[int, TrialSignals] = {}
    for trial in trials:
        molmo_detail = molmo_by_index.get(trial.index)
        if molmo_detail is None:
            raise ValueError(f"Missing Molmo score detail for trial index {trial.index}")
        vjepa_detail = vjepa_by_index.get(trial.index)
        summary = _vjepa_summary(vjepa_detail)
        safe_vjepa_delta, temporal_signal_source = _safe_vjepa_delta(
            vjepa_detail,
            summary=summary,
            question=trial.raw_question,
            answer_type=trial.answer_type,
        )
        temporal_features = _temporal_features(summary, question=trial.raw_question)
        merged_detail = dict(merged_details[trial.index])
        merged_detail["safe_vjepa_delta"] = safe_vjepa_delta
        merged_detail["temporal_signal_source"] = temporal_signal_source
        if summary is not None:
            merged_detail["temporal_feature_scores"] = {
                name: value
                for name, value in zip(TEMPORAL_FEATURE_FIELDS, temporal_features)
            }
        merged_details[trial.index] = merged_detail
        signals[trial.index] = TrialSignals(
            index=trial.index,
            sample_id=trial.sample_id,
            role=trial.role,
            answer_type=trial.answer_type,
            question=trial.raw_question,
            video_path=trial.video_relpath,
            positive_label=answer_to_value(trial.answer_type, trial.answer),
            question_buckets=detect_question_buckets(trial.raw_question),
            semantic_features=tuple(
                float(extract_question_semantic_features(trial.raw_question)[name])
                for name in SEMANTIC_FIELDS
            ),
            molmo_margin=_candidate_margin(molmo_detail, answer_type=trial.answer_type),
            vjepa_delta=safe_vjepa_delta,
            vjepa_summary=summary,
            temporal_features=temporal_features,
        )
    return signals, merged_details


def _delta_feature_names(feature_set: str) -> list[str]:
    names: list[str] = []
    if feature_set in {"molmo", "fused"}:
        names.extend(["molmo_margin", "molmo_abs_margin"])
    if feature_set in {"vjepa", "fused"}:
        names.extend(["vjepa_delta", *SUMMARY_FIELDS, *TEMPORAL_FEATURE_FIELDS])
    return names


def _context_feature_names() -> list[str]:
    names: list[str] = [f"semantic={name}" for name in SEMANTIC_FIELDS]
    names.extend(f"answer_type={answer_type}" for answer_type in ANSWER_TYPES)
    names.extend(f"bucket={bucket}" for bucket in ALL_BUCKETS)
    return names


def feature_names_for_set(feature_set: str, *, context_mode: str) -> list[str]:
    delta_names = _delta_feature_names(feature_set)
    if context_mode == "delta_only":
        return [f"delta__{name}" for name in delta_names]
    context_names = _context_feature_names()
    feature_names = [f"delta__{name}" for name in delta_names]
    for context_name in context_names:
        for delta_name in delta_names:
            feature_names.append(f"delta__{delta_name}__context={context_name}")
    feature_names.extend(f"context__{name}" for name in context_names)
    return feature_names


def _feature_availability(signals: TrialSignals, *, feature_set: str) -> None:
    if feature_set in {"vjepa", "fused"} and signals.vjepa_delta is None and signals.vjepa_summary is None:
        raise ValueError(
            "Requested V-JEPA features, but the provided score details do not include a reusable "
            "temporal summary or delta. Pass a temporal artifact with vjepa_summary data."
        )


def _trial_delta_vector(signals: TrialSignals, *, feature_set: str) -> list[float]:
    _feature_availability(signals, feature_set=feature_set)
    base_values: dict[str, float] = {}
    if feature_set in {"molmo", "fused"}:
        base_values["molmo_margin"] = signals.molmo_margin
        base_values["molmo_abs_margin"] = abs(signals.molmo_margin)
    if feature_set in {"vjepa", "fused"}:
        base_values["vjepa_delta"] = float(signals.vjepa_delta or 0.0)
        for field, value in zip(SUMMARY_FIELDS, _summary_values(signals.vjepa_summary)):
            base_values[field] = value
        for field, value in zip(TEMPORAL_FEATURE_FIELDS, signals.temporal_features):
            base_values[field] = value

    return [base_values[name] for name in _delta_feature_names(feature_set)]


def _context_scalars(signals: TrialSignals) -> list[float]:
    context_values = list(signals.semantic_features)
    context_values.extend(1.0 if signals.answer_type == answer_type else 0.0 for answer_type in ANSWER_TYPES)
    context_values.extend(1.0 if bucket in signals.question_buckets else 0.0 for bucket in ALL_BUCKETS)
    return context_values


def build_pair_dataset(
    trials: list[TrialSample],
    trial_signals: Mapping[int, TrialSignals],
    *,
    feature_set: str,
    context_mode: str = "delta_with_context",
) -> tuple[list[PairSample], Any, list[str]]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("numpy is required for reranker feature construction") from exc
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unsupported context_mode {context_mode!r}")

    instances = group_instances(trials)
    pair_samples: list[PairSample] = []
    features: list[Any] = []
    for instance in instances:
        for pair_slot, (left_role, right_role) in enumerate(QUESTION_PAIR_ROLES):
            left_trial = instance.trials[left_role]
            right_trial = instance.trials[right_role]
            left_signals = trial_signals[left_trial.index]
            right_signals = trial_signals[right_trial.index]
            if left_signals.question != right_signals.question:
                raise ValueError(f"Sample {instance.sample_id} does not share the same question within pair {pair_slot}")
            if left_signals.answer_type != right_signals.answer_type:
                raise ValueError(f"Sample {instance.sample_id} mixes answer types inside a question pair")
            left_wins = left_signals.positive_label
            if right_signals.positive_label != 1 - left_wins:
                raise ValueError(
                    f"Question pair for sample {instance.sample_id} does not have complementary labels"
                )
            left_vector = np.asarray(_trial_delta_vector(left_signals, feature_set=feature_set), dtype=float)
            right_vector = np.asarray(_trial_delta_vector(right_signals, feature_set=feature_set), dtype=float)
            delta_vector = left_vector - right_vector
            if context_mode == "delta_only":
                pair_vector = delta_vector
            else:
                context_vector = np.asarray(_context_scalars(left_signals), dtype=float)
                interaction_vectors = [delta_vector * scalar for scalar in context_vector]
                pair_vector = np.concatenate([delta_vector, *interaction_vectors, context_vector])
            features.append(pair_vector)
            pair_samples.append(
                PairSample(
                    sample_id=instance.sample_id,
                    pair_slot=pair_slot,
                    answer_type=left_signals.answer_type,
                    question=left_signals.question,
                    question_buckets=left_signals.question_buckets,
                    left_index=left_trial.index,
                    right_index=right_trial.index,
                    left_wins=left_wins,
                )
            )
    return pair_samples, np.vstack(features), feature_names_for_set(feature_set, context_mode=context_mode)


def _pair_scope_key(
    pair: PairSample,
    *,
    split_by_answer_type: bool,
    split_by_special_yesno_buckets: bool,
) -> str:
    key_parts: list[str] = []
    if split_by_answer_type or split_by_special_yesno_buckets:
        key_parts.append(pair.answer_type)
    if split_by_special_yesno_buckets and pair.answer_type == "yes_no":
        for bucket in SPECIALIZED_YESNO_BUCKETS:
            if bucket in pair.question_buckets:
                key_parts.append(bucket)
                break
    return "::".join(key_parts) if key_parts else "global"


def _fit_model(
    X_train: Any,
    y_train: Any,
    *,
    model_type: str,
    seed: int,
) -> Any:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("scikit-learn is required for the reranker training pipeline") from exc

    if model_type != "logistic":
        raise ValueError(f"Unsupported reranker model type: {model_type}")
    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    fit_intercept=False,
                    solver="liblinear",
                    max_iter=5000,
                    random_state=seed,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return model


def _sigmoid(value: float) -> float:
    import math

    if value >= 0:
        exp_term = math.exp(-value)
        return 1.0 / (1.0 + exp_term)
    exp_term = math.exp(value)
    return exp_term / (1.0 + exp_term)


def _annotate_trial_detail(
    detail: Mapping[str, object],
    *,
    answer_type: str,
    selected_value: int,
    fold_index: int,
    pair_score: float,
    pair_probability: float,
    feature_set: str,
    model_type: str,
    swap_consistent: bool,
    split_by_answer_type: bool,
    split_by_special_yesno_buckets: bool,
    scope_key: str,
) -> dict[str, object]:
    annotated = dict(detail)
    annotated["selected_value"] = selected_value
    annotated["model_output"] = (
        POSITIVE_CANDIDATES[answer_type]
        if selected_value == 1
        else NEGATIVE_CANDIDATES[answer_type]
    )
    annotated["decision_policy"] = "reranker_cv"
    decision_pattern = f"swap_safe_{feature_set}_{model_type}"
    if split_by_answer_type:
        decision_pattern = f"{decision_pattern}_answer_split"
    if split_by_special_yesno_buckets:
        decision_pattern = f"{decision_pattern}_bucket_split"
    annotated["decision_pattern"] = decision_pattern
    annotated["decision_score"] = abs(pair_score)
    annotated["decision_margin"] = abs(pair_score)
    annotated["reranker_model_type"] = model_type
    annotated["reranker_feature_set"] = feature_set
    annotated["reranker_split_by_answer_type"] = split_by_answer_type
    annotated["reranker_split_by_special_yesno_buckets"] = split_by_special_yesno_buckets
    annotated["reranker_scope_key"] = scope_key
    annotated["reranker_fold"] = fold_index
    annotated["reranker_pair_score"] = pair_score
    annotated["reranker_pair_probability_left"] = pair_probability
    annotated["reranker_swap_consistent"] = swap_consistent
    return annotated


def evaluate_pairwise_reranker(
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
    split_by_answer_type: bool = False,
    split_by_special_yesno_buckets: bool = False,
    context_mode: str = "delta_with_context",
) -> dict[str, object]:
    try:
        import numpy as np
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("numpy and scikit-learn are required for the reranker evaluation pipeline") from exc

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
        context_mode=context_mode,
    )

    y = np.asarray([sample.left_wins for sample in pair_samples], dtype=int)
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
        fold_scores = np.zeros(len(test_idx), dtype=float)
        swap_scores = np.zeros(len(test_idx), dtype=float)
        scope_pair_accuracy: dict[str, float] = {}

        train_scope_positions: dict[str, list[int]] = {}
        for train_pair_index in train_idx:
            scope_key = _pair_scope_key(
                pair_samples[train_pair_index],
                split_by_answer_type=split_by_answer_type,
                split_by_special_yesno_buckets=split_by_special_yesno_buckets,
            )
            train_scope_positions.setdefault(scope_key, []).append(train_pair_index)
        test_scope_positions: dict[str, list[int]] = {}
        for row_offset, test_pair_index in enumerate(test_idx):
            scope_key = _pair_scope_key(
                pair_samples[test_pair_index],
                split_by_answer_type=split_by_answer_type,
                split_by_special_yesno_buckets=split_by_special_yesno_buckets,
            )
            test_scope_positions.setdefault(scope_key, []).append(row_offset)

        use_scoped_models = split_by_answer_type or split_by_special_yesno_buckets
        evaluation_scopes = sorted(test_scope_positions) if use_scoped_models else [None]
        for scope_key in evaluation_scopes:
            if scope_key is None:
                scoped_train_idx = np.asarray(train_idx, dtype=int)
                scoped_test_positions = list(range(len(test_idx)))
            else:
                scoped_train_idx = np.asarray(train_scope_positions.get(scope_key, []), dtype=int)
                scoped_test_positions = test_scope_positions[scope_key]

            if len(scoped_test_positions) == 0:
                continue
            if len(scoped_train_idx) == 0:
                raise ValueError(
                    f"No training data available for scope={scope_key!r} in fold {fold_index}"
                )

            scoped_test_idx = np.asarray([test_idx[position] for position in scoped_test_positions], dtype=int)
            X_train = X[scoped_train_idx]
            y_train = y[scoped_train_idx]
            X_train_augmented = np.concatenate([X_train, -X_train], axis=0)
            y_train_augmented = np.concatenate([y_train, 1 - y_train], axis=0)
            model = _fit_model(
                X_train_augmented,
                y_train_augmented,
                model_type=model_type,
                seed=seed + fold_index,
            )
            scoped_scores = model.decision_function(X[scoped_test_idx])
            scoped_swap_scores = model.decision_function(-X[scoped_test_idx])
            fold_scores[scoped_test_positions] = scoped_scores
            swap_scores[scoped_test_positions] = scoped_swap_scores
            if scope_key is not None:
                scoped_predictions = (scoped_scores >= 0.0).astype(int)
                scope_pair_accuracy[scope_key] = float(
                    (scoped_predictions == y[scoped_test_idx]).mean()
                )

        fold_predictions = (fold_scores >= 0.0).astype(int)
        swap_predictions = (swap_scores >= 0.0).astype(int)
        swap_consistency = (fold_predictions == (1 - swap_predictions)).astype(int)
        total_pair_correct += int((fold_predictions == y[test_idx]).sum())
        total_swap_consistent += int(swap_consistency.sum())
        fold_summary = {
            "fold": fold_index,
            "num_pairs": int(len(test_idx)),
            "pair_accuracy": float((fold_predictions == y[test_idx]).mean()),
            "swap_consistency": float(swap_consistency.mean()),
        }
        if use_scoped_models:
            fold_summary["scope_pair_accuracy"] = scope_pair_accuracy
        fold_summaries.append(fold_summary)

        for row_offset, pair_index in enumerate(test_idx):
            pair = pair_samples[pair_index]
            scope_key = _pair_scope_key(
                pair,
                split_by_answer_type=split_by_answer_type,
                split_by_special_yesno_buckets=split_by_special_yesno_buckets,
            )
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
                split_by_answer_type=split_by_answer_type,
                split_by_special_yesno_buckets=split_by_special_yesno_buckets,
                scope_key=scope_key,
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
                split_by_answer_type=split_by_answer_type,
                split_by_special_yesno_buckets=split_by_special_yesno_buckets,
                scope_key=scope_key,
            )
            out_of_fold_details[pair.left_index] = left_detail
            out_of_fold_details[pair.right_index] = right_detail

    annotated_score_details = [
        out_of_fold_details[index]
        for index in sorted(out_of_fold_details)
    ]
    diagnostics = build_diagnostics_summary(
        trials,
        annotated_score_details,
        decision_policy="reranker_cv",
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
        "context_mode": context_mode,
        "split_by_answer_type": split_by_answer_type,
        "split_by_special_yesno_buckets": split_by_special_yesno_buckets,
        "num_pairs": len(pair_samples),
        "pair_accuracy": total_pair_correct / len(pair_samples) if pair_samples else 0.0,
        "swap_consistency": total_swap_consistent / len(pair_samples) if pair_samples else 0.0,
        "feature_names": feature_names,
        "folds": fold_summaries,
        "diagnostics": diagnostics,
        "score_details": annotated_score_details,
        "predictions": predictions,
    }
