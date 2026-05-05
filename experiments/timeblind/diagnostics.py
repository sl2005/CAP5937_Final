from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
from statistics import mean, pstdev

from experiments.timeblind.dataset import TrialSample, group_instances
from experiments.timeblind.policies import answer_to_value
from experiments.timeblind.question_features import detect_question_buckets


@dataclass(frozen=True)
class InstanceDiagnostics:
    sample_id: int
    answer_type: str
    predicted_values: tuple[int, int, int, int]
    expected_values: tuple[int, int, int, int]
    num_correct: int
    question_pairs_correct: int
    video_pairs_correct: int
    instance_correct: int
    correct_count_bucket: str
    consistency_bucket: str
    question_buckets: tuple[str, ...]
    questions: tuple[str, str]
    decision_pattern: str
    decision_margin: float | None


def _predicted_value(score_detail: dict[str, object], answer_type: str) -> int:
    selected_value = score_detail.get("selected_value")
    if selected_value is not None:
        return int(selected_value)
    return answer_to_value(answer_type, str(score_detail["model_output"]))


def _consistency_bucket(
    predicted_values: tuple[int, int, int, int],
    expected_values: tuple[int, int, int, int],
    *,
    num_correct: int,
    question_pairs_correct: int,
    video_pairs_correct: int,
) -> str:
    if num_correct == 4:
        return "fully_correct"
    if predicted_values == tuple(1 - value for value in expected_values):
        return "global_orientation_flip"
    if question_pairs_correct == 2 and video_pairs_correct < 2:
        return "question_consistent_only"
    if video_pairs_correct == 2 and question_pairs_correct < 2:
        return "video_consistent_only"
    if question_pairs_correct > 0 or video_pairs_correct > 0:
        return "partially_consistent"
    return "fully_inconsistent"


def build_instance_diagnostics(
    trials: list[TrialSample],
    score_details: list[dict[str, object]],
) -> list[InstanceDiagnostics]:
    detail_by_index = {int(item["index"]): item for item in score_details}
    available_trials = [trial for trial in trials if trial.index in detail_by_index]
    instances = group_instances(available_trials) if available_trials else []
    diagnostics: list[InstanceDiagnostics] = []

    for instance in instances:
        trial_details = [detail_by_index[trial.index] for trial in instance.trials]
        answer_type = instance.trials[0].answer_type
        if any(trial.answer_type != answer_type for trial in instance.trials):
            raise ValueError(f"Sample {instance.sample_id} mixes answer types")

        predicted_values = tuple(
            _predicted_value(detail, trial.answer_type)
            for trial, detail in zip(instance.trials, trial_details)
        )
        expected_values = tuple(
            answer_to_value(trial.answer_type, trial.answer)
            for trial in instance.trials
        )
        num_correct = sum(
            int(predicted == expected)
            for predicted, expected in zip(predicted_values, expected_values)
        )
        question_pairs_correct = int(
            predicted_values[0] == expected_values[0] and predicted_values[1] == expected_values[1]
        ) + int(
            predicted_values[2] == expected_values[2] and predicted_values[3] == expected_values[3]
        )
        video_pairs_correct = int(
            predicted_values[0] == expected_values[0] and predicted_values[2] == expected_values[2]
        ) + int(
            predicted_values[1] == expected_values[1] and predicted_values[3] == expected_values[3]
        )
        instance_correct = int(num_correct == 4)
        question_buckets = tuple(
            sorted(
                set(detect_question_buckets(instance.trials[0].raw_question))
                | set(detect_question_buckets(instance.trials[2].raw_question))
            )
        )
        decision_margin = trial_details[0].get("decision_margin")
        diagnostics.append(
            InstanceDiagnostics(
                sample_id=instance.sample_id,
                answer_type=answer_type,
                predicted_values=predicted_values,
                expected_values=expected_values,
                num_correct=num_correct,
                question_pairs_correct=question_pairs_correct,
                video_pairs_correct=video_pairs_correct,
                instance_correct=instance_correct,
                correct_count_bucket=f"{num_correct}/4",
                consistency_bucket=_consistency_bucket(
                    predicted_values,
                    expected_values,
                    num_correct=num_correct,
                    question_pairs_correct=question_pairs_correct,
                    video_pairs_correct=video_pairs_correct,
                ),
                question_buckets=question_buckets,
                questions=(instance.trials[0].raw_question, instance.trials[2].raw_question),
                decision_pattern=str(trial_details[0].get("decision_pattern", "independent")),
                decision_margin=float(decision_margin) if decision_margin is not None else None,
            )
        )

    return diagnostics


def summarize_metrics(instances: list[InstanceDiagnostics]) -> dict[str, float]:
    num_instances = len(instances)
    if num_instances == 0:
        return {
            "Q_Acc": 0.0,
            "V_Acc": 0.0,
            "Acc": 0.0,
            "I_Acc": 0.0,
            "num_instances": 0,
        }

    question_score = sum(item.question_pairs_correct for item in instances)
    video_score = sum(item.video_pairs_correct for item in instances)
    binary_score = sum(item.num_correct for item in instances)
    instance_score = sum(item.instance_correct for item in instances)
    return {
        "Q_Acc": question_score / (num_instances * 2),
        "V_Acc": video_score / (num_instances * 2),
        "Acc": binary_score / (num_instances * 4),
        "I_Acc": instance_score / num_instances,
        "num_instances": num_instances,
    }


def summarize_by_answer_type(instances: list[InstanceDiagnostics]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[InstanceDiagnostics]] = defaultdict(list)
    for item in instances:
        grouped[item.answer_type].append(item)
    return {
        answer_type: summarize_metrics(group)
        for answer_type, group in sorted(grouped.items())
    }


def summarize_by_question_bucket(instances: list[InstanceDiagnostics]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[InstanceDiagnostics]] = defaultdict(list)
    for item in instances:
        for bucket in item.question_buckets:
            grouped[bucket].append(item)
    return {
        bucket: summarize_metrics(group)
        for bucket, group in sorted(grouped.items())
    }


def summarize_counter(counter: Counter[str], *, total: int) -> dict[str, dict[str, float]]:
    return {
        key: {
            "count": counter[key],
            "rate": counter[key] / total if total else 0.0,
        }
        for key in sorted(counter)
    }


def pattern_from_values(values: tuple[int, int, int, int]) -> str:
    return "".join(str(value) for value in values)


def invert_pattern(pattern: str) -> str:
    return "".join("1" if value == "0" else "0" for value in pattern)


def _pair_opposite_count(values: tuple[int, int, int, int]) -> int:
    return int(values[0] != values[1]) + int(values[2] != values[3])


def _video_opposite_count(values: tuple[int, int, int, int]) -> int:
    return int(values[0] != values[2]) + int(values[1] != values[3])


def summarize_pattern_audit(instances: list[InstanceDiagnostics]) -> dict[str, object]:
    num_instances = len(instances)
    if num_instances == 0:
        return {
            "expected_patterns": {},
            "predicted_patterns": {},
            "dominant_expected_pattern": None,
            "dominant_expected_pattern_rate": 0.0,
            "dominant_predicted_pattern": None,
            "dominant_predicted_pattern_rate": 0.0,
            "predicted_match_expected_pattern_rate": 0.0,
            "predicted_match_dominant_expected_pattern_rate": 0.0,
            "predicted_match_inverse_dominant_expected_pattern_rate": 0.0,
            "predicted_within_expected_orientation_family_rate": 0.0,
            "expected_question_pair_opposite_rate": 0.0,
            "predicted_question_pair_opposite_rate": 0.0,
            "predicted_all_question_pairs_opposite_rate": 0.0,
            "expected_video_pair_opposite_rate": 0.0,
            "predicted_video_pair_opposite_rate": 0.0,
            "predicted_all_video_pairs_opposite_rate": 0.0,
        }

    expected_patterns = Counter(pattern_from_values(item.expected_values) for item in instances)
    predicted_patterns = Counter(pattern_from_values(item.predicted_values) for item in instances)
    dominant_expected_pattern, dominant_expected_count = expected_patterns.most_common(1)[0]
    dominant_predicted_pattern, dominant_predicted_count = predicted_patterns.most_common(1)[0]
    inverse_expected_pattern = invert_pattern(dominant_expected_pattern)

    predicted_match_expected_pattern_count = 0
    predicted_match_dominant_expected_pattern_count = 0
    predicted_match_inverse_expected_pattern_count = 0
    predicted_within_expected_orientation_family_count = 0
    expected_question_pair_opposite_total = 0
    predicted_question_pair_opposite_total = 0
    predicted_all_question_pairs_opposite_count = 0
    expected_video_pair_opposite_total = 0
    predicted_video_pair_opposite_total = 0
    predicted_all_video_pairs_opposite_count = 0

    for item in instances:
        expected_pattern = pattern_from_values(item.expected_values)
        predicted_pattern = pattern_from_values(item.predicted_values)
        if predicted_pattern == expected_pattern:
            predicted_match_expected_pattern_count += 1
        if predicted_pattern == dominant_expected_pattern:
            predicted_match_dominant_expected_pattern_count += 1
        if predicted_pattern == inverse_expected_pattern:
            predicted_match_inverse_expected_pattern_count += 1
        if predicted_pattern in {dominant_expected_pattern, inverse_expected_pattern}:
            predicted_within_expected_orientation_family_count += 1

        expected_question_pair_opposite_total += _pair_opposite_count(item.expected_values)
        predicted_pair_opposite_count = _pair_opposite_count(item.predicted_values)
        predicted_question_pair_opposite_total += predicted_pair_opposite_count
        predicted_all_question_pairs_opposite_count += int(predicted_pair_opposite_count == 2)

        expected_video_pair_opposite_total += _video_opposite_count(item.expected_values)
        predicted_video_opposite_count = _video_opposite_count(item.predicted_values)
        predicted_video_pair_opposite_total += predicted_video_opposite_count
        predicted_all_video_pairs_opposite_count += int(predicted_video_opposite_count == 2)

    pair_denominator = num_instances * 2
    return {
        "expected_patterns": summarize_counter(expected_patterns, total=num_instances),
        "predicted_patterns": summarize_counter(predicted_patterns, total=num_instances),
        "dominant_expected_pattern": dominant_expected_pattern,
        "dominant_expected_pattern_rate": dominant_expected_count / num_instances,
        "dominant_predicted_pattern": dominant_predicted_pattern,
        "dominant_predicted_pattern_rate": dominant_predicted_count / num_instances,
        "predicted_match_expected_pattern_rate": predicted_match_expected_pattern_count / num_instances,
        "predicted_match_dominant_expected_pattern_rate": (
            predicted_match_dominant_expected_pattern_count / num_instances
        ),
        "predicted_match_inverse_dominant_expected_pattern_rate": (
            predicted_match_inverse_expected_pattern_count / num_instances
        ),
        "predicted_within_expected_orientation_family_rate": (
            predicted_within_expected_orientation_family_count / num_instances
        ),
        "expected_question_pair_opposite_rate": expected_question_pair_opposite_total / pair_denominator,
        "predicted_question_pair_opposite_rate": predicted_question_pair_opposite_total / pair_denominator,
        "predicted_all_question_pairs_opposite_rate": (
            predicted_all_question_pairs_opposite_count / num_instances
        ),
        "expected_video_pair_opposite_rate": expected_video_pair_opposite_total / pair_denominator,
        "predicted_video_pair_opposite_rate": predicted_video_pair_opposite_total / pair_denominator,
        "predicted_all_video_pairs_opposite_rate": predicted_all_video_pairs_opposite_count / num_instances,
    }


def summarize_cross_validation(
    instances: list[InstanceDiagnostics],
    *,
    num_folds: int,
    seed: int,
) -> dict[str, object]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")

    grouped: dict[str, list[InstanceDiagnostics]] = defaultdict(list)
    for item in instances:
        grouped[item.answer_type].append(item)

    rng = Random(seed)
    folds: list[list[InstanceDiagnostics]] = [[] for _ in range(num_folds)]
    for items in grouped.values():
        shuffled = sorted(items, key=lambda item: item.sample_id)
        rng.shuffle(shuffled)
        for offset, item in enumerate(shuffled):
            folds[offset % num_folds].append(item)

    fold_summaries: list[dict[str, float]] = []
    for fold_index, fold_items in enumerate(folds):
        summary = summarize_metrics(sorted(fold_items, key=lambda item: item.sample_id))
        summary["fold"] = fold_index
        fold_summaries.append(summary)

    metric_names = ("Q_Acc", "V_Acc", "Acc", "I_Acc")
    mean_summary = {metric: mean(summary[metric] for summary in fold_summaries) for metric in metric_names}
    std_summary = {
        metric: pstdev(summary[metric] for summary in fold_summaries)
        for metric in metric_names
    }

    return {
        "num_folds": num_folds,
        "seed": seed,
        "folds": fold_summaries,
        "mean": mean_summary,
        "std": std_summary,
    }


def summarize_failures(
    instances: list[InstanceDiagnostics],
    *,
    limit: int,
) -> list[dict[str, object]]:
    failures = [item for item in instances if not item.instance_correct]
    failures.sort(
        key=lambda item: (
            item.decision_margin if item.decision_margin is not None else -1.0,
            item.num_correct,
            -item.sample_id,
        ),
        reverse=True,
    )
    return [
        {
            "sample_id": item.sample_id,
            "answer_type": item.answer_type,
            "num_correct": item.num_correct,
            "question_pairs_correct": item.question_pairs_correct,
            "video_pairs_correct": item.video_pairs_correct,
            "consistency_bucket": item.consistency_bucket,
            "question_buckets": list(item.question_buckets),
            "decision_pattern": item.decision_pattern,
            "decision_margin": item.decision_margin,
            "questions": list(item.questions),
            "predicted_values": list(item.predicted_values),
            "expected_values": list(item.expected_values),
        }
        for item in failures[:limit]
    ]


def build_diagnostics_summary(
    trials: list[TrialSample],
    score_details: list[dict[str, object]],
    *,
    decision_policy: str,
    num_folds: int,
    seed: int,
    top_failures_limit: int,
) -> dict[str, object]:
    instances = build_instance_diagnostics(trials, score_details)
    correct_count_counter = Counter(item.correct_count_bucket for item in instances)
    consistency_counter = Counter(item.consistency_bucket for item in instances)
    decision_pattern_counter = Counter(item.decision_pattern for item in instances)
    return {
        "decision_policy": decision_policy,
        "overall": summarize_metrics(instances),
        "by_answer_type": summarize_by_answer_type(instances),
        "by_question_bucket": summarize_by_question_bucket(instances),
        "correct_count_buckets": summarize_counter(
            correct_count_counter,
            total=len(instances),
        ),
        "consistency_buckets": summarize_counter(
            consistency_counter,
            total=len(instances),
        ),
        "pattern_audit": summarize_pattern_audit(instances),
        "decision_patterns": summarize_counter(
            decision_pattern_counter,
            total=len(instances),
        ),
        "cross_validation": summarize_cross_validation(
            instances,
            num_folds=num_folds,
            seed=seed,
        ),
        "most_confident_failures": summarize_failures(
            instances,
            limit=top_failures_limit,
        ),
    }
