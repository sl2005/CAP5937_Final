from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


DECISION_POLICIES = ("independent", "pairwise-margin", "pair-consistent")
UNSAFE_PUBLIC_TEMPLATE_POLICIES = frozenset({"pair-consistent"})

POSITIVE_CANDIDATES = {
    "yes_no": "Yes",
    "multiple_choice": "A",
}

NEGATIVE_CANDIDATES = {
    "yes_no": "No",
    "multiple_choice": "B",
}

PAIR_CONSISTENT_PATTERNS = (
    ("pattern_1001", (1, 0, 0, 1)),
    ("pattern_0110", (0, 1, 1, 0)),
)
QUESTION_PAIR_ROLES = ((0, 1), (2, 3))


def ensure_allowed_decision_policy(
    decision_policy: str,
    *,
    allow_public_template_policy: bool,
) -> None:
    if decision_policy in UNSAFE_PUBLIC_TEMPLATE_POLICIES and not allow_public_template_policy:
        raise ValueError(
            f"Decision policy {decision_policy!r} is disabled by default because it exploits the fixed "
            "public-set role pattern (1001) instead of measuring real temporal reasoning. "
            "Re-run with --allow-public-template-policy only for debugging."
        )


@dataclass(frozen=True)
class TrialEvidence:
    index: int
    sample_id: int
    role: int
    answer_type: str
    candidate_scores: dict[str, float]

    @classmethod
    def from_score_detail(cls, item: Mapping[str, object]) -> "TrialEvidence":
        scores = item.get("candidate_scores")
        if not isinstance(scores, dict):
            raise ValueError(f"Score detail for index {item.get('index')} is missing candidate_scores")
        return cls(
            index=int(item["index"]),
            sample_id=int(item["sample_id"]),
            role=int(item["role"]),
            answer_type=str(item["answer_type"]),
            candidate_scores={str(key): float(value) for key, value in scores.items()},
        )

    @property
    def positive_candidate(self) -> str:
        return POSITIVE_CANDIDATES[self.answer_type]

    @property
    def negative_candidate(self) -> str:
        return NEGATIVE_CANDIDATES[self.answer_type]

    def candidate_for_value(self, value: int) -> str:
        if value == 1:
            return self.positive_candidate
        if value == 0:
            return self.negative_candidate
        raise ValueError(f"Unsupported binary value: {value}")

    def score_for_value(self, value: int, *, positive_bias: float = 0.0) -> float:
        candidate = self.candidate_for_value(value)
        score = self.candidate_scores[candidate]
        if value == 1:
            score += positive_bias
        return score

    def independent_value(self, *, positive_bias: float = 0.0) -> int:
        positive_score = self.score_for_value(1, positive_bias=positive_bias)
        negative_score = self.score_for_value(0)
        return 1 if positive_score >= negative_score else 0

    @property
    def margin(self) -> float:
        return self.score_for_value(1) - self.score_for_value(0)


@dataclass(frozen=True)
class InstanceDecision:
    sample_id: int
    policy: str
    pattern_name: str
    values: tuple[int, int, int, int]
    best_score: float
    alternative_score: float | None = None

    @property
    def score_margin(self) -> float | None:
        if self.alternative_score is None:
            return None
        return self.best_score - self.alternative_score


def answer_to_value(answer_type: str, answer: str | None) -> int:
    text = (answer or "").strip()
    if answer_type == "yes_no":
        lowered = text.lower()
        if lowered == "yes":
            return 1
        if lowered == "no":
            return 0
    elif answer_type == "multiple_choice":
        upper = text.upper()
        if upper == "A":
            return 1
        if upper == "B":
            return 0
    raise ValueError(f"Unsupported answer {answer!r} for answer type {answer_type!r}")


def normalize_positive_biases(
    *,
    yes_no_positive_bias: float = 0.0,
    multiple_choice_positive_bias: float = 0.0,
) -> dict[str, float]:
    return {
        "yes_no": yes_no_positive_bias,
        "multiple_choice": multiple_choice_positive_bias,
    }


def group_evidence(records: list[TrialEvidence]) -> dict[int, dict[int, TrialEvidence]]:
    grouped: dict[int, dict[int, TrialEvidence]] = {}
    for record in records:
        grouped.setdefault(record.sample_id, {})[record.role] = record

    for sample_id, role_map in grouped.items():
        if set(role_map) != {0, 1, 2, 3}:
            raise ValueError(f"Sample {sample_id} is incomplete: roles={sorted(role_map)}")
    return grouped


def decide_instance(
    role_map: dict[int, TrialEvidence],
    *,
    decision_policy: str,
    positive_biases: Mapping[str, float],
) -> InstanceDecision:
    if decision_policy == "independent":
        values = tuple(
            role_map[role].independent_value(positive_bias=positive_biases[role_map[role].answer_type])
            for role in range(4)
        )
        best_score = sum(
            role_map[role].score_for_value(values[role], positive_bias=positive_biases[role_map[role].answer_type])
            for role in range(4)
        )
        return InstanceDecision(
            sample_id=next(iter(role_map.values())).sample_id,
            policy=decision_policy,
            pattern_name="independent",
            values=values,
            best_score=best_score,
        )

    if decision_policy == "pair-consistent":
        pattern_scores: list[tuple[float, str, tuple[int, int, int, int]]] = []
        for pattern_name, values in PAIR_CONSISTENT_PATTERNS:
            score = sum(
                role_map[role].score_for_value(values[role], positive_bias=positive_biases[role_map[role].answer_type])
                for role in range(4)
            )
            pattern_scores.append((score, pattern_name, values))
        pattern_scores.sort(key=lambda item: item[0], reverse=True)
        best_score, pattern_name, values = pattern_scores[0]
        alternative_score = pattern_scores[1][0] if len(pattern_scores) > 1 else None
        return InstanceDecision(
            sample_id=next(iter(role_map.values())).sample_id,
            policy=decision_policy,
            pattern_name=pattern_name,
            values=values,
            best_score=best_score,
            alternative_score=alternative_score,
        )

    if decision_policy == "pairwise-margin":
        values = [0, 0, 0, 0]
        best_score = 0.0
        alternative_score = 0.0
        for left_role, right_role in QUESTION_PAIR_ROLES:
            left = role_map[left_role]
            right = role_map[right_role]
            if left.answer_type != right.answer_type:
                raise ValueError(
                    f"Sample {left.sample_id} mixes answer types inside question pair {(left_role, right_role)}"
                )
            left_positive_score = (
                left.score_for_value(1, positive_bias=positive_biases[left.answer_type])
                + right.score_for_value(0)
            )
            right_positive_score = (
                left.score_for_value(0)
                + right.score_for_value(1, positive_bias=positive_biases[right.answer_type])
            )
            if left_positive_score >= right_positive_score:
                values[left_role] = 1
                values[right_role] = 0
                best_score += left_positive_score
                alternative_score += right_positive_score
            else:
                values[left_role] = 0
                values[right_role] = 1
                best_score += right_positive_score
                alternative_score += left_positive_score
        pattern_name = f"pairwise_margin_{''.join(str(value) for value in values)}"
        return InstanceDecision(
            sample_id=next(iter(role_map.values())).sample_id,
            policy=decision_policy,
            pattern_name=pattern_name,
            values=tuple(values),
            best_score=best_score,
            alternative_score=alternative_score,
        )

    raise ValueError(f"Unsupported decision policy: {decision_policy}")


def apply_decision_policy(
    score_details: list[dict[str, object]],
    *,
    decision_policy: str,
    yes_no_positive_bias: float = 0.0,
    multiple_choice_positive_bias: float = 0.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    ordered_items = sorted(score_details, key=lambda item: int(item["index"]))
    records = [TrialEvidence.from_score_detail(item) for item in ordered_items]
    grouped = group_evidence(records)
    evidence_by_index = {record.index: record for record in records}
    positive_biases = normalize_positive_biases(
        yes_no_positive_bias=yes_no_positive_bias,
        multiple_choice_positive_bias=multiple_choice_positive_bias,
    )
    decisions = {
        sample_id: decide_instance(
            role_map,
            decision_policy=decision_policy,
            positive_biases=positive_biases,
        )
        for sample_id, role_map in grouped.items()
    }

    annotated_score_details: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    for item in ordered_items:
        evidence = evidence_by_index[int(item["index"])]
        decision = decisions[evidence.sample_id]
        positive_bias = positive_biases[evidence.answer_type]
        independent_value = evidence.independent_value(positive_bias=positive_bias)
        selected_value = decision.values[evidence.role]
        selected_output = evidence.candidate_for_value(selected_value)

        annotated_item = dict(item)
        annotated_item["positive_candidate"] = evidence.positive_candidate
        annotated_item["negative_candidate"] = evidence.negative_candidate
        annotated_item["positive_score"] = evidence.score_for_value(1)
        annotated_item["negative_score"] = evidence.score_for_value(0)
        annotated_item["candidate_margin"] = evidence.margin
        annotated_item["positive_bias"] = positive_bias
        annotated_item["independent_selected_value"] = independent_value
        annotated_item["independent_model_output"] = evidence.candidate_for_value(independent_value)
        annotated_item["selected_value"] = selected_value
        annotated_item["selected_score"] = evidence.score_for_value(
            selected_value,
            positive_bias=positive_bias,
        )
        annotated_item["decision_policy"] = decision.policy
        annotated_item["decision_pattern"] = decision.pattern_name
        annotated_item["decision_score"] = decision.best_score
        if decision.score_margin is not None:
            annotated_item["decision_margin"] = decision.score_margin
        annotated_item["model_output"] = selected_output
        annotated_score_details.append(annotated_item)

        predictions.append(
            {
                "index": int(item["index"]),
                "video_path": item["video_path"],
                "question": item["question"],
                "model_output": selected_output,
            }
        )

    return annotated_score_details, predictions
