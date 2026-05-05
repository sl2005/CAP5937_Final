from __future__ import annotations

import re


def _compile_patterns(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


QUESTION_BUCKET_PATTERNS = (
    (
        "speed",
        _compile_patterns(
            r"\bfaster\b",
            r"\bslower\b",
            r"\bspeed\b",
            r"\bquick(?:ly)?\b",
            r"\bslow(?:ly)?\b",
            r"\brate\b",
        ),
    ),
    (
        "duration",
        _compile_patterns(
            r"\bseconds?\b",
            r"\bminutes?\b",
            r"\bduration\b",
            r"\bhow long\b",
            r"\blonger\b",
            r"\bshorter\b",
            r"\bbrief(?:ly)?\b",
            r"\bfor approximately\b",
        ),
    ),
    (
        "repetition_count",
        _compile_patterns(
            r"\bfirst\b",
            r"\bsecond\b",
            r"\bthird\b",
            r"\btwice\b",
            r"\bonce\b",
            r"\btimes?\b",
            r"\brepeat(?:ed|ing)?\b",
            r"\bagain\b",
            r"\bcount\b",
        ),
    ),
    (
        "order_alignment",
        _compile_patterns(
            r"\bbefore\b",
            r"\bafter\b",
            r"\bsame time\b",
            r"\bsimultaneous(?:ly)?\b",
            r"\bwhile\b",
            r"\bwhen\b",
            r"\bshortly after\b",
            r"\bfollow(?:ed|ing)\b",
            r"\bthen\b",
            r"\bat the same time\b",
        ),
    ),
    (
        "direction_trajectory",
        _compile_patterns(
            r"\bleft\b",
            r"\bright\b",
            r"\bup\b",
            r"\bdown\b",
            r"\btowards?\b",
            r"\baway\b",
            r"\binto\b",
            r"\bout of\b",
            r"\bclockwise\b",
            r"\bcounterclockwise\b",
            r"\bfrom\b.*\bto\b",
        ),
    ),
    (
        "state_change",
        _compile_patterns(
            r"\bturn(?:s|ing)? from\b",
            r"\bturn(?:s|ing)? into\b",
            r"\bchange(?:s|ing)? color\b",
            r"\bbecome\b",
            r"\bgetting\b",
            r"\bmelt(?:s|ing)?\b",
            r"\bfreeze(?:s|ing)?\b",
            r"\breassemble(?:s|d|ing)?\b",
            r"\bassemble(?:s|d|ing)?\b",
            r"\bgrow(?:s|ing)?\b",
            r"\bshrink(?:s|ing)?\b",
            r"\bsolid to liquid\b",
            r"\bliquid to solid\b",
        ),
    ),
    (
        "force_magnitude",
        _compile_patterns(
            r"\bharder\b",
            r"\bsofter\b",
            r"\bstronger\b",
            r"\bweaker\b",
            r"\bfarther\b",
            r"\bcloser\b",
            r"\bhigher\b",
            r"\blower\b",
            r"\bbigger\b",
            r"\bsmaller\b",
            r"\bwithout\b",
        ),
    ),
)

MULTIPLE_CHOICE_PATTERN = re.compile(
    r"Option A:\s*(.*?)\s*Option B:\s*(.*?)(?:\s*Please output A or B\.)?\s*$",
    re.IGNORECASE | re.DOTALL,
)

SEMANTIC_FEATURE_NAMES = (
    "negation",
    "order_polarity",
    "simultaneity",
    "open_closed_polarity",
    "distance_polarity",
    "speed_polarity",
    "duration_polarity",
)

NEGATION_PATTERNS = _compile_patterns(
    r"\bno\b",
    r"\bnot\b",
    r"\bwithout\b",
    r"\bdoes not\b",
    r"\bdoesn't\b",
    r"\bdid not\b",
    r"\bdidn't\b",
    r"\bnever\b",
)


def detect_question_buckets(question: str) -> tuple[str, ...]:
    matches = [
        bucket_name
        for bucket_name, patterns in QUESTION_BUCKET_PATTERNS
        if any(pattern.search(question) for pattern in patterns)
    ]
    return tuple(matches or ["other"])


def split_multiple_choice_options(question: str) -> tuple[str | None, str | None]:
    match = MULTIPLE_CHOICE_PATTERN.search(question.strip())
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2).strip()


def extract_question_semantic_features(question: str) -> dict[str, float]:
    lowered = question.lower()
    features = {name: 0.0 for name in SEMANTIC_FEATURE_NAMES}

    if any(pattern.search(lowered) for pattern in NEGATION_PATTERNS):
        features["negation"] = 1.0

    if re.search(r"\bafter\b|\bthen\b|\bfollow(?:ed|ing)?\b|\bshortly after\b", lowered):
        features["order_polarity"] += 1.0
    if re.search(r"\bbefore\b|\bpreced(?:e|es|ed|ing)?\b", lowered):
        features["order_polarity"] -= 1.0
    if re.search(r"\bsame time\b|\bsimultaneous(?:ly)?\b|\bat the same time\b", lowered):
        features["simultaneity"] = 1.0

    if re.search(r"\b(?:from )?open to closed\b|\bclosed after being open\b", lowered):
        features["open_closed_polarity"] = 1.0
    elif re.search(r"\b(?:from )?closed to open\b|\bopen after being closed\b", lowered):
        features["open_closed_polarity"] = -1.0

    if re.search(r"\baway from\b|\bmoving away\b|\bfarther\b", lowered):
        features["distance_polarity"] = 1.0
    elif re.search(r"\bcloser\b|\bmoving closer\b", lowered):
        features["distance_polarity"] = -1.0

    if re.search(r"\bfaster\b|\bquick(?:er|ly)?\b|\brapid(?:ly)?\b", lowered):
        features["speed_polarity"] = 1.0
    elif re.search(r"\bslower\b|\bslow(?:ly)?\b", lowered):
        features["speed_polarity"] = -1.0

    if re.search(r"\blonger\b|\bfor approximately\b|\bfor \d+(?:\.\d+)? seconds?\b", lowered):
        features["duration_polarity"] = 1.0
    elif re.search(r"\bshorter\b|\bbrief(?:ly)?\b", lowered):
        features["duration_polarity"] = -1.0

    return features
