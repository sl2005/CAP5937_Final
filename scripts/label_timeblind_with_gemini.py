#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib import error, parse, request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.timeblind.dataset import TrialSample, group_instances, load_trials
from experiments.timeblind.policies import NEGATIVE_CANDIDATES, POSITIVE_CANDIDATES, QUESTION_PAIR_ROLES


TEMPORAL_CATEGORIES = (
    "speed",
    "duration",
    "order_alignment",
    "repetition_count",
    "state_change",
    "direction_trajectory",
    "force_magnitude",
    "other",
)


class GeminiAPIError(RuntimeError):
    pass


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    tmp_path.replace(path)


def score_detail_key(detail: dict[str, object]) -> int:
    return int(detail["index"])


def instance_key(record: dict[str, object]) -> int:
    return int(record["sample_id"])


def normalize_file_payload(payload: dict[str, Any]) -> dict[str, Any]:
    file_info = payload.get("file", payload)
    if not isinstance(file_info, dict):
        raise GeminiAPIError(f"Unexpected Gemini file payload: {payload!r}")
    state = file_info.get("state")
    if isinstance(state, dict):
        state = state.get("name", state)
    mime_type = file_info.get("mimeType") or file_info.get("mime_type")
    normalized = {
        "name": file_info.get("name"),
        "uri": file_info.get("uri"),
        "mime_type": mime_type,
        "state": state,
        "display_name": file_info.get("displayName") or file_info.get("display_name"),
    }
    if not normalized["name"] or not normalized["uri"] or not normalized["mime_type"]:
        raise GeminiAPIError(f"Incomplete Gemini file payload: {payload!r}")
    return normalized


def strip_json_fences(text: str) -> str:
    stripped = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def parse_model_json(text: str) -> dict[str, Any]:
    stripped = strip_json_fences(text)
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        repaired = stripped.rstrip().rstrip(",")
        if repaired.count('"') % 2 == 1:
            repaired += '"'
        stack: list[str] = []
        in_string = False
        escaped = False
        for char in repaired:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif char == "]" and stack and stack[-1] == "[":
                stack.pop()
        closing = {"{": "}", "[": "]"}
        while stack:
            repaired += closing[stack.pop()]
        try:
            payload = json.loads(repaired)
        except json.JSONDecodeError as inner_exc:
            raise GeminiAPIError(f"Gemini returned non-JSON output: {text}") from inner_exc
    if not isinstance(payload, dict):
        raise GeminiAPIError(f"Gemini returned non-object JSON output: {payload!r}")
    return payload


def ensure_confidence(value: object) -> float:
    confidence = float(value)
    return min(0.999, max(0.501, confidence))


def load_api_key(api_key_env: str, api_key_file: Path | None) -> str:
    api_key = os.environ.get(api_key_env)
    if api_key:
        return api_key.strip()
    if api_key_file is None:
        raise SystemExit(f"Missing required environment variable: {api_key_env}")
    text = api_key_file.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"API key file is empty: {api_key_file}")
    match = re.match(r"^(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*=(.*)$", text)
    if match:
        value = match.group(1).strip()
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        text = value
    return text.strip()


def confidence_to_margin(confidence: float) -> float:
    clamped = ensure_confidence(confidence)
    return math.log(clamped / (1.0 - clamped))


def is_model_fallback_error(exc: Exception) -> bool:
    text = str(exc)
    markers = (
        "HTTP Error 429",
        "HTTP Error 503",
        "RESOURCE_EXHAUSTED",
        "UNAVAILABLE",
        "quota",
        "high demand",
    )
    return any(marker.lower() in text.lower() for marker in markers)


def normalize_temporal_category(value: object) -> str:
    category = str(value).strip().lower()
    if category in TEMPORAL_CATEGORIES:
        return category
    matches = [candidate for candidate in TEMPORAL_CATEGORIES if candidate.startswith(category)] if category else []
    if len(matches) == 1:
        return matches[0]
    normalized = category.replace("-", "_").replace(" ", "_")
    if normalized in TEMPORAL_CATEGORIES:
        return normalized
    matches = [candidate for candidate in TEMPORAL_CATEGORIES if candidate.startswith(normalized)] if normalized else []
    if len(matches) == 1:
        return matches[0]
    raise GeminiAPIError(
        f"invalid temporal_category {value!r}; expected one of {TEMPORAL_CATEGORIES}"
    )


class GeminiClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_seconds: float = 300.0,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        max_retries: int = 5,
        retry_backoff_seconds: float = 5.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        request_headers = {"x-goog-api-key": self._api_key}
        if headers:
            request_headers.update(headers)
        payload = b""
        for attempt in range(self._max_retries + 1):
            req = request.Request(url, data=body, method=method, headers=request_headers)
            try:
                with request.urlopen(req, timeout=self._timeout_seconds) as response:
                    payload = response.read()
                break
            except error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                if exc.code in {429, 500, 502, 503, 504} and attempt < self._max_retries:
                    time.sleep(self._retry_backoff_seconds * (2 ** attempt))
                    continue
                raise GeminiAPIError(f"{method} {url} failed with {exc.code}: {details}") from exc
            except error.URLError as exc:
                if attempt < self._max_retries:
                    time.sleep(self._retry_backoff_seconds * (2 ** attempt))
                    continue
                raise GeminiAPIError(f"{method} {url} failed: {exc}") from exc

        if not payload:
            return {}
        try:
            return json.loads(payload.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise GeminiAPIError(f"Invalid JSON from Gemini endpoint {url}: {payload[:500]!r}") from exc

    def upload_file(self, video_path: Path) -> dict[str, Any]:
        mime_type = mimetypes.guess_type(video_path.name)[0] or "video/mp4"
        num_bytes = video_path.stat().st_size
        start_body = json.dumps({"file": {"display_name": video_path.name}}).encode("utf-8")
        start_headers = {
            "Content-Type": "application/json",
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(num_bytes),
            "X-Goog-Upload-Header-Content-Type": mime_type,
        }
        start_req = request.Request(
            f"{self._base_url}/upload/v1beta/files",
            data=start_body,
            method="POST",
            headers={"x-goog-api-key": self._api_key, **start_headers},
        )
        try:
            with request.urlopen(start_req, timeout=self._timeout_seconds) as response:
                upload_url = response.headers.get("X-Goog-Upload-URL")
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise GeminiAPIError(f"Gemini upload start failed for {video_path}: {details}") from exc
        except error.URLError as exc:
            raise GeminiAPIError(f"Gemini upload start failed for {video_path}: {exc}") from exc

        if not upload_url:
            raise GeminiAPIError(f"Gemini upload start did not return an upload URL for {video_path}")

        upload_headers = {
            "Content-Length": str(num_bytes),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        }
        upload_req = request.Request(
            upload_url,
            data=video_path.read_bytes(),
            method="POST",
            headers={"x-goog-api-key": self._api_key, **upload_headers},
        )
        try:
            with request.urlopen(upload_req, timeout=self._timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise GeminiAPIError(f"Gemini upload finalize failed for {video_path}: {details}") from exc
        except error.URLError as exc:
            raise GeminiAPIError(f"Gemini upload finalize failed for {video_path}: {exc}") from exc

        return normalize_file_payload(payload)

    def get_file(self, name: str) -> dict[str, Any]:
        normalized_name = name if name.startswith("files/") else f"files/{name}"
        quoted_name = parse.quote(normalized_name, safe="/")
        payload = self._request_json("GET", f"{self._base_url}/v1beta/{quoted_name}")
        return normalize_file_payload(payload)

    def wait_until_active(self, name: str, *, poll_interval_seconds: float, timeout_seconds: float) -> dict[str, Any]:
        deadline = time.time() + timeout_seconds
        while True:
            file_info = self.get_file(name)
            state = str(file_info.get("state", "")).upper()
            if state in {"ACTIVE", "READY", ""}:
                return file_info
            if state == "FAILED":
                raise GeminiAPIError(f"Gemini file {name} entered FAILED state")
            if time.time() >= deadline:
                raise GeminiAPIError(f"Timed out waiting for Gemini file {name} to become ACTIVE")
            time.sleep(poll_interval_seconds)

    def generate_labels(
        self,
        *,
        left_video_part: dict[str, Any],
        right_video_part: dict[str, Any],
        answer_type: str,
        pair_questions: list[dict[str, object]],
    ) -> tuple[dict[str, Any], str, str]:
        prompt_lines = [
            "You are labeling temporal pairwise supervision for the TimeBlind benchmark.",
            "You will receive two videos: LEFT first, then RIGHT.",
            "For each question, choose exactly one positive video: left or right.",
            f"The answer type is {answer_type}. The positive candidate is {POSITIVE_CANDIDATES[answer_type]!r} and the negative candidate is {NEGATIVE_CANDIDATES[answer_type]!r}.",
            "Base the answer on temporal evidence only.",
            f"Choose temporal_category from: {', '.join(TEMPORAL_CATEGORIES)}.",
            "Return strict JSON only.",
            "Return only pair_labels. Do not include rationales or extra prose.",
            "Questions:",
        ]
        for item in pair_questions:
            prompt_lines.append(f"- pair_index={item['pair_index']} roles={item['roles']}: {item['question']}")
        prompt_text = "\n".join(prompt_lines)

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "LEFT VIDEO"},
                        left_video_part,
                        {"text": "RIGHT VIDEO"},
                        right_video_part,
                        {"text": prompt_text},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_output_tokens,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "pair_labels": {
                            "type": "ARRAY",
                            "minItems": len(pair_questions),
                            "maxItems": len(pair_questions),
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "pair_index": {"type": "INTEGER"},
                                    "positive_video": {"type": "STRING"},
                                    "confidence": {"type": "NUMBER"},
                                    "temporal_category": {"type": "STRING", "enum": list(TEMPORAL_CATEGORIES)},
                                },
                                "required": [
                                    "pair_index",
                                    "positive_video",
                                    "confidence",
                                    "temporal_category",
                                ],
                            },
                        },
                    },
                    "required": ["pair_labels"],
                },
            },
        }
        response = self._request_json(
            "POST",
            f"{self._base_url}/v1beta/models/{parse.quote(self._model, safe='')}:generateContent",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        raw_text_parts: list[str] = []
        for candidate in response.get("candidates", []):
            content = candidate.get("content", {})
            for part in content.get("parts", []):
                text = part.get("text")
                if text:
                    raw_text_parts.append(str(text))
        raw_text = "\n".join(raw_text_parts).strip()
        if not raw_text:
            raise GeminiAPIError(f"Gemini did not return text content: {response}")
        parsed_response = parse_model_json(raw_text)
        return parsed_response, raw_text, self._model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Label TimeBlind video pairs with an offline Gemini teacher and emit resumable pairwise "
            "distillation targets."
        )
    )
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmark")
    parser.add_argument("--dataset-path", type=Path, default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl")
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument(
        "--score-details-file",
        type=Path,
        default=None,
        help="Optional trial-level pseudo score_details artifact derived from the teacher labels.",
    )
    parser.add_argument("--upload-cache-file", type=Path, default=None)
    parser.add_argument("--limit-instances", type=int, default=None)
    parser.add_argument(
        "--max-new-instances",
        type=int,
        default=None,
        help="Process at most this many not-yet-labeled instances in this invocation.",
    )
    parser.add_argument(
        "--media-mode",
        type=str,
        choices=("auto", "files", "inline"),
        default="auto",
        help="How to send videos to Gemini. 'auto' prefers Files API but falls back to inline data on permission errors.",
    )
    parser.add_argument("--model", type=str, default="gemini-2.5-pro")
    parser.add_argument(
        "--fallback-models",
        type=str,
        default="gemini-2.5-flash",
        help="Comma-separated fallback models to try if the preferred model is quota-limited or temporarily unavailable.",
    )
    parser.add_argument("--api-key-env", type=str, default="GEMINI_API_KEY")
    parser.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help="Optional file containing the API key or an export/assignment line for it.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-backoff-seconds", type=float, default=5.0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--poll-interval-seconds", type=float, default=5.0)
    parser.add_argument("--file-ready-timeout-seconds", type=float, default=600.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=300.0)
    return parser.parse_args()


def ensure_answer_type(instance_trials: tuple[TrialSample, TrialSample, TrialSample, TrialSample]) -> str:
    answer_types = {trial.answer_type for trial in instance_trials}
    if len(answer_types) != 1:
        raise ValueError(f"Sample {instance_trials[0].sample_id} mixes answer types: {answer_types}")
    return next(iter(answer_types))


def ensure_video_pair(instance_trials: tuple[TrialSample, TrialSample, TrialSample, TrialSample]) -> tuple[TrialSample, TrialSample]:
    left_a, right_a = instance_trials[0], instance_trials[1]
    left_b, right_b = instance_trials[2], instance_trials[3]
    if left_a.video_relpath != left_b.video_relpath or right_a.video_relpath != right_b.video_relpath:
        raise ValueError(f"Sample {left_a.sample_id} does not reuse the same left/right videos across both questions")
    return left_a, right_a


def build_pair_questions(instance_trials: tuple[TrialSample, TrialSample, TrialSample, TrialSample]) -> list[dict[str, object]]:
    questions: list[dict[str, object]] = []
    for pair_index, (left_role, right_role) in enumerate(QUESTION_PAIR_ROLES):
        left_trial = instance_trials[left_role]
        right_trial = instance_trials[right_role]
        if left_trial.raw_question != right_trial.raw_question:
            raise ValueError(
                f"Sample {left_trial.sample_id} has mismatched question text for roles {(left_role, right_role)}"
            )
        questions.append(
            {
                "pair_index": pair_index,
                "roles": [left_role, right_role],
                "question": left_trial.raw_question,
                "prompt_question": left_trial.prompt_question,
            }
        )
    return questions


def validate_pair_labels(
    *,
    sample_id: int,
    answer_type: str,
    pair_questions: list[dict[str, object]],
    parsed_response: dict[str, Any],
) -> list[dict[str, object]]:
    pair_labels = parsed_response.get("pair_labels")
    if not isinstance(pair_labels, list) or len(pair_labels) != len(pair_questions):
        raise GeminiAPIError(f"Sample {sample_id}: expected {len(pair_questions)} pair_labels, got {parsed_response!r}")

    normalized_labels: list[dict[str, object]] = []
    seen_indices: set[int] = set()
    question_lookup = {int(item["pair_index"]): item for item in pair_questions}
    for item in pair_labels:
        if not isinstance(item, dict):
            raise GeminiAPIError(f"Sample {sample_id}: pair label must be an object, got {item!r}")
        pair_index = int(item["pair_index"])
        if pair_index in seen_indices:
            raise GeminiAPIError(f"Sample {sample_id}: duplicate pair_index {pair_index}")
        if pair_index not in question_lookup:
            raise GeminiAPIError(f"Sample {sample_id}: unknown pair_index {pair_index}")
        positive_video = str(item["positive_video"]).strip().lower()
        if positive_video not in {"left", "right"}:
            raise GeminiAPIError(f"Sample {sample_id}: invalid positive_video {positive_video!r}")
        temporal_category = normalize_temporal_category(item["temporal_category"])
        confidence = ensure_confidence(item["confidence"])
        rationale = str(item.get("rationale", "")).strip()
        question_info = question_lookup[pair_index]
        left_role, right_role = [int(role) for role in question_info["roles"]]
        values = {
            left_role: 1 if positive_video == "left" else 0,
            right_role: 0 if positive_video == "left" else 1,
        }
        normalized_labels.append(
            {
                "pair_index": pair_index,
                "roles": [left_role, right_role],
                "question": question_info["question"],
                "prompt_question": question_info["prompt_question"],
                "answer_type": answer_type,
                "positive_candidate": POSITIVE_CANDIDATES[answer_type],
                "negative_candidate": NEGATIVE_CANDIDATES[answer_type],
                "positive_video": positive_video,
                "confidence": confidence,
                "margin": confidence_to_margin(confidence),
                "temporal_category": temporal_category,
                "rationale": rationale,
                "selected_values": values,
            }
        )
        seen_indices.add(pair_index)
    normalized_labels.sort(key=lambda item: int(item["pair_index"]))
    return normalized_labels


def build_instance_record(
    *,
    sample_id: int,
    teacher_model: str,
    instance_trials: tuple[TrialSample, TrialSample, TrialSample, TrialSample],
    left_trial: TrialSample,
    right_trial: TrialSample,
    answer_type: str,
    pair_labels: list[dict[str, object]],
    raw_response_text: str,
    global_notes: object,
) -> dict[str, object]:
    values = [0, 0, 0, 0]
    for label in pair_labels:
        for role, value in dict(label["selected_values"]).items():
            values[int(role)] = int(value)
    return {
        "sample_id": sample_id,
        "teacher_backend": "gemini",
        "teacher_model": teacher_model,
        "answer_type": answer_type,
        "left_video_path": left_trial.video_relpath,
        "right_video_path": right_trial.video_relpath,
        "role_to_index": {trial.role: trial.index for trial in instance_trials},
        "pair_labels": pair_labels,
        "instance_pattern": "".join(str(value) for value in values),
        "global_notes": global_notes,
        "raw_response_text": raw_response_text,
    }


def build_score_details(records: list[dict[str, object]]) -> list[dict[str, object]]:
    details: list[dict[str, object]] = []
    for record in sorted(records, key=instance_key):
        sample_id = int(record["sample_id"])
        answer_type = str(record["answer_type"])
        role_to_index = {int(key): int(value) for key, value in dict(record.get("role_to_index", {})).items()}
        for label in record["pair_labels"]:
            selected_values = {int(key): int(value) for key, value in dict(label["selected_values"]).items()}
            positive_candidate = str(label["positive_candidate"])
            negative_candidate = str(label["negative_candidate"])
            margin = float(label["margin"])
            left_role, right_role = [int(role) for role in label["roles"]]
            left_positive = selected_values[left_role] == 1
            left_scores = {
                positive_candidate: margin / 2 if left_positive else -margin / 2,
                negative_candidate: -margin / 2 if left_positive else margin / 2,
            }
            right_scores = {
                positive_candidate: -margin / 2 if left_positive else margin / 2,
                negative_candidate: margin / 2 if left_positive else -margin / 2,
            }
            pair_trials = (
                (
                    left_role,
                    record["left_video_path"],
                    label["prompt_question"],
                    left_scores,
                    positive_candidate if left_positive else negative_candidate,
                ),
                (
                    right_role,
                    record["right_video_path"],
                    label["prompt_question"],
                    right_scores,
                    negative_candidate if left_positive else positive_candidate,
                ),
            )
            for role, video_path, question, scores, model_output in pair_trials:
                detail = {
                    "index": role_to_index.get(int(role), sample_id * 4 + int(role)),
                    "sample_id": sample_id,
                    "role": int(role),
                    "video_path": video_path,
                    "question": question,
                    "answer_type": answer_type,
                    "candidate_scores": scores,
                    "model_output": model_output,
                    "backend": "gemini_teacher",
                    "model_id": record["teacher_model"],
                    "teacher_positive_video": label["positive_video"],
                    "teacher_confidence": label["confidence"],
                    "teacher_margin": label["margin"],
                    "teacher_temporal_category": label["temporal_category"],
                    "teacher_rationale": label["rationale"],
                    "teacher_pattern": record["instance_pattern"],
                    "teacher_pair_index": label["pair_index"],
                }
                details.append(detail)
    return sorted(details, key=score_detail_key)


def build_inline_video_part(video_path: Path) -> dict[str, Any]:
    mime_type = mimetypes.guess_type(video_path.name)[0] or "video/mp4"
    encoded = base64.b64encode(video_path.read_bytes()).decode("ascii")
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": encoded,
        }
    }


def load_records(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise RuntimeError(f"Expected {path} to contain a JSON list")
    normalized = [item for item in data if isinstance(item, dict) and "sample_id" in item and "pair_labels" in item]
    return sorted(normalized, key=instance_key)


def load_upload_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected {path} to contain a JSON object for upload cache")
    cache: dict[str, dict[str, Any]] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            cache[str(key)] = value
    return cache


def main() -> None:
    args = parse_args()
    api_key = load_api_key(args.api_key_env, args.api_key_file)

    upload_cache_file = args.upload_cache_file or args.output_file.with_suffix(".uploads.json")

    trials = load_trials(args.dataset_path, args.benchmark_root)
    instances = group_instances(trials)
    if args.limit_instances is not None:
        instances = instances[: args.limit_instances]

    model_candidates: list[str] = []
    for model_name in [args.model, *[item.strip() for item in args.fallback_models.split(",") if item.strip()]]:
        if model_name not in model_candidates:
            model_candidates.append(model_name)
    clients = {
        model_name: GeminiClient(
            api_key=api_key,
            model=model_name,
            timeout_seconds=args.request_timeout_seconds,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            max_retries=args.max_retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
        )
        for model_name in model_candidates
    }

    records: list[dict[str, object]] = []
    processed_sample_ids: set[int] = set()
    if args.output_file.exists():
        records = load_records(args.output_file)
        processed_sample_ids = {int(record["sample_id"]) for record in records}
        print(
            {
                "resume_file": str(args.output_file),
                "existing_records": len(records),
                "remaining_instances": len(instances) - len(processed_sample_ids),
            },
            flush=True,
        )

    upload_cache = load_upload_cache(upload_cache_file)
    def get_or_upload(video_path: Path) -> dict[str, Any]:
        cache_key = str(video_path.resolve())
        cached = upload_cache.get(cache_key)
        if cached is not None and cached.get("uri") and cached.get("mime_type"):
            return cached

        uploaded = client.upload_file(video_path)
        if str(uploaded.get("state", "")).upper() not in {"ACTIVE", "READY", ""}:
            uploaded = client.wait_until_active(
                str(uploaded["name"]),
                poll_interval_seconds=args.poll_interval_seconds,
                timeout_seconds=args.file_ready_timeout_seconds,
            )
        upload_cache[cache_key] = uploaded
        write_json(upload_cache_file, upload_cache)
        return uploaded

    def get_video_part(video_path: Path) -> dict[str, Any]:
        if args.media_mode == "inline":
            return build_inline_video_part(video_path)
        if args.media_mode == "files":
            uploaded = get_or_upload(video_path)
            return {
                "file_data": {
                    "mime_type": uploaded["mime_type"],
                    "file_uri": uploaded["uri"],
                }
            }
        try:
            uploaded = get_or_upload(video_path)
            return {
                "file_data": {
                    "mime_type": uploaded["mime_type"],
                    "file_uri": uploaded["uri"],
                }
            }
        except GeminiAPIError as exc:
            if "PERMISSION_DENIED" not in str(exc) and "does not have permission" not in str(exc):
                raise
            return build_inline_video_part(video_path)

    pending_instances = [instance for instance in instances if instance.sample_id not in processed_sample_ids]
    if args.max_new_instances is not None:
        pending_instances = pending_instances[: args.max_new_instances]
    total_instances = len(instances)
    starting_count = len(records)

    for offset, instance in enumerate(pending_instances, start=1):
        answer_type = ensure_answer_type(instance.trials)
        left_trial, right_trial = ensure_video_pair(instance.trials)
        pair_questions = build_pair_questions(instance.trials)
        left_video_part = get_video_part(left_trial.video_path)
        right_video_part = get_video_part(right_trial.video_path)
        last_error: Exception | None = None
        parsed_response = None
        raw_response_text = ""
        selected_model = args.model
        for model_name in model_candidates:
            try:
                parsed_response, raw_response_text, selected_model = clients[model_name].generate_labels(
                    left_video_part=left_video_part,
                    right_video_part=right_video_part,
                    answer_type=answer_type,
                    pair_questions=pair_questions,
                )
                break
            except GeminiAPIError as exc:
                last_error = exc
                if not is_model_fallback_error(exc) or model_name == model_candidates[-1]:
                    raise
        if parsed_response is None:
            if last_error is not None:
                raise last_error
            raise RuntimeError("Gemini label generation failed without an error")
        pair_labels = validate_pair_labels(
            sample_id=instance.sample_id,
            answer_type=answer_type,
            pair_questions=pair_questions,
            parsed_response=parsed_response,
        )
        records.append(
            build_instance_record(
                sample_id=instance.sample_id,
                teacher_model=selected_model,
                instance_trials=instance.trials,
                left_trial=left_trial,
                right_trial=right_trial,
                answer_type=answer_type,
                pair_labels=pair_labels,
                raw_response_text=raw_response_text,
                global_notes=parsed_response.get("global_notes"),
            )
        )
        records.sort(key=instance_key)
        processed_total = starting_count + offset
        if args.progress_every > 0 and (processed_total % args.progress_every == 0 or processed_total == total_instances):
            print(
                {
                    "processed_instances": processed_total,
                    "total_instances": total_instances,
                    "sample_id": instance.sample_id,
                    "left_video": left_trial.video_relpath,
                    "right_video": right_trial.video_relpath,
                },
                flush=True,
            )
        if args.checkpoint_every > 0 and processed_total % args.checkpoint_every == 0:
            write_json(args.output_file, records)
            if args.score_details_file is not None:
                write_json(args.score_details_file, build_score_details(records))
            print(
                {
                    "checkpoint_written": str(args.output_file),
                    "processed_instances": processed_total,
                },
                flush=True,
            )

    write_json(args.output_file, records)
    if args.score_details_file is not None:
        write_json(args.score_details_file, build_score_details(records))
    print(f"Wrote {len(records)} Gemini teacher records to {args.output_file}")
    if args.score_details_file is not None:
        print(f"Wrote teacher score details to {args.score_details_file}")
    print(f"Upload cache: {upload_cache_file}")


if __name__ == "__main__":
    main()
