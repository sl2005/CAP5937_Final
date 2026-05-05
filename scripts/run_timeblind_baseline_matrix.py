#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = (
    ("molmo2-4b", "allenai/Molmo2-4B"),
    ("molmo2-8b", "allenai/Molmo2-8B"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a controlled matrix of clean TimeBlind Molmo baselines, score them with the "
            "official evaluator, and write a compact comparison summary."
        )
    )
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        help="Model spec in the form label=model_id. Can be passed multiple times.",
    )
    parser.add_argument(
        "--max-fps",
        type=float,
        action="append",
        default=None,
        help="FPS settings to evaluate. Can be passed multiple times.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=ROOT / "benchmark",
        help="Path containing the upstream TimeBlind benchmark repo.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=ROOT / "benchmark" / "TimeBlind" / "data.jsonl",
        help="Path to the TimeBlind JSONL dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "baseline-matrix",
        help="Directory where per-run outputs and the final summary are written.",
    )
    parser.add_argument(
        "--limit-instances",
        type=int,
        default=None,
        help="Only run the first N four-trial instances for smoke testing.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Transformers device_map passed through to the baseline runner.",
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=ROOT / "outputs" / "hf-cache",
        help="Directory used for Hugging Face caches when downloading model weights.",
    )
    parser.add_argument(
        "--torch-home",
        type=Path,
        default=ROOT / "outputs" / "torch-hub",
        help="Directory used for torch.hub caches and checkpoints.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path for the compact matrix summary JSON.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing diagnostics.json for a run directory instead of rerunning it.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands that would run without executing them.",
    )
    return parser.parse_args()


def parse_models(model_specs: list[str] | None) -> list[tuple[str, str]]:
    if not model_specs:
        return list(DEFAULT_MODELS)

    models: list[tuple[str, str]] = []
    for spec in model_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --model value {spec!r}; expected label=model_id")
        label, model_id = spec.split("=", 1)
        label = label.strip()
        model_id = model_id.strip()
        if not label or not model_id:
            raise ValueError(f"Invalid --model value {spec!r}; expected label=model_id")
        models.append((label, model_id))
    return models


def format_fps(max_fps: float) -> str:
    text = f"{max_fps:g}"
    return text.replace(".", "p")


def run_command(command: list[str], *, dry_run: bool) -> None:
    print("DRY_RUN" if dry_run else "RUN", " ".join(command))
    if dry_run:
        return
    subprocess.run(command, check=True, cwd=ROOT)


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def compact_row(run_dir: Path, diagnostics: dict[str, object]) -> dict[str, object]:
    overall = diagnostics["overall"]
    pattern_audit = diagnostics["pattern_audit"]
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "I_Acc": overall["I_Acc"],
        "Acc": overall["Acc"],
        "Q_Acc": overall["Q_Acc"],
        "V_Acc": overall["V_Acc"],
        "dominant_expected_pattern": pattern_audit["dominant_expected_pattern"],
        "dominant_predicted_pattern": pattern_audit["dominant_predicted_pattern"],
        "predicted_within_expected_orientation_family_rate": (
            pattern_audit["predicted_within_expected_orientation_family_rate"]
        ),
        "predicted_all_question_pairs_opposite_rate": (
            pattern_audit["predicted_all_question_pairs_opposite_rate"]
        ),
        "predicted_all_video_pairs_opposite_rate": (
            pattern_audit["predicted_all_video_pairs_opposite_rate"]
        ),
    }


def print_matrix(rows: list[dict[str, object]]) -> None:
    headers = (
        "run_dir",
        "I_Acc",
        "Acc",
        "Q_Acc",
        "V_Acc",
        "dominant_expected_pattern",
        "dominant_predicted_pattern",
        "predicted_within_expected_orientation_family_rate",
        "predicted_all_question_pairs_opposite_rate",
        "predicted_all_video_pairs_opposite_rate",
    )
    print("\t".join(headers))
    for row in rows:
        print("\t".join(str(row[header]) for header in headers))


def main() -> None:
    args = parse_args()
    models = parse_models(args.model)
    max_fps_values = args.max_fps or [1.0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.hf_home.mkdir(parents=True, exist_ok=True)
    args.torch_home.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for label, model_id in models:
        for max_fps in max_fps_values:
            run_name = f"{label}-independent-maxfps{format_fps(max_fps)}"
            if args.limit_instances is not None:
                run_name = f"{run_name}-limit{args.limit_instances}"
            run_dir = args.output_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            predictions_file = run_dir / "predictions.json"
            score_details_file = run_dir / "score_details.json"
            diagnostics_file = run_dir / "diagnostics.json"

            if args.skip_existing and diagnostics_file.is_file():
                diagnostics = read_json(diagnostics_file)
                row = compact_row(run_dir, diagnostics)
                row["model_label"] = label
                row["model_id"] = model_id
                row["max_fps"] = max_fps
                rows.append(row)
                continue

            baseline_command = [
                sys.executable,
                "scripts/run_timeblind_baseline.py",
                "--backend",
                "molmo2",
                "--model-id",
                model_id,
                "--device-map",
                args.device_map,
                "--max-fps",
                f"{max_fps}",
                "--hf-home",
                str(args.hf_home),
                "--torch-home",
                str(args.torch_home),
                "--decision-policy",
                "independent",
                "--benchmark-root",
                str(args.benchmark_root),
                "--dataset-path",
                str(args.dataset_path),
                "--output-file",
                str(predictions_file),
                "--score-details-file",
                str(score_details_file),
            ]
            if args.limit_instances is not None:
                baseline_command.extend(["--limit-instances", str(args.limit_instances)])
            run_command(baseline_command, dry_run=args.dry_run)

            run_command(
                [
                    sys.executable,
                    str(args.benchmark_root / "utils.py"),
                    "--results_dir",
                    str(predictions_file),
                    "--dataset_path",
                    str(args.dataset_path),
                ]
                ,
                dry_run=args.dry_run,
            )
            run_command(
                [
                    sys.executable,
                    "scripts/analyze_timeblind_results.py",
                    "--score-details-file",
                    str(score_details_file),
                    "--decision-policy",
                    "independent",
                    "--benchmark-root",
                    str(args.benchmark_root),
                    "--dataset-path",
                    str(args.dataset_path),
                    "--output-json",
                    str(diagnostics_file),
                ]
                ,
                dry_run=args.dry_run,
            )

            if args.dry_run:
                continue
            diagnostics = read_json(diagnostics_file)
            row = compact_row(run_dir, diagnostics)
            row["model_label"] = label
            row["model_id"] = model_id
            row["max_fps"] = max_fps
            rows.append(row)

    rows.sort(key=lambda row: (str(row["model_label"]), float(row["max_fps"])))
    if args.dry_run:
        print("Dry run complete.")
        return
    print_matrix(rows)

    output_json = args.output_json or (args.output_dir / "summary.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(f"Wrote baseline matrix to {output_json}")


if __name__ == "__main__":
    main()
