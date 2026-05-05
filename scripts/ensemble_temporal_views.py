#!/usr/bin/env python3
"""Ensemble multi-view Molmo score_details by weighted-averaging per-candidate logits.

Writes a merged score_details.json then re-applies the chosen decision policy
through experiments.timeblind.policies.apply_decision_policy and emits
predictions.json + diagnostics.json. The default view's row metadata
(question, video_path, sample_id, role, answer_type, positive_candidate,
negative_candidate) is kept; only `candidate_scores` are averaged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.timeblind.policies import apply_decision_policy  # noqa: E402


def load_views(view_specs: list[tuple[str, float, Path]]) -> dict[str, list[dict]]:
    out = {}
    for name, _w, path in view_specs:
        out[name] = json.load(open(path))
    return out


def merge(view_specs, base_name: str, out_dir: Path, decision_policy: str,
          dataset_path: Path):
    views = load_views(view_specs)
    base_rows = views[base_name]
    indexed = {name: {r["index"]: r for r in rows} for name, rows in views.items()}
    weights = {name: w for name, w, _ in view_specs}

    merged_rows = []
    for r in base_rows:
        idx = r["index"]
        cands = list(r["candidate_scores"].keys())
        avg = {c: 0.0 for c in cands}
        wsum = 0.0
        for vname, w in weights.items():
            row = indexed[vname].get(idx)
            if row is None:
                continue
            cs = row["candidate_scores"]
            if set(cs.keys()) != set(cands):
                continue
            for c in cands:
                avg[c] += w * cs[c]
            wsum += w
        if wsum > 0:
            avg = {c: v / wsum for c, v in avg.items()}
        new = dict(r)
        new["candidate_scores"] = avg
        new["ensemble_weights"] = weights
        merged_rows.append(new)

    out_dir.mkdir(parents=True, exist_ok=True)
    annotated, predictions = apply_decision_policy(merged_rows, decision_policy=decision_policy)
    (out_dir / "score_details.json").write_text(json.dumps(annotated, indent=2))
    (out_dir / "predictions.json").write_text(json.dumps(predictions, indent=2))
    print(f"wrote {out_dir}/score_details.json, predictions.json (n={len(annotated)})")

    # Run analyzer
    import subprocess
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "analyze_timeblind_results.py"),
        "--score-details-file", str(out_dir / "score_details.json"),
        "--benchmark-root", str(REPO_ROOT / "benchmark"),
        "--dataset-path", str(dataset_path),
        "--decision-policy", decision_policy,
        "--output-json", str(out_dir / "diagnostics.json"),
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="append", required=True,
                    help="name=weight=path (use --view multiple times)")
    ap.add_argument("--base", required=True, help="View name to use for row metadata")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--decision-policy", default="pairwise-margin")
    ap.add_argument("--dataset-path", default="benchmark/TimeBlind/data.jsonl", type=Path)
    args = ap.parse_args()

    specs = []
    for v in args.view:
        name, w, p = v.split("=", 2)
        specs.append((name, float(w), Path(p)))
    merge(specs, args.base, args.out_dir, args.decision_policy, args.dataset_path)


if __name__ == "__main__":
    main()
