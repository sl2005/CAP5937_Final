#!/usr/bin/env python3
"""Materialize alternate temporal views of the TimeBlind videos for multi-view ensembling.

For a given view (reversed, first_half, last_half, speed2x), this script:
  - reads benchmark/TimeBlind/data.jsonl
  - decodes each video with decord
  - applies the view's frame transform
  - writes the transformed mp4 under outputs/temporal-views/<view>/TimeBlind/videos/
  - copies a matching data.jsonl to outputs/temporal-views/<view>/TimeBlind/data.jsonl

Downstream runs can then set BENCHMARK_ROOT=outputs/temporal-views/<view> and
DATASET_PATH=outputs/temporal-views/<view>/TimeBlind/data.jsonl and the existing
baseline pipeline works unchanged.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np


VIEWS = ("reversed", "first_half", "last_half", "speed2x")


def _select_indices(total_frames: int, view: str) -> list[int]:
    if total_frames <= 0:
        raise ValueError("Video contains no frames")
    if view == "reversed":
        return list(range(total_frames))
    if view == "first_half":
        return list(range(max(1, total_frames // 2)))
    if view == "last_half":
        start = total_frames - max(1, total_frames // 2)
        return list(range(start, total_frames))
    if view == "speed2x":
        return list(range(0, total_frames, 2)) or [0]
    raise ValueError(f"Unknown view: {view}")


def _transform_frames(frames: np.ndarray, view: str) -> np.ndarray:
    if view == "reversed":
        return frames[::-1].copy()
    return frames.copy()


def _process_one(task: tuple[str, str, str, int]) -> tuple[str, bool, str]:
    src_str, dst_str, view, _ = task
    src = Path(src_str)
    dst = Path(dst_str)
    try:
        if dst.exists() and dst.stat().st_size > 0:
            return (src_str, True, "skip_exists")

        import av  # noqa: WPS433
        import decord  # noqa: WPS433
        from fractions import Fraction  # noqa: WPS433

        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(str(src), num_threads=1)
        avg_fps = float(vr.get_avg_fps()) or 30.0
        total = len(vr)
        indices = _select_indices(total, view)
        frames = vr.get_batch(indices).asnumpy()  # (T,H,W,3) uint8
        del vr
        frames = _transform_frames(frames, view)

        # Ensure even dims for H.264 / yuv420p
        h, w = frames.shape[1], frames.shape[2]
        if h % 2 != 0:
            frames = frames[:, : h - 1, :, :]
            h -= 1
        if w % 2 != 0:
            frames = frames[:, :, : w - 1, :]
            w -= 1

        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp.mp4")

        fps_fraction = Fraction(avg_fps).limit_denominator(1000)
        container = av.open(str(tmp), mode="w")
        try:
            stream = container.add_stream("libx264", rate=fps_fraction)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}
            for frame_arr in frames:
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame_arr), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        tmp.replace(dst)
        return (src_str, True, f"ok n={len(frames)} fps={avg_fps:.2f}")
    except Exception as exc:  # pragma: no cover - best-effort logging
        return (src_str, False, f"error: {type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build temporal view videos for TimeBlind.")
    parser.add_argument("--view", choices=VIEWS, required=True)
    parser.add_argument("--benchmark-root", type=Path, default=Path("benchmark"))
    parser.add_argument(
        "--dataset-path", type=Path, default=Path("benchmark/TimeBlind/data.jsonl")
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/temporal-views"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--limit", type=int, default=None, help="Debug: only process first N trials.")
    args = parser.parse_args()

    out_root = args.output_root / args.view
    out_benchmark_root = out_root
    out_dataset = out_root / "TimeBlind" / "data.jsonl"
    out_dataset.parent.mkdir(parents=True, exist_ok=True)

    # Write copy of dataset unchanged (same video_path relpath structure)
    with args.dataset_path.open("r", encoding="utf-8") as src, out_dataset.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            dst.write(line)

    # Build unique video list
    unique_videos: dict[str, Path] = {}
    with args.dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            relpath = item["video_path"]
            unique_videos[relpath] = args.benchmark_root / relpath

    tasks: list[tuple[str, str, str, int]] = []
    for i, (relpath, src_path) in enumerate(sorted(unique_videos.items())):
        if args.limit is not None and i >= args.limit:
            break
        dst_path = out_benchmark_root / relpath
        tasks.append((str(src_path), str(dst_path), args.view, i))

    print(
        {
            "view": args.view,
            "benchmark_root": str(args.benchmark_root),
            "out_root": str(out_root),
            "num_unique_videos": len(tasks),
            "workers": args.workers,
        },
        flush=True,
    )

    ok = 0
    fail = 0
    with mp.get_context("spawn").Pool(processes=args.workers) as pool:
        for idx, (src_str, success, msg) in enumerate(
            pool.imap_unordered(_process_one, tasks, chunksize=4), start=1
        ):
            if success:
                ok += 1
            else:
                fail += 1
                print(f"[FAIL] {src_str}: {msg}", flush=True)
            if idx % 50 == 0 or idx == len(tasks):
                print(f"progress {idx}/{len(tasks)} ok={ok} fail={fail}", flush=True)

    print({"view": args.view, "completed_ok": ok, "completed_fail": fail}, flush=True)
    if fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
