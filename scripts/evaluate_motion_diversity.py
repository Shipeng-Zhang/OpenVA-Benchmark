#!/usr/bin/env python3
"""Compute motion diversity from existing F2F video segments.

For a single run, this measures diversity among already generated
assistant-speaking clips by extracting central-face ROI optical-flow trajectory
descriptors and averaging pairwise cosine distances.

For multiple seed runs, this measures the stricter same-input protocol: compare
clips with the same case_id and logical turn_id across seed runs only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_f2f_metrics import assistant_intervals, extract_segments, jsonl_load

DEFAULT_RUN_DIR = PROJECT_ROOT / "eval_runs/full-efficient-v1"
DEFAULT_OUTPUT_NAME = "motion_diversity"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def distribution(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "minimum": None,
            "p05": None,
            "median": None,
            "p95": None,
            "maximum": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "minimum": float(array.min()),
        "p05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "maximum": float(array.max()),
    }


def available_case_ids(run_dir: Path) -> list[str]:
    offline = sorted(
        path.name for path in (run_dir / "offline_metrics/cases").glob("F2F[0-9][0-9][0-9]")
    )
    online = sorted(path.name for path in (run_dir / "cases").glob("F2F[0-9][0-9][0-9]"))
    return sorted(set(offline) | set(online))


def selected_case_ids(run_dir: Path, requested: str | None) -> list[str]:
    available = available_case_ids(run_dir)
    if not requested:
        return available
    output: list[str] = []
    for token in requested.split(","):
        token = token.strip().upper()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start = int(left.replace("F2F", ""))
            end = int(right.replace("F2F", ""))
            output.extend(f"F2F{index:03d}" for index in range(start, end + 1))
        else:
            output.append(token if token.startswith("F2F") else f"F2F{int(token):03d}")
    missing = sorted(set(output) - set(available))
    if missing:
        raise FileNotFoundError(f"case metrics do not exist: {', '.join(missing)}")
    return list(dict.fromkeys(output))


def segment_paths(run_dir: Path, case_id: str) -> list[Path]:
    return sorted((run_dir / "offline_metrics/cases" / case_id / "segments").glob("turn-*.mp4"))


def materialize_segment_paths(run_dir: Path, case_id: str, output_dir: Path) -> list[Path]:
    offline_segments = segment_paths(run_dir, case_id)
    if offline_segments:
        return offline_segments
    case_dir = run_dir / "cases" / case_id
    # Baseline runners such as OpenTalking-QuickTalk already persist one MP4
    # per logical assistant turn.  Reuse those losslessly instead of decoding,
    # cutting, and re-encoding the concatenated case video.  Apart from being
    # substantially faster, this also prevents codec noise from being mistaken
    # for motion diversity across otherwise identical repeated generations.
    turn_videos = sorted((case_dir / "video").glob("turn-*.mp4"))
    if turn_videos:
        return turn_videos
    media_path = case_dir / "media.mp4"
    events_path = case_dir / "events.jsonl"
    result_path = case_dir / "result.json"
    missing = [str(path) for path in (media_path, events_path, result_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing required run artifacts: {', '.join(missing)}")
    intervals = assistant_intervals(jsonl_load(events_path), read_json(result_path))
    segments_dir = output_dir / "extracted_segments" / run_dir.name / case_id / "segments"
    extract_segments(media_path, intervals, segments_dir)
    return sorted(segments_dir.glob("turn-*.mp4"))


def turn_number(path: Path) -> int:
    return int(path.stem.split("-")[-1])


def central_face_roi(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape[:2]
    top = int(height * 0.16)
    bottom = int(height * 0.78)
    left = int(width * 0.18)
    right = int(width * 0.82)
    return gray[top:bottom, left:right]


def sample_gray_rois(
    video_path: Path, sample_fps: float, max_frames: int, roi_size: int
) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if source_fps <= 0:
        capture.release()
        raise RuntimeError(f"invalid FPS for {video_path}: {source_fps}")
    if frame_count <= 2:
        capture.release()
        raise RuntimeError(f"not enough frames for {video_path}: {frame_count}")
    target_frames = min(max_frames, max(3, int(round(frame_count / source_fps * sample_fps))))
    indices = np.linspace(0, frame_count - 1, target_frames, dtype=np.int32)
    rois: list[np.ndarray] = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        roi = central_face_roi(gray)
        rois.append(cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_AREA))
    capture.release()
    return rois


def optical_flow_descriptor(
    video_path: Path, sample_fps: float, max_frames: int, roi_size: int
) -> dict[str, Any]:
    frames = sample_gray_rois(video_path, sample_fps, max_frames, roi_size)
    if len(frames) < 3:
        raise RuntimeError(f"not enough sampled frames for {video_path}")
    per_step: list[np.ndarray] = []
    magnitudes: list[float] = []
    for previous, current in zip(frames, frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            current,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        dx = flow[..., 0]
        dy = flow[..., 1]
        magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=False)
        magnitudes.append(float(np.mean(magnitude)))
        hist, _ = np.histogram(
            angle,
            bins=8,
            range=(0.0, math.tau),
            weights=magnitude,
            density=False,
        )
        hist = hist.astype(np.float32)
        hist /= max(float(hist.sum()), 1e-12)
        per_step.append(
            np.concatenate(
                [
                    np.asarray(
                        [
                            float(np.mean(magnitude)),
                            float(np.std(magnitude)),
                            float(np.quantile(magnitude, 0.90)),
                            float(np.mean(dx)),
                            float(np.mean(dy)),
                        ],
                        dtype=np.float32,
                    ),
                    hist,
                ]
            )
        )
    trajectory = np.mean(np.stack(per_step, axis=0), axis=0)
    norm = float(np.linalg.norm(trajectory))
    normalized = trajectory / norm if norm > 1e-12 else trajectory
    return {
        "sampled_frames": len(frames),
        "flow_steps": len(per_step),
        "mean_flow_magnitude": float(np.mean(magnitudes)),
        "descriptor": normalized.astype(np.float32).tolist(),
    }


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    left_array = np.asarray(left, dtype=np.float32)
    right_array = np.asarray(right, dtype=np.float32)
    denominator = float(np.linalg.norm(left_array) * np.linalg.norm(right_array))
    if denominator <= 1e-12:
        return 0.0
    similarity = float(np.dot(left_array, right_array) / denominator)
    return float(np.clip(1.0 - similarity, 0.0, 2.0) / 2.0)


def pairwise_distances(descriptors: Iterable[Sequence[float]]) -> list[float]:
    values = list(descriptors)
    distances: list[float] = []
    for left_index, left in enumerate(values):
        for right in values[left_index + 1 :]:
            distances.append(cosine_distance(left, right))
    return distances


def score_single_run(
    run_dir: Path,
    output_dir: Path,
    case_ids: Sequence[str],
    sample_fps: float,
    max_frames: int,
    roi_size: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    case_scores: list[float] = []
    descriptors: list[Sequence[float]] = []
    errors: list[dict[str, str]] = []

    for case_id in case_ids:
        case_descriptors: list[Sequence[float]] = []
        segments: list[Path] = []
        try:
            segments = materialize_segment_paths(run_dir, case_id, output_dir)
        except Exception as exc:
            errors.append({"case_id": case_id, "error": str(exc)})
        print(f"[{case_id}] segments={len(segments)}", flush=True)
        for segment in segments:
            try:
                descriptor = optical_flow_descriptor(segment, sample_fps, max_frames, roi_size)
            except Exception as exc:
                errors.append({"case_id": case_id, "segment": str(segment), "error": str(exc)})
                continue
            row = {
                "case_id": case_id,
                "turn_id": turn_number(segment),
                "video": str(segment.resolve()),
                **descriptor,
            }
            rows.append(row)
            case_descriptors.append(descriptor["descriptor"])
        distances = pairwise_distances(case_descriptors)
        if distances:
            case_scores.append(float(np.mean(distances)))
        descriptors.extend(case_descriptors)

    global_pairwise = pairwise_distances(descriptors)
    summary = {
        "schema_version": 2,
        "generated_at": now_iso(),
        "run_dir": str(run_dir),
        "status": "complete" if rows else "empty",
        "metric_name": "Motion Diversity Score",
        "primary_metric": "single_run_optical_flow_pairwise_distance",
        "score": float(np.mean(global_pairwise)) if global_pairwise else None,
        "case_mean_score": float(np.mean(case_scores)) if case_scores else None,
        "case_scores": distribution(case_scores),
        "pairwise_distances": distribution(global_pairwise),
        "segments_scored": len(rows),
        "cases_scored": len({row["case_id"] for row in rows}),
        "sample_fps": sample_fps,
        "max_frames_per_segment": max_frames,
        "roi_size": roi_size,
        "method": (
            "Dense optical flow is computed on the central face ROI of existing "
            "assistant-only clips. Each clip is represented by average motion "
            "magnitude/direction statistics; the score is mean pairwise cosine "
            "distance remapped to [0, 1]."
        ),
        "strict_multi_seed": False,
        "limitation": (
            "The current run has one generation per input. This is a single-run "
            "trajectory diversity proxy, not the strict same-input multi-seed protocol."
        ),
        "errors": errors[:50],
        "error_count": len(errors),
    }
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "turn_descriptors.json", rows)
    write_descriptor_csv(output_dir / "turn_descriptors.csv", rows)
    return summary


def write_descriptor_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "case_id",
            "turn_id",
            "seed",
            "run_dir",
            "video",
            "sampled_frames",
            "flow_steps",
            "mean_flow_magnitude",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def score_multi_seed(
    run_dirs: Sequence[Path],
    seed_labels: Sequence[str],
    output_dir: Path,
    case_ids: Sequence[str],
    sample_fps: float,
    max_frames: int,
    roi_size: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    # Repeated deterministic baselines can emit byte-identical videos. Cache
    # descriptors by content hash so strict repeat evaluation scores the exact
    # same artifact once without changing the metric or its aggregation.
    descriptor_cache: dict[str, dict[str, Any]] = {}
    for run_dir, seed in zip(run_dirs, seed_labels):
        for case_id in case_ids:
            segments: list[Path] = []
            try:
                segments = materialize_segment_paths(run_dir, case_id, output_dir)
            except Exception as exc:
                errors.append({"seed": seed, "run_dir": str(run_dir), "case_id": case_id, "error": str(exc)})
            print(f"[seed={seed} {case_id}] segments={len(segments)}", flush=True)
            for segment in segments:
                try:
                    content_hash = file_sha256(segment)
                    descriptor = descriptor_cache.get(content_hash)
                    if descriptor is None:
                        descriptor = optical_flow_descriptor(
                            segment, sample_fps, max_frames, roi_size
                        )
                        descriptor_cache[content_hash] = descriptor
                except Exception as exc:
                    errors.append(
                        {
                            "seed": seed,
                            "run_dir": str(run_dir),
                            "case_id": case_id,
                            "segment": str(segment),
                            "error": str(exc),
                        }
                    )
                    continue
                rows.append(
                    {
                        "seed": seed,
                        "run_dir": str(run_dir),
                        "case_id": case_id,
                        "turn_id": turn_number(segment),
                        "video": str(segment.resolve()),
                        "video_sha256": content_hash,
                        **descriptor,
                    }
                )

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["case_id"]), int(row["turn_id"])), []).append(row)

    group_rows: list[dict[str, Any]] = []
    distances_all: list[float] = []
    case_scores: dict[str, list[float]] = {}
    for (case_id, turn_id), group in sorted(grouped.items()):
        present_seeds = sorted({str(row["seed"]) for row in group})
        distances = pairwise_distances(row["descriptor"] for row in group)
        if not distances:
            continue
        score = float(np.mean(distances))
        distances_all.extend(distances)
        case_scores.setdefault(case_id, []).append(score)
        group_rows.append(
            {
                "case_id": case_id,
                "turn_id": turn_id,
                "score": score,
                "seed_count": len(present_seeds),
                "seeds": present_seeds,
                "pairwise": distribution(distances),
            }
        )

    case_summary = [
        {
            "case_id": case_id,
            "score": float(np.mean(scores)),
            "turn_groups": len(scores),
        }
        for case_id, scores in sorted(case_scores.items())
    ]
    summary = {
        "schema_version": 2,
        "generated_at": now_iso(),
        "run_dirs": [str(path) for path in run_dirs],
        "seeds": list(seed_labels),
        "status": "complete" if group_rows else "empty",
        "metric_name": "Motion Diversity Score",
        "primary_metric": "strict_multi_seed_same_case_turn_optical_flow_pairwise_distance",
        "score": float(np.mean(distances_all)) if distances_all else None,
        "case_mean_score": float(np.mean([row["score"] for row in case_summary])) if case_summary else None,
        "case_scores": case_summary,
        "pairwise_distances": distribution(distances_all),
        "segments_scored": len(rows),
        "unique_video_contents_scored": len(descriptor_cache),
        "case_turn_groups_scored": len(group_rows),
        "cases_scored": len(case_summary),
        "sample_fps": sample_fps,
        "max_frames_per_segment": max_frames,
        "roi_size": roi_size,
        "method": (
            "For each seed run, assistant-only clips are extracted with the same "
            "media-boundary logic used by offline LSE/VBench evaluation. Dense optical "
            "flow is computed on the central face ROI. Diversity is the mean pairwise "
            "cosine distance, remapped to [0, 1], comparing only videos with the same "
            "case_id and logical turn_id across different seeds."
        ),
        "strict_multi_seed": True,
        "limitation": (
            "This repeats the full dialogue pipeline with fixed case inputs and different "
            "DyStream seeds. If upstream LLM/TTS output changes between runs, that variation "
            "is included in the measured end-to-end motion diversity."
        ),
        "errors": errors[:50],
        "error_count": len(errors),
    }
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "turn_descriptors.json", rows)
    write_json(output_dir / "case_turn_scores.json", group_rows)
    write_descriptor_csv(output_dir / "turn_descriptors.csv", rows)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--run-dirs", nargs="+", type=Path, help="multiple seed run dirs")
    parser.add_argument("--seed-labels", nargs="+", help="labels matching --run-dirs")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--cases", help="comma-separated IDs/ranges, e.g. F2F001-F2F010")
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--max-frames", type=int, default=64)
    parser.add_argument("--roi-size", type=int, default=64)
    args = parser.parse_args()

    if args.run_dirs:
        run_dirs = [path.resolve() for path in args.run_dirs]
        seed_labels = args.seed_labels or [path.name for path in run_dirs]
        if len(seed_labels) != len(run_dirs):
            raise ValueError("--seed-labels must have the same length as --run-dirs")
        output_dir = run_dirs[0].parent / args.output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        case_ids = selected_case_ids(run_dirs[0], args.cases)
        summary = score_multi_seed(
            run_dirs, seed_labels, output_dir, case_ids, args.sample_fps, args.max_frames, args.roi_size
        )
    else:
        run_dir = args.run_dir.resolve()
        output_dir = run_dir / args.output_name
        output_dir.mkdir(parents=True, exist_ok=True)
        case_ids = selected_case_ids(run_dir, args.cases)
        summary = score_single_run(
            run_dir, output_dir, case_ids, args.sample_fps, args.max_frames, args.roi_size
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
