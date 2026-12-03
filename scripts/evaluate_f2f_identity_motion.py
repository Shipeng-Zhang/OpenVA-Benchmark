#!/usr/bin/env python3
"""Evaluate identity consistency and talking-motion quality from an existing F2F run.

The evaluator deliberately reuses assistant-only MP4/WAV segments produced by
``evaluate_f2f_metrics.py``.  It does not start FlashAV2AV or regenerate media.

Metrics:
* face_id_consistency: SCRFD + ArcFace (InsightFace antelopev2), cosine similarity
  to the configured avatar reference image.
* voice_id_consistency: WavLM speaker-verification embeddings, cosine similarity
  to the reference audio for the voice profile actually used by each turn.
* motion_naturalness: VideoReward's Motion Quality (MQ) head.  This is delegated
  to ``run_videoreward_mq.py`` so that the official model is loaded only once.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get("OPENVA_BENCHMARK_DATA_ROOT", str(PROJECT_ROOT / "external")))
DEFAULT_RUN_DIR = PROJECT_ROOT / "eval_runs/full-efficient-v1"
DEFAULT_OUTPUT_NAME = "additional_metrics"
DEFAULT_AVATAR = PROJECT_ROOT / "avatar-minimal-test.png"
DEFAULT_VOICE = PROJECT_ROOT / "reference.wav"
DEFAULT_MALE_VOICE = (
    DEFAULT_DATA_ROOT
    / "runtime/fish-s2-pro/src/sglang-omni-ghproxy/docs/_static/audio/male-voice.wav"
)
DEFAULT_FEMALE_VOICE = (
    DEFAULT_DATA_ROOT
    / "runtime/fish-s2-pro/src/sglang-omni-ghproxy/docs/_static/audio/female-voice.wav"
)
DEFAULT_ANTELOPE = DEFAULT_DATA_ROOT / "eval_models/identity_motion/models/antelopev2"
DEFAULT_WAVLM = DEFAULT_DATA_ROOT / "eval_models/identity_motion/wavlm-base-plus-sv"
DEFAULT_VIDEOREWARD = DEFAULT_DATA_ROOT / "eval_models/identity_motion/VideoReward"
DEFAULT_QWEN = DEFAULT_DATA_ROOT / "eval_models/identity_motion/Qwen2-VL-2B-Instruct"
DEFAULT_VIDEOALIGN = DEFAULT_DATA_ROOT / "eval_tools/VideoAlign"


def utcish_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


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


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float32).reshape(-1)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0:
        raise ValueError("cannot compare a zero-norm embedding")
    return float(np.dot(left, right) / denominator)


def parse_metrics(value: str) -> tuple[str, ...]:
    requested = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    allowed = {"face", "voice", "motion"}
    unknown = set(requested) - allowed
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown metrics: {', '.join(sorted(unknown))}")
    return requested


def case_ids(run_dir: Path, requested: str | None) -> list[str]:
    available = sorted(path.name for path in (run_dir / "cases").glob("F2F[0-9][0-9][0-9]"))
    if not requested:
        return available
    selected: list[str] = []
    for token in requested.split(","):
        token = token.strip().upper()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", 1)
            start = int(left.replace("F2F", ""))
            end = int(right.replace("F2F", ""))
            selected.extend(f"F2F{index:03d}" for index in range(start, end + 1))
        else:
            selected.append(token if token.startswith("F2F") else f"F2F{int(token):03d}")
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"cases do not exist in {run_dir}: {', '.join(missing)}")
    return list(dict.fromkeys(selected))


def segments_for_case(run_dir: Path, case_id: str) -> list[Path]:
    directory = run_dir / "offline_metrics/cases" / case_id / "segments"
    paths = sorted(directory.glob("turn-*.mp4"))
    if not paths:
        raise FileNotFoundError(f"assistant segments missing: {directory}")
    return paths


def turn_number(path: Path) -> int:
    return int(path.stem.split("-")[-1])


def existing_metric(path: Path, name: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    result = read_json(path)
    value = result.get(name)
    return value if isinstance(value, dict) and value.get("status") == "complete" else None


class FaceIdentityScorer:
    def __init__(self, model_dir: Path, reference_image: Path, sample_fps: float):
        from insightface.app import FaceAnalysis

        if not model_dir.is_dir():
            raise FileNotFoundError(f"antelopev2 model directory missing: {model_dir}")
        self.sample_fps = sample_fps
        model_root = model_dir.parent.parent
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.app = FaceAnalysis(
            name=model_dir.name,
            root=str(model_root),
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        image = cv2.imread(str(reference_image))
        if image is None:
            raise RuntimeError(f"failed to read reference image: {reference_image}")
        reference_faces = self.app.get(image)
        if not reference_faces:
            raise RuntimeError(f"no face detected in reference image: {reference_image}")
        reference_face = max(reference_faces, key=lambda face: float(np.prod(face.bbox[2:] - face.bbox[:2])))
        self.reference = np.asarray(reference_face.normed_embedding, dtype=np.float32)
        self.reference_path = reference_image

    def score_video(self, video_path: Path) -> dict[str, Any]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"failed to open video: {video_path}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if source_fps <= 0:
            capture.release()
            raise RuntimeError(f"invalid source FPS for {video_path}: {source_fps}")
        step = max(1, int(round(source_fps / self.sample_fps)))
        similarities: list[float] = []
        sampled = detected = multiple = 0
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                sampled += 1
                faces = self.app.get(frame)
                if faces:
                    detected += 1
                    multiple += int(len(faces) > 1)
                    face = max(faces, key=lambda item: float(np.prod(item.bbox[2:] - item.bbox[:2])))
                    similarities.append(cosine_similarity(self.reference, face.normed_embedding))
            frame_index += 1
        capture.release()
        return {
            "video": str(video_path),
            "source_fps": source_fps,
            "source_frames": frame_count,
            "sample_step_frames": step,
            "sampled_frames": sampled,
            "detected_frames": detected,
            "multiple_face_frames": multiple,
            "detection_coverage": detected / sampled if sampled else None,
            "cosine_similarity": distribution(similarities),
            "cosine_similarity_samples": similarities,
        }


class VoiceIdentityScorer:
    def __init__(
        self,
        model_dir: Path,
        references: dict[str, Path],
        cache_dir: Path,
        device: str,
        window_seconds: float,
        hop_seconds: float,
        minimum_seconds: float,
        batch_size: int,
    ):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.torch = torch
        self.device = torch.device(device)
        self.extractor = AutoFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = WavLMForXVector.from_pretrained(str(model_dir), local_files_only=True)
        self.model.eval().to(self.device)
        self.sample_rate = 16000
        self.window_samples = int(window_seconds * self.sample_rate)
        self.hop_samples = int(hop_seconds * self.sample_rate)
        self.minimum_samples = int(minimum_seconds * self.sample_rate)
        self.batch_size = batch_size
        self.reference_paths = references
        self.reference_centroids: dict[str, np.ndarray] = {}
        cache_dir.mkdir(parents=True, exist_ok=True)
        for profile, source in references.items():
            decoded = cache_dir / f"{profile}-16k.wav"
            decode_audio(source, decoded)
            samples = load_pcm16(decoded)
            windows = make_audio_windows(
                samples, self.window_samples, self.hop_samples, self.minimum_samples
            )
            embeddings = self.embed(windows)
            centroid = embeddings.mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            self.reference_centroids[profile] = centroid

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        if not windows:
            return np.empty((0, 0), dtype=np.float32)
        outputs: list[np.ndarray] = []
        for offset in range(0, len(windows), self.batch_size):
            batch_windows = windows[offset : offset + self.batch_size]
            inputs = self.extractor(
                batch_windows,
                sampling_rate=self.sample_rate,
                padding=True,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.inference_mode():
                embeddings = self.model(**inputs).embeddings
                embeddings = self.torch.nn.functional.normalize(embeddings, dim=-1)
            outputs.append(embeddings.float().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def score_audio(self, audio_path: Path, profile: str) -> dict[str, Any]:
        resolved_profile = profile if profile in self.reference_centroids else "default"
        samples = load_pcm16(audio_path)
        windows = make_audio_windows(
            samples, self.window_samples, self.hop_samples, self.minimum_samples
        )
        embeddings = self.embed(windows)
        reference = self.reference_centroids[resolved_profile]
        similarities = [cosine_similarity(reference, embedding) for embedding in embeddings]
        return {
            "audio": str(audio_path),
            "requested_voice_profile": profile,
            "reference_voice_profile": resolved_profile,
            "reference_audio": str(self.reference_paths[resolved_profile]),
            "duration_seconds": len(samples) / self.sample_rate,
            "windows": len(windows),
            "cosine_similarity": distribution(similarities),
            "cosine_similarity_samples": similarities,
        }


def decode_audio(source: Path, target: Path) -> None:
    if target.exists() and target.stat().st_size > 44:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
    )


def load_pcm16(path: Path) -> np.ndarray:
    from scipy.io import wavfile

    sample_rate, samples = wavfile.read(path)
    if sample_rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sample_rate}: {path}")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if np.issubdtype(samples.dtype, np.integer):
        scale = max(abs(np.iinfo(samples.dtype).min), np.iinfo(samples.dtype).max)
        samples = samples.astype(np.float32) / scale
    else:
        samples = samples.astype(np.float32)
    return samples


def make_audio_windows(
    samples: np.ndarray, window_samples: int, hop_samples: int, minimum_samples: int
) -> list[np.ndarray]:
    if samples.size < minimum_samples:
        return []
    starts = list(range(0, max(samples.size - window_samples + 1, 1), hop_samples))
    final_start = max(0, samples.size - window_samples)
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    windows: list[np.ndarray] = []
    for start in starts:
        window = samples[start : start + window_samples]
        if window.size < minimum_samples:
            continue
        if window.size < window_samples:
            window = np.pad(window, (0, window_samples - window.size))
        windows.append(window.astype(np.float32, copy=False))
    return windows


def evaluate_face_case(scorer: FaceIdentityScorer, segments: list[Path]) -> dict[str, Any]:
    turns = [scorer.score_video(path) | {"turn_id": turn_number(path)} for path in segments]
    values: list[float] = []
    sampled = detected = multiple = 0
    for turn in turns:
        sampled += int(turn["sampled_frames"])
        detected += int(turn["detected_frames"])
        multiple += int(turn["multiple_face_frames"])
        values.extend(float(value) for value in turn["cosine_similarity_samples"])
    return {
        "status": "complete",
        "primary_metric": "arcface_cosine_similarity",
        "arcface_cosine_similarity": distribution(values),
        "sampled_frames": sampled,
        "detected_frames": detected,
        "multiple_face_frames": multiple,
        "detection_coverage": detected / sampled if sampled else None,
        "turns": turns,
        "cosine_similarity_samples": values,
    }


def evaluate_voice_case(
    scorer: VoiceIdentityScorer, run_dir: Path, case_id: str, segments: list[Path]
) -> dict[str, Any]:
    result = read_json(run_dir / "cases" / case_id / "result.json")
    turn_metadata = {int(turn["turn_id"]): turn for turn in result.get("turns", [])}
    turns: list[dict[str, Any]] = []
    values: list[float] = []
    for segment in segments:
        turn_id = turn_number(segment)
        wav = run_dir / "offline_metrics/cases" / case_id / "wer/audio_16k" / f"turn-{turn_id:03d}.wav"
        if not wav.exists():
            raise FileNotFoundError(f"assistant audio missing: {wav}")
        profile = str(turn_metadata.get(turn_id, {}).get("tts_voice_profile") or "default")
        turn = scorer.score_audio(wav, profile) | {"turn_id": turn_id}
        turns.append(turn)
        values.extend(float(value) for value in turn["cosine_similarity_samples"])
    return {
        "status": "complete",
        "primary_metric": "wavlm_xvector_cosine_similarity",
        "wavlm_xvector_cosine_similarity": distribution(values),
        "windows": len(values),
        "turns": turns,
        "cosine_similarity_samples": values,
    }


def create_motion_manifest(run_dir: Path, selected_cases: list[str], output_dir: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for case_id in selected_cases:
        result = read_json(run_dir / "cases" / case_id / "result.json")
        turn_metadata = {int(turn["turn_id"]): turn for turn in result.get("turns", [])}
        for segment in segments_for_case(run_dir, case_id):
            turn_id = turn_number(segment)
            rows.append(
                {
                    "case_id": case_id,
                    "turn_id": turn_id,
                    "video": str(segment.resolve()),
                    "assistant_text": str(turn_metadata.get(turn_id, {}).get("assistant_text") or ""),
                }
            )
    manifest = output_dir / "motion_manifest.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(manifest)
    return manifest


def run_motion_worker(args: argparse.Namespace, selected_cases: list[str], output_dir: Path) -> None:
    manifest = create_motion_manifest(args.run_dir, selected_cases, output_dir)
    output = output_dir / "motion_turns.jsonl"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/run_videoreward_mq.py"),
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--checkpoint",
        str(args.videoreward_checkpoint),
        "--base-model",
        str(args.qwen_model),
        "--videoalign-root",
        str(args.videoalign_root),
        "--device",
        args.device,
        "--num-frames",
        str(args.motion_num_frames),
    ]
    if args.force:
        command.append("--force")
    # Run outside the FlashAV2AV repository root.  Otherwise the repository's
    # local ``datasets/`` package shadows Hugging Face ``datasets``, which the
    # official VideoAlign training/inference module imports.
    subprocess.run(command, check=True, cwd=args.videoalign_root)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def merge_motion_results(output_dir: Path, selected_cases: list[str]) -> None:
    rows = read_jsonl(output_dir / "motion_turns.jsonl")
    by_case: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in selected_cases}
    for row in rows:
        if row.get("status") == "complete" and row.get("case_id") in by_case:
            by_case[str(row["case_id"])].append(row)
    for case_id, turns in by_case.items():
        if not turns:
            continue
        path = output_dir / "cases" / case_id / "metrics.json"
        metrics = read_json(path) if path.exists() else {"case_id": case_id}
        normalized = [float(turn["mq_normalized"]) for turn in turns if finite(turn.get("mq_normalized"))]
        raw = [float(turn["mq_raw"]) for turn in turns if finite(turn.get("mq_raw"))]
        metrics["motion_naturalness"] = {
            "status": "complete",
            "primary_metric": "videoreward_mq_normalized",
            "videoreward_mq_normalized": distribution(normalized),
            "videoreward_mq_raw": distribution(raw),
            "videoreward_mq_normalized_samples": normalized,
            "videoreward_mq_raw_samples": raw,
            "turns": sorted(turns, key=lambda item: int(item["turn_id"])),
        }
        metrics["updated_at"] = utcish_now()
        write_json(path, metrics)


def collect_metric_values(
    output_dir: Path, selected_cases: list[str], section: str, field: str
) -> tuple[list[float], int]:
    values: list[float] = []
    complete_cases = 0
    for case_id in selected_cases:
        path = output_dir / "cases" / case_id / "metrics.json"
        if not path.exists():
            continue
        block = read_json(path).get(section, {})
        if block.get("status") != "complete":
            continue
        complete_cases += 1
        samples = block.get(field + "_samples")
        if not isinstance(samples, list):
            samples = block.get("cosine_similarity_samples")
        if isinstance(samples, list):
            values.extend(float(value) for value in samples if finite(value))
            continue
        score = block.get(field, {})
        if finite(score.get("mean")):
            values.extend([float(score["mean"])] * int(score.get("count", 1)))
    return values, complete_cases


def collect_section_total(
    output_dir: Path, selected_cases: list[str], section: str, field: str
) -> int:
    total = 0
    for case_id in selected_cases:
        path = output_dir / "cases" / case_id / "metrics.json"
        if not path.exists():
            continue
        block = read_json(path).get(section, {})
        if block.get("status") == "complete":
            total += int(block.get(field) or 0)
    return total


def collect_voice_profile_breakdown(
    output_dir: Path, selected_cases: list[str]
) -> dict[str, dict[str, Any]]:
    profiles: dict[str, list[float]] = {}
    for case_id in selected_cases:
        path = output_dir / "cases" / case_id / "metrics.json"
        if not path.exists():
            continue
        block = read_json(path).get("voice_id_consistency", {})
        if block.get("status") != "complete":
            continue
        for turn in block.get("turns", []):
            profile = str(turn.get("reference_voice_profile") or "default")
            profiles.setdefault(profile, []).extend(
                float(value)
                for value in turn.get("cosine_similarity_samples", [])
                if finite(value)
            )
    return {name: distribution(values) for name, values in sorted(profiles.items())}


def write_summary(args: argparse.Namespace, selected_cases: list[str], output_dir: Path) -> dict[str, Any]:
    face, face_cases = collect_metric_values(
        output_dir, selected_cases, "face_id_consistency", "arcface_cosine_similarity"
    )
    voice, voice_cases = collect_metric_values(
        output_dir, selected_cases, "voice_id_consistency", "wavlm_xvector_cosine_similarity"
    )
    motion_norm, motion_cases = collect_metric_values(
        output_dir, selected_cases, "motion_naturalness", "videoreward_mq_normalized"
    )
    motion_raw, _ = collect_metric_values(
        output_dir, selected_cases, "motion_naturalness", "videoreward_mq_raw"
    )
    face_sampled_frames = collect_section_total(
        output_dir, selected_cases, "face_id_consistency", "sampled_frames"
    )
    face_detected_frames = collect_section_total(
        output_dir, selected_cases, "face_id_consistency", "detected_frames"
    )
    summary = {
        "schema_version": 1,
        "generated_at": utcish_now(),
        "run_dir": str(args.run_dir.resolve()),
        "cases_requested": len(selected_cases),
        "case_range": [selected_cases[0], selected_cases[-1]] if selected_cases else [],
        "face_id_consistency": {
            "status": "complete" if face_cases == len(selected_cases) else "partial",
            "cases_scored": face_cases,
            "primary_metric": "arcface_cosine_similarity",
            "arcface_cosine_similarity": distribution(face),
            "sampled_frames": face_sampled_frames,
            "detected_frames": face_detected_frames,
            "detection_coverage": (
                face_detected_frames / face_sampled_frames if face_sampled_frames else None
            ),
            "model": "InsightFace antelopev2: SCRFD detector + ArcFace recognizer",
            "reference_image": str(args.avatar_reference.resolve()),
            "reference_sha256": file_sha256(args.avatar_reference),
            "sample_fps": args.face_sample_fps,
        },
        "voice_id_consistency": {
            "status": "complete" if voice_cases == len(selected_cases) else "partial",
            "cases_scored": voice_cases,
            "primary_metric": "wavlm_xvector_cosine_similarity",
            "wavlm_xvector_cosine_similarity": distribution(voice),
            "voice_profile_breakdown": collect_voice_profile_breakdown(
                output_dir, selected_cases
            ),
            "model": "microsoft/wavlm-base-plus-sv (WavLMForXVector)",
            "profile_references": {
                name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
                for name, path in args.voice_references.items()
            },
            "window_seconds": args.voice_window_seconds,
            "hop_seconds": args.voice_hop_seconds,
        },
        "motion_naturalness": {
            "status": "complete" if motion_cases == len(selected_cases) else "partial",
            "cases_scored": motion_cases,
            "primary_metric": "videoreward_mq_normalized",
            "videoreward_mq_normalized": distribution(motion_norm),
            "videoreward_mq_raw": distribution(motion_raw),
            "model": "KlingTeam/VideoReward Motion Quality (MQ) head",
            "num_uniform_frames_per_assistant_turn": args.motion_num_frames,
            "scope_note": "MQ covers stability, naturalness, smoothness, fusion, motion clarity, and amplitude.",
        },
        "motion_diversity": {
            "status": "deferred",
            "reason": "deliberately skipped to avoid multi-seed regeneration; user will select cases later",
        },
        "aggregation": (
            "Face is frame-weighted, voice is window-weighted, and motion is assistant-turn-weighted. "
            "Cosine similarities are not thresholded or remapped to percentages."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    rows: list[dict[str, Any]] = []
    for case_id in selected_cases:
        path = output_dir / "cases" / case_id / "metrics.json"
        metrics = read_json(path) if path.exists() else {}
        row: dict[str, Any] = {"case_id": case_id}
        for section, field, column in (
            ("face_id_consistency", "arcface_cosine_similarity", "face_id_consistency"),
            ("voice_id_consistency", "wavlm_xvector_cosine_similarity", "voice_id_consistency"),
            ("motion_naturalness", "videoreward_mq_normalized", "motion_naturalness"),
        ):
            block = metrics.get(section, {})
            row[column] = block.get(field, {}).get("mean")
            row[column + "_status"] = block.get("status", "missing")
        rows.append(row)
    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["case_id"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--cases", help="comma-separated IDs/ranges, e.g. F2F001-F2F010,F2F086")
    parser.add_argument("--metrics", type=parse_metrics, default=("face", "voice", "motion"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="rewrite protocol/summary/CSV from completed per-case files without loading models",
    )
    parser.add_argument("--avatar-reference", type=Path, default=DEFAULT_AVATAR)
    parser.add_argument("--antelope-model", type=Path, default=DEFAULT_ANTELOPE)
    parser.add_argument("--face-sample-fps", type=float, default=2.0)
    parser.add_argument("--wavlm-model", type=Path, default=DEFAULT_WAVLM)
    parser.add_argument("--default-voice", type=Path, default=DEFAULT_VOICE)
    parser.add_argument("--male-voice", type=Path, default=DEFAULT_MALE_VOICE)
    parser.add_argument("--female-voice", type=Path, default=DEFAULT_FEMALE_VOICE)
    parser.add_argument("--voice-window-seconds", type=float, default=3.0)
    parser.add_argument("--voice-hop-seconds", type=float, default=1.5)
    parser.add_argument("--voice-minimum-seconds", type=float, default=1.5)
    parser.add_argument("--voice-batch-size", type=int, default=8)
    parser.add_argument("--videoreward-checkpoint", type=Path, default=DEFAULT_VIDEOREWARD)
    parser.add_argument("--qwen-model", type=Path, default=DEFAULT_QWEN)
    parser.add_argument("--videoalign-root", type=Path, default=DEFAULT_VIDEOALIGN)
    parser.add_argument("--motion-num-frames", type=int, default=10)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.voice_references = {
        "default": args.default_voice.resolve(),
        "male": args.male_voice.resolve(),
        "female": args.female_voice.resolve(),
    }
    selected_cases = case_ids(args.run_dir, args.cases)
    if not selected_cases:
        parser.error("no cases selected")
    output_dir = args.run_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "protocol.json",
        {
            "schema_version": 1,
            "created_at": utcish_now(),
            "metrics": list(args.metrics),
            "cases": selected_cases,
            "face": {
                "model": "InsightFace antelopev2 (SCRFD + ArcFace)",
                "paper": "Identity-Preserving Image-to-Video Generation via Reward-Guided Optimization (IPRO)",
                "paper_url": "https://arxiv.org/abs/2510.14255",
                "implementation_url": "https://github.com/deepinsight/insightface",
                "reference": str(args.avatar_reference.resolve()),
                "sample_fps": args.face_sample_fps,
                "protocol": "IPRO FaceSim adapted from an identity image pool to FlashAV2AV's single avatar image",
            },
            "voice": {
                "model": "microsoft/wavlm-base-plus-sv",
                "model_url": "https://huggingface.co/microsoft/wavlm-base-plus-sv",
                "references": {name: str(path) for name, path in args.voice_references.items()},
                "window_seconds": args.voice_window_seconds,
                "hop_seconds": args.voice_hop_seconds,
                "minimum_seconds": args.voice_minimum_seconds,
            },
            "motion": {
                "model": "KlingTeam/VideoReward",
                "paper": "Improving Video Generation with Human Feedback",
                "paper_url": "https://arxiv.org/abs/2501.13918",
                "model_url": "https://huggingface.co/KlingTeam/VideoReward",
                "implementation_url": "https://github.com/KlingAIResearch/VideoAlign",
                "head": "MQ",
                "uniform_frames_per_assistant_turn": args.motion_num_frames,
                "fixed_evaluation_prompt": "A frontal portrait of a person speaking naturally to the camera.",
            },
            "motion_diversity": "deferred",
        },
    )

    if args.summary_only:
        summary = write_summary(args, selected_cases, output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    face_scorer = None
    voice_scorer = None
    if "face" in args.metrics:
        print(f"Loading ArcFace/SCRFD from {args.antelope_model}", flush=True)
        face_scorer = FaceIdentityScorer(
            args.antelope_model.resolve(), args.avatar_reference.resolve(), args.face_sample_fps
        )
    if "voice" in args.metrics:
        print(f"Loading WavLM speaker verifier from {args.wavlm_model}", flush=True)
        voice_scorer = VoiceIdentityScorer(
            args.wavlm_model.resolve(),
            args.voice_references,
            output_dir / "references",
            args.device,
            args.voice_window_seconds,
            args.voice_hop_seconds,
            args.voice_minimum_seconds,
            args.voice_batch_size,
        )

    for index, case_id in enumerate(selected_cases, 1):
        metrics_path = output_dir / "cases" / case_id / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.exists() else {"case_id": case_id}
        segments = segments_for_case(args.run_dir, case_id)
        try:
            if face_scorer is not None and (
                args.force or existing_metric(metrics_path, "face_id_consistency") is None
            ):
                metrics["face_id_consistency"] = evaluate_face_case(face_scorer, segments)
                metrics["updated_at"] = utcish_now()
                write_json(metrics_path, metrics)
            if voice_scorer is not None and (
                args.force or existing_metric(metrics_path, "voice_id_consistency") is None
            ):
                metrics["voice_id_consistency"] = evaluate_voice_case(
                    voice_scorer, args.run_dir, case_id, segments
                )
                metrics["updated_at"] = utcish_now()
                write_json(metrics_path, metrics)
            if face_scorer is not None or voice_scorer is not None:
                print(f"[{index}/{len(selected_cases)}] {case_id} face/voice complete", flush=True)
        except Exception as exc:
            metrics["error"] = {"type": type(exc).__name__, "message": str(exc), "at": utcish_now()}
            write_json(metrics_path, metrics)
            print(f"[{index}/{len(selected_cases)}] {case_id} ERROR: {exc}", file=sys.stderr, flush=True)

    if "motion" in args.metrics:
        run_motion_worker(args, selected_cases, output_dir)
        merge_motion_results(output_dir, selected_cases)
    summary = write_summary(args, selected_cases, output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
