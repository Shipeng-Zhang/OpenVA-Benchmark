#!/usr/bin/env python3
"""Offline assistant-speech WER, LSE-C/LSE-D, and VBench evaluation for F2F runs.

The online runner records one MP4 per case.  This script uses the media boundary
events to extract only assistant-speaking intervals before running audio/video metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import python_speech_features
import torch
from scipy.io import wavfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get("OPENVA_BENCHMARK_DATA_ROOT", str(PROJECT_ROOT / "external")))
DEFAULT_SYNCNET_ROOT = DEFAULT_DATA_ROOT / "eval_tools/syncnet_python"
DEFAULT_SYNCNET_MODEL = DEFAULT_SYNCNET_ROOT / "data/syncnet_v2.model"
DEFAULT_VBENCH_ROOT = DEFAULT_DATA_ROOT / "eval_tools/VBench"
DEFAULT_VBENCH_PYTHON = Path(sys.executable)
VBENCH_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
)
VBENCH_QUALITY_NORMALIZATION = {
    "subject_consistency": (0.1462, 1.0, 1.0),
    "background_consistency": (0.2615, 1.0, 1.0),
    "temporal_flickering": (0.6293, 1.0, 1.0),
    "motion_smoothness": (0.7060, 0.9975, 1.0),
    "dynamic_degree": (0.0, 1.0, 0.5),
    "aesthetic_quality": (0.0, 1.0, 1.0),
    "imaging_quality": (0.0, 1.0, 1.0),
}


@dataclass(frozen=True)
class MediaInterval:
    engine_turn_id: int
    logical_turn_id: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def json_load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def jsonl_load(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_characters(text: str) -> list[str]:
    return [character.lower() for character in text if character.isalnum()]


def normalized_words(text: str) -> list[str]:
    try:
        import jieba
    except ImportError as exc:
        raise RuntimeError("word WER requires jieba: pip install jieba==0.42.1") from exc
    cleaned = "".join(normalized_characters(text))
    return [token.strip().lower() for token in jieba.cut(cleaned) if token.strip()]


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, reference_token in enumerate(reference, 1):
        current = [row]
        for column, hypothesis_token in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_token != hypothesis_token),
                )
            )
        previous = current
    return previous[-1]


def score_generated_speech_wer(
    result: dict[str, Any], transcripts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score played assistant speech against the text submitted to TTS.

    Deliberately interrupted replies are retained for audit but excluded from the
    corpus score: their media contains only a prefix of ``assistant_text``.
    """

    result_turns = {
        int(turn["turn_id"]): turn
        for turn in result.get("turns", [])
        if turn.get("turn_id") is not None
    }
    turns = []
    char_errors = char_reference_units = 0
    word_errors = word_reference_units = 0
    excluded_interrupted = 0
    for transcript in transcripts:
        turn_id = int(transcript["logical_turn_id"])
        turn = result_turns.get(turn_id, {})
        reference_text = str(turn.get("assistant_text") or "")
        hypothesis_text = str(transcript.get("transcript") or "")
        eligible = bool(turn.get("response_completed")) and bool(reference_text.strip())
        if not eligible:
            excluded_interrupted += int(bool(turn.get("interrupted_by_next_turn")))
            turns.append(
                {
                    "turn_id": turn_id,
                    "reference": reference_text,
                    "hypothesis": hypothesis_text,
                    "included_in_aggregate": False,
                    "exclusion_reason": (
                        "assistant reply was deliberately interrupted; recorded audio is "
                        "only a prefix of the final generated text"
                    ),
                    **{key: value for key, value in transcript.items() if key != "transcript"},
                }
            )
            continue
        reference_chars = normalized_characters(reference_text)
        hypothesis_chars = normalized_characters(hypothesis_text)
        reference_words = normalized_words(reference_text)
        hypothesis_words = normalized_words(hypothesis_text)
        char_edits = edit_distance(reference_chars, hypothesis_chars)
        word_edits = edit_distance(reference_words, hypothesis_words)
        char_errors += char_edits
        char_reference_units += len(reference_chars)
        word_errors += word_edits
        word_reference_units += len(reference_words)
        turns.append(
            {
                "turn_id": turn_id,
                "reference": reference_text,
                "hypothesis": hypothesis_text,
                "included_in_aggregate": True,
                "character_error_rate": (
                    char_edits / len(reference_chars) if reference_chars else None
                ),
                "jieba_word_wer": word_edits / len(reference_words) if reference_words else None,
                "character_edits": char_edits,
                "character_reference_units": len(reference_chars),
                "word_edits": word_edits,
                "word_reference_units": len(reference_words),
                **{key: value for key, value in transcript.items() if key != "transcript"},
            }
        )
    return {
        "primary_metric": "jieba_word_wer",
        "jieba_word_wer": word_errors / word_reference_units if word_reference_units else None,
        "character_error_rate": char_errors / char_reference_units if char_reference_units else None,
        "character_edits": char_errors,
        "character_reference_units": char_reference_units,
        "word_edits": word_errors,
        "word_reference_units": word_reference_units,
        "scored_completed_turns": sum(bool(turn["included_in_aggregate"]) for turn in turns),
        "excluded_interrupted_turns": excluded_interrupted,
        "normalization": "keep Unicode letters/digits, remove spaces/punctuation, lowercase",
        "reference_definition": "assistant_text submitted to TTS",
        "hypothesis_definition": "independent offline ASR of played assistant audio",
        "turns": turns,
    }


class AssistantSpeechTranscriber:
    def __init__(self, model_name: str, device: str, hub: str, language: str):
        self.model_name = model_name
        self.device = device
        self.hub = hub
        self.language = language
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from funasr import AutoModel

            print(f"Loading offline WER ASR model {self.model_name} on {self.device}", flush=True)
            self._model = AutoModel(
                model=self.model_name,
                device=self.device,
                hub=self.hub,
                disable_update=True,
            )
        return self._model

    def transcribe(self, wav_path: Path) -> str:
        result = self._load().generate(
            input=str(wav_path),
            language=self.language,
            use_itn=True,
        )
        if not result:
            return ""
        # SenseVoice prefixes language/emotion/event tags separated by ``|>``.
        return str(result[0].get("text", "")).split("|>")[-1].strip()


# Reuse the heavyweight ASR model across cases in one evaluation run.  Without
# this cache each case reloads SenseVoiceSmall, which makes a 12-case WER pass
# unnecessarily take many minutes and can create transient GPU/CPU pressure.
_TRANSCRIBER_CACHE: dict[tuple[str, str, str, str], AssistantSpeechTranscriber] = {}


def transcribe_assistant_segments(
    segments: list[dict[str, Any]],
    output_dir: Path,
    model_name: str,
    device: str,
    hub: str,
    language: str,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio_16k"
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "transcripts.json"
    cache = json_load(cache_path) if cache_path.is_file() else {}
    cached_rows = {
        int(row["logical_turn_id"]): row
        for row in cache.get("turns", [])
        if row.get("logical_turn_id") is not None
    }
    key = (model_name, device, hub, language)
    transcriber = _TRANSCRIBER_CACHE.setdefault(
        key, AssistantSpeechTranscriber(model_name, device, hub, language)
    )
    rows = []
    for segment in segments:
        logical_turn_id = int(segment["logical_turn_id"])
        media_path = Path(segment["path"])
        media_sha256 = file_sha256(media_path)
        cached = cached_rows.get(logical_turn_id, {})
        if (
            cache.get("model") == model_name
            and cache.get("hub") == hub
            and cache.get("language") == language
            and cached.get("media_sha256") == media_sha256
        ):
            print(f"Reusing assistant ASR transcript for turn {logical_turn_id}", flush=True)
            rows.append(cached)
            continue
        wav_path = audio_dir / f"turn-{logical_turn_id:03d}.wav"
        run_checked(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(wav_path),
            ]
        )
        transcript = transcriber.transcribe(wav_path)
        row = {
            "logical_turn_id": logical_turn_id,
            "engine_turn_id": segment.get("engine_turn_id"),
            "media_sha256": media_sha256,
            "audio_path": str(wav_path.resolve()),
            "transcript": transcript,
        }
        rows.append(row)
        print(f"Assistant ASR turn {logical_turn_id}: {transcript}", flush=True)
    write_json(
        cache_path,
        {
            "model": model_name,
            "device": device,
            "hub": hub,
            "language": language,
            "turns": rows,
        },
    )
    return rows


def assistant_intervals(events: list[dict[str, Any]], result: dict[str, Any]) -> list[MediaInterval]:
    first_user_elapsed = min(
        (
            float(event["elapsed_ms"])
            for event in events
            if event.get("type") == "user_transcript"
        ),
        default=-math.inf,
    )
    boundaries: dict[int, tuple[float, float]] = {}
    for event in events:
        if float(event.get("elapsed_ms", -math.inf)) < first_user_elapsed:
            continue
        event_type = event.get("type")
        if event_type not in {"assistant_media_boundary", "assistant_media_ended"}:
            continue
        payload = event.get("payload", {})
        engine_turn_id = int(payload["turn_id"])
        media_time = float(payload["safe_media_time_s"])
        start, end = boundaries.get(engine_turn_id, (math.nan, math.nan))
        if event_type == "assistant_media_boundary":
            start = media_time
        else:
            end = media_time
        boundaries[engine_turn_id] = (start, end)

    logical_turns = [
        (int(turn["turn_id"]), str(turn["assistant_text"]))
        for turn in result.get("turns", [])
        if str(turn.get("assistant_text") or "").strip()
    ]
    completed = [
        (engine_turn_id, start, end)
        for engine_turn_id, (start, end) in sorted(boundaries.items())
        if math.isfinite(start) and math.isfinite(end) and end - start >= 0.24
    ]
    if len(completed) == len(logical_turns):
        return [
            MediaInterval(engine_turn_id, logical_turn_id, start, end)
            for (engine_turn_id, start, end), (logical_turn_id, _) in zip(
                completed, logical_turns
            )
        ]

    # Proactive-interaction cases can contain assistant replies that were not
    # triggered by a logical user turn.  Pair final assistant texts with media
    # intervals in playback order, then greedily select the intervals whose
    # text matches each recorded logical response.  This keeps the extra
    # proactive clip out of WER/LSE/VBench instead of shifting every later turn.
    assistant_texts = [
        str(event.get("payload", {}).get("text") or "")
        for event in events
        if float(event.get("elapsed_ms", -math.inf)) >= first_user_elapsed
        and event.get("type") == "assistant_text_final"
        and str(event.get("payload", {}).get("text") or "").strip()
    ]
    if len(assistant_texts) == len(completed):
        matched: list[MediaInterval] = []
        search_from = 0
        for logical_turn_id, logical_text in logical_turns:
            normalized_logical_text = normalized_characters(logical_text)
            for media_index in range(search_from, len(completed)):
                if normalized_characters(assistant_texts[media_index]) != normalized_logical_text:
                    continue
                engine_turn_id, start, end = completed[media_index]
                matched.append(
                    MediaInterval(engine_turn_id, logical_turn_id, start, end)
                )
                search_from = media_index + 1
                break
            else:
                break
        if len(matched) == len(logical_turns):
            return matched

    logical_turn_ids = [logical_turn_id for logical_turn_id, _ in logical_turns]
    if len(completed) != len(logical_turn_ids):
        raise ValueError(
            "assistant media interval count does not match logical response count: "
            f"{len(completed)} != {len(logical_turn_ids)}; "
            f"assistant_text_final count={len(assistant_texts)} and text alignment failed"
        )
    raise AssertionError("unreachable")


def run_checked(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def extract_segments(
    media_path: Path, intervals: list[MediaInterval], output_dir: Path
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    for interval in intervals:
        filename = f"turn-{interval.logical_turn_id:03d}.mp4"
        output_path = output_dir / filename
        run_checked(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{interval.start:.3f}",
                "-i",
                str(media_path),
                "-t",
                f"{interval.duration:.3f}",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-vf",
                "fps=25",
                "-af",
                "aresample=48000",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        segments.append(
            {
                "logical_turn_id": interval.logical_turn_id,
                "engine_turn_id": interval.engine_turn_id,
                "start_media_time_s": interval.start,
                "end_media_time_s": interval.end,
                "duration_s": interval.duration,
                "path": str(output_path.resolve()),
            }
        )
    return segments


def prepare_vbench_clips(
    segments: list[dict[str, Any]], output_dir: Path, maximum_duration: float = 2.0
) -> list[dict[str, Any]]:
    """Split long dialogue replies into fixed short-generation-style VBench clips."""
    if maximum_duration < 0.5:
        raise ValueError("VBench clip duration must be at least 0.5 seconds")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for segment in segments:
        duration = float(segment["duration_s"])
        clip_count = max(1, math.ceil(duration / maximum_duration))
        clip_duration = duration / clip_count
        source = Path(segment["path"])
        for clip_index in range(clip_count):
            clip_path = output_dir / (
                f"turn-{int(segment['logical_turn_id']):03d}-clip-{clip_index + 1:03d}.mp4"
            )
            start = clip_index * clip_duration
            run_checked(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{start:.6f}",
                    "-i",
                    str(source),
                    "-t",
                    f"{clip_duration:.6f}",
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    "fps=25",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip_path),
                ]
            )
            clips.append(
                {
                    "logical_turn_id": segment["logical_turn_id"],
                    "clip_index": clip_index + 1,
                    "duration_s": clip_duration,
                    "path": str(clip_path.resolve()),
                }
            )
    return clips


class SyncNetScorer:
    """Wav2Lip LSE scoring semantics using the current official SyncNet model."""

    def __init__(self, syncnet_root: Path, model_path: Path, device: str, batch_size: int = 20):
        model_source = syncnet_root / "SyncNetModel.py"
        if not model_source.is_file():
            raise FileNotFoundError(f"missing SyncNet source: {model_source}")
        spec = importlib.util.spec_from_file_location("flashav2av_syncnet_model", model_source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot import {model_source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.device = torch.device(device)
        self.model = module.S(num_layers_in_fc_layers=1024).to(self.device)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.batch_size = batch_size

    @staticmethod
    def _distances(lip: torch.Tensor, audio: torch.Tensor, vshift: int) -> torch.Tensor:
        window = vshift * 2 + 1
        padded_audio = torch.nn.functional.pad(audio, (0, 0, vshift, vshift))
        rows = []
        for index in range(len(lip)):
            rows.append(
                torch.nn.functional.pairwise_distance(
                    lip[[index], :].repeat(window, 1),
                    padded_audio[index : index + window, :],
                )
            )
        return torch.stack(rows, 1)

    def score(self, video_path: Path, vshift: int = 15) -> dict[str, Any]:
        capture = cv2.VideoCapture(str(video_path))
        images = []
        while True:
            ok, image = capture.read()
            if not ok:
                break
            images.append(cv2.resize(image, (224, 224)))
        capture.release()
        if len(images) < 6:
            raise ValueError(f"SyncNet needs at least 6 frames: {video_path}")

        with tempfile.TemporaryDirectory(prefix="flashav2av-syncnet-") as temporary:
            audio_path = Path(temporary) / "audio.wav"
            run_checked(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(video_path),
                    "-ac",
                    "1",
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    str(audio_path),
                ]
            )
            sample_rate, audio = wavfile.read(audio_path)

        mfcc = np.stack(
            [np.asarray(row) for row in zip(*python_speech_features.mfcc(audio, sample_rate))]
        )
        image_array = np.asarray(images, dtype=np.float32).transpose(3, 0, 1, 2)[None, ...]
        mfcc_array = mfcc.astype(np.float32)[None, None, ...]
        image_tensor = torch.from_numpy(image_array)
        audio_tensor = torch.from_numpy(mfcc_array)
        minimum_length = min(len(images), math.floor(len(audio) / 640))
        last_frame = minimum_length - 5
        if last_frame <= 0:
            raise ValueError(f"SyncNet interval is too short: {video_path}")

        lip_features = []
        audio_features = []
        with torch.inference_mode():
            for start in range(0, last_frame, self.batch_size):
                stop = min(last_frame, start + self.batch_size)
                lip_batch = torch.cat(
                    [image_tensor[:, :, frame : frame + 5, :, :] for frame in range(start, stop)],
                    0,
                ).to(self.device)
                audio_batch = torch.cat(
                    [audio_tensor[:, :, :, frame * 4 : frame * 4 + 20] for frame in range(start, stop)],
                    0,
                ).to(self.device)
                lip_features.append(self.model.forward_lip(lip_batch).cpu())
                audio_features.append(self.model.forward_aud(audio_batch).cpu())

        lip_feature = torch.cat(lip_features, 0)
        audio_feature = torch.cat(audio_features, 0)
        distances = self._distances(lip_feature, audio_feature, vshift)
        mean_distances = torch.mean(distances, 1)
        minimum_distance, minimum_index = torch.min(mean_distances, 0)
        confidence = torch.median(mean_distances) - minimum_distance
        return {
            "LSE-C": float(confidence),
            "LSE-D": float(minimum_distance),
            "av_offset_frames": int(vshift - int(minimum_index)),
            "window_count": int(last_frame),
            "frame_count": len(images),
            "audio_duration_s": len(audio) / sample_rate,
        }


def score_lse(
    segments: list[dict[str, Any]], syncnet_root: Path, model_path: Path, device: str
) -> dict[str, Any]:
    scorer = SyncNetScorer(syncnet_root, model_path, device)
    scored_segments = []
    for segment in segments:
        score = scorer.score(Path(segment["path"]))
        scored_segments.append({**segment, **score})
        print(
            f"LSE turn {segment['logical_turn_id']}: "
            f"C={score['LSE-C']:.4f} D={score['LSE-D']:.4f} "
            f"offset={score['av_offset_frames']}",
            flush=True,
        )
    return {
        "LSE-C": float(np.mean([item["LSE-C"] for item in scored_segments])),
        "LSE-D": float(np.mean([item["LSE-D"] for item in scored_segments])),
        "aggregation": "unweighted arithmetic mean over assistant-speaking turn clips",
        "syncnet_model": str(model_path.resolve()),
        "turns": scored_segments,
    }


def locate_vbench_result(output_dir: Path, run_name: str) -> Path:
    preferred = output_dir / f"{run_name}_eval_results.json"
    if preferred.is_file():
        return preferred
    candidates = sorted(output_dir.glob(f"{run_name}*.json"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"VBench produced no JSON for {run_name} in {output_dir}")
    return candidates[-1]


def official_vbench_quality_score(scores: dict[str, float]) -> dict[str, Any]:
    """Mirror VBench ``scripts/cal_final_score.py`` for its quality dimensions."""

    normalized: dict[str, float] = {}
    weighted: dict[str, float] = {}
    total_weight = 0.0
    for dimension, (minimum, maximum, weight) in VBENCH_QUALITY_NORMALIZATION.items():
        value = float(scores[dimension])
        normalized[dimension] = (value - minimum) / (maximum - minimum)
        weighted[dimension] = normalized[dimension] * weight
        total_weight += weight
    return {
        "score": sum(weighted.values()) / total_weight,
        "normalized_dimensions": normalized,
        "dimension_weights": {
            dimension: values[2]
            for dimension, values in VBENCH_QUALITY_NORMALIZATION.items()
        },
        "normalization_ranges": {
            dimension: {"min": values[0], "max": values[1]}
            for dimension, values in VBENCH_QUALITY_NORMALIZATION.items()
        },
        "formula_source": "VBench scripts/cal_final_score.py and scripts/constant.py",
    }


def score_vbench(
    segments_dir: Path,
    output_dir: Path,
    vbench_root: Path,
    vbench_python: Path,
    device: str,
    dimensions: Iterable[str],
) -> dict[str, Any]:
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(vbench_root) + os.pathsep + environment.get("PYTHONPATH", "")
    environment.setdefault(
        "VBENCH_CACHE_DIR", str(DEFAULT_DATA_ROOT / "eval_models/vbench")
    )
    input_manifest = [
        {"name": path.name, "sha256": file_sha256(path)}
        for path in sorted(segments_dir.glob("*.mp4"))
    ]
    if not input_manifest:
        raise FileNotFoundError(f"no VBench MP4 clips in {segments_dir}")
    input_fingerprint = hashlib.sha256(
        json.dumps(input_manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    all_results: dict[str, Any] = {}
    aggregate_scores: dict[str, float] = {}
    for dimension in dimensions:
        run_name = f"flashav2av_{dimension}"
        expected_raw_path = raw_dir / f"{run_name}_eval_results.json"
        cache_path = raw_dir / f"{run_name}_cache.json"
        cache = json_load(cache_path) if cache_path.is_file() else {}
        if (
            expected_raw_path.is_file()
            and cache.get("input_fingerprint") == input_fingerprint
            and cache.get("dimension") == dimension
        ):
            print(f"Reusing completed VBench dimension: {dimension}", flush=True)
            raw_path = expected_raw_path
        else:
            run_checked(
                [
                    str(vbench_python),
                    str(PROJECT_ROOT / "scripts/run_vbench_dimension.py"),
                    "--vbench-root",
                    str(vbench_root),
                    "--videos",
                    str(segments_dir),
                    "--output",
                    str(raw_dir),
                    "--name",
                    run_name,
                    "--dimension",
                    dimension,
                    "--device",
                    device,
                ],
                env=environment,
            )
            raw_path = locate_vbench_result(raw_dir, run_name)
            write_json(
                cache_path,
                {
                    "dimension": dimension,
                    "input_fingerprint": input_fingerprint,
                    "input_manifest": input_manifest,
                    "raw_result": str(raw_path.resolve()),
                },
            )
        raw = json_load(raw_path)
        dimension_value = raw.get(dimension)
        if not isinstance(dimension_value, list) or not dimension_value:
            raise ValueError(f"unexpected VBench result in {raw_path}: {dimension_value!r}")
        aggregate_scores[dimension] = float(dimension_value[0])
        all_results[dimension] = {
            "score": float(dimension_value[0]),
            "per_video": dimension_value[1] if len(dimension_value) > 1 else None,
            "raw_result": str(raw_path.resolve()),
        }
    quality = official_vbench_quality_score(aggregate_scores)
    return {
        "dimensions": all_results,
        "official_quality_score": quality,
        "official_total_score": None,
        "total_score_unavailable_reason": (
            "official Total Score also requires nine prompt-conditioned semantic dimensions; "
            "face-to-face reply clips do not use the VBench Prompt Suite"
        ),
        "mode": "custom_input",
        "official_custom_input_dimensions": list(dimensions),
        "input_fingerprint": input_fingerprint,
    }


def discover_cases(
    run_dir: Path, selected: set[str], include_terminal_results: bool = False
) -> list[Path]:
    cases_root = run_dir / "cases"
    candidates = sorted(path for path in cases_root.iterdir() if path.is_dir())
    if selected:
        candidates = [path for path in candidates if path.name in selected]
        missing = selected - {path.name for path in candidates}
        if missing:
            raise FileNotFoundError(f"case directories not found: {', '.join(sorted(missing))}")
    accepted_statuses = {"pass"}
    if include_terminal_results:
        accepted_statuses.update({"fail", "capability_fail", "unsupported"})
    complete = []
    for path in candidates:
        required = (path / "result.json", path / "events.jsonl", path / "media.mp4")
        if (
            all(item.is_file() for item in required)
            and json_load(path / "result.json").get("status") in accepted_statuses
        ):
            complete.append(path)
    if not complete:
        label = "terminal" if include_terminal_results else "passed"
        raise FileNotFoundError(f"no {label} cases with result/events/media under {cases_root}")
    return complete


def expand_case_tokens(tokens: Iterable[str]) -> set[str]:
    selected: list[str] = []
    for raw in tokens:
        for token in str(raw).split(","):
            token = token.strip().upper()
            if not token:
                continue
            if "-" in token:
                left, right = token.split("-", 1)
                start = int(left.replace("F2F", ""))
                end = int(right.replace("F2F", ""))
                if end < start:
                    start, end = end, start
                selected.extend(f"F2F{index:03d}" for index in range(start, end + 1))
            else:
                selected.append(token if token.startswith("F2F") else f"F2F{int(token):03d}")
    return set(selected)


def aggregate_case_metrics(case_metrics: list[dict[str, Any]], requested: set[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"case_count": len(case_metrics)}
    if "wer" in requested:
        char_edits = sum(item["wer"]["character_edits"] for item in case_metrics)
        char_units = sum(item["wer"]["character_reference_units"] for item in case_metrics)
        word_edits = sum(item["wer"]["word_edits"] for item in case_metrics)
        word_units = sum(item["wer"]["word_reference_units"] for item in case_metrics)
        summary["WER"] = {
            "jieba_word_wer": word_edits / word_units if word_units else None,
            "character_error_rate": char_edits / char_units if char_units else None,
            "character_edits": char_edits,
            "character_reference_units": char_units,
            "word_edits": word_edits,
            "word_reference_units": word_units,
            "scored_completed_turns": sum(
                item["wer"]["scored_completed_turns"] for item in case_metrics
            ),
            "excluded_interrupted_turns": sum(
                item["wer"]["excluded_interrupted_turns"] for item in case_metrics
            ),
            "scope": "played assistant speech vs assistant text submitted to TTS",
        }
    if "lse" in requested:
        summary["LSE-C"] = float(np.mean([item["lse"]["LSE-C"] for item in case_metrics]))
        summary["LSE-D"] = float(np.mean([item["lse"]["LSE-D"] for item in case_metrics]))
    if "vbench" in requested:
        dimensions = {}
        for dimension in VBENCH_DIMENSIONS:
            dimensions[dimension] = float(
                np.mean([item["vbench"]["dimensions"][dimension]["score"] for item in case_metrics])
            )
        summary["VBench"] = {
            "dimensions": dimensions,
            "official_quality_score": official_vbench_quality_score(dimensions),
            "official_total_score": None,
            "total_score_unavailable_reason": (
                "official Total Score also requires nine prompt-conditioned semantic dimensions; "
                "face-to-face reply clips do not use the VBench Prompt Suite"
            ),
        }
    return summary


def write_csv_summary(path: Path, metrics: list[dict[str, Any]]) -> None:
    fieldnames = [
        "case_id",
        "inference_status",
        "WER",
        "CER",
        "LSE-C",
        "LSE-D",
        *VBENCH_DIMENSIONS,
        "VBench_official_quality_score",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in metrics:
            row: dict[str, Any] = {
                "case_id": item["case_id"],
                "inference_status": item.get("inference_status"),
            }
            if "wer" in item:
                row["WER"] = item["wer"]["jieba_word_wer"]
                row["CER"] = item["wer"]["character_error_rate"]
            if "lse" in item:
                row["LSE-C"] = item["lse"]["LSE-C"]
                row["LSE-D"] = item["lse"]["LSE-D"]
            if "vbench" in item:
                for dimension in VBENCH_DIMENSIONS:
                    row[dimension] = item["vbench"]["dimensions"][dimension]["score"]
                row["VBench_official_quality_score"] = item["vbench"][
                    "official_quality_score"
                ]["score"]
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument(
        "--metrics",
        default="wer,lse,vbench",
        help="comma-separated subset of wer,lse,vbench",
    )
    parser.add_argument("--syncnet-root", type=Path, default=DEFAULT_SYNCNET_ROOT)
    parser.add_argument("--syncnet-model", type=Path, default=DEFAULT_SYNCNET_MODEL)
    parser.add_argument("--vbench-root", type=Path, default=DEFAULT_VBENCH_ROOT)
    parser.add_argument("--vbench-python", type=Path, default=DEFAULT_VBENCH_PYTHON)
    parser.add_argument("--wer-asr-model", default="iic/SenseVoiceSmall")
    parser.add_argument("--wer-asr-device", default="cpu")
    parser.add_argument("--wer-asr-hub", default="ms")
    parser.add_argument("--wer-asr-language", default="zh")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vbench-clip-seconds", type=float, default=2.0)
    parser.add_argument("--reuse-segments", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse complete per-case metrics.json files and continue at the first unfinished case",
    )
    parser.add_argument(
        "--include-terminal-results",
        action="store_true",
        help=(
            "also score media-complete fail/capability_fail/unsupported cases; "
            "their inference status remains visible in the metric output"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = (args.output or run_dir / "offline_metrics").resolve()
    requested = {item.strip().lower() for item in args.metrics.split(",") if item.strip()}
    unknown = requested - {"wer", "lse", "vbench"}
    if unknown:
        raise ValueError(f"unknown metrics: {', '.join(sorted(unknown))}")
    if not requested:
        raise ValueError("at least one metric is required")
    if "lse" in requested and not args.syncnet_model.is_file():
        raise FileNotFoundError(f"missing SyncNet model: {args.syncnet_model}")
    if "vbench" in requested and not args.vbench_python.is_file():
        raise FileNotFoundError(f"missing VBench Python: {args.vbench_python}")

    output_dir.mkdir(parents=True, exist_ok=True)
    case_dirs = discover_cases(
        run_dir, expand_case_tokens(args.case_id), args.include_terminal_results
    )
    case_metrics = []
    for index, case_dir in enumerate(case_dirs, 1):
        case_id = case_dir.name
        metrics_path = output_dir / "cases" / case_id / "metrics.json"
        if args.resume and metrics_path.is_file():
            cached_item = json_load(metrics_path)
            required_sections = {
                "wer": "wer",
                "lse": "lse",
                "vbench": "vbench",
            }
            if (
                cached_item.get("case_id") == case_id
                and all(required_sections[name] in cached_item for name in requested)
            ):
                print(
                    f"[{index}/{len(case_dirs)}] reusing completed metrics for {case_id}",
                    flush=True,
                )
                case_metrics.append(cached_item)
                continue
        print(f"[{index}/{len(case_dirs)}] evaluating {case_id}", flush=True)
        result = json_load(case_dir / "result.json")
        events = jsonl_load(case_dir / "events.jsonl")
        item: dict[str, Any] = {
            "case_id": case_id,
            "inference_status": result.get("status"),
        }
        if requested & {"wer", "lse", "vbench"}:
            intervals = assistant_intervals(events, result)
            segments_dir = output_dir / "cases" / case_id / "segments"
            existing_segments = sorted(segments_dir.glob("turn-*.mp4"))
            if args.reuse_segments and len(existing_segments) == len(intervals):
                segments = [
                    {
                        "logical_turn_id": interval.logical_turn_id,
                        "engine_turn_id": interval.engine_turn_id,
                        "start_media_time_s": interval.start,
                        "end_media_time_s": interval.end,
                        "duration_s": interval.duration,
                        "path": str(path.resolve()),
                    }
                    for interval, path in zip(intervals, existing_segments)
                ]
            else:
                if segments_dir.exists():
                    shutil.rmtree(segments_dir)
                segments = extract_segments(case_dir / "media.mp4", intervals, segments_dir)
            item["media_segments"] = segments

        if "wer" in requested:
            transcripts = transcribe_assistant_segments(
                item["media_segments"],
                output_dir / "cases" / case_id / "wer",
                args.wer_asr_model,
                args.wer_asr_device,
                args.wer_asr_hub,
                args.wer_asr_language,
            )
            item["wer"] = score_generated_speech_wer(result, transcripts)
            item["wer"]["asr_model"] = args.wer_asr_model
            item["wer"]["asr_device"] = args.wer_asr_device

        if "lse" in requested:
            item["lse"] = score_lse(
                item["media_segments"], args.syncnet_root, args.syncnet_model, args.device
            )
        if "vbench" in requested:
            vbench_clips_dir = output_dir / "cases" / case_id / "vbench_clips"
            vbench_clips = prepare_vbench_clips(
                item["media_segments"], vbench_clips_dir, args.vbench_clip_seconds
            )
            item["vbench"] = score_vbench(
                vbench_clips_dir,
                output_dir / "cases" / case_id / "vbench",
                args.vbench_root,
                args.vbench_python,
                args.device,
                VBENCH_DIMENSIONS,
            )
            item["vbench"]["input_clips"] = vbench_clips
            item["vbench"]["long_reply_preprocessing"] = (
                f"equal-duration clips no longer than {args.vbench_clip_seconds:g}s at 25 FPS"
            )
        write_json(metrics_path, item)
        case_metrics.append(item)

    summary = {
        "evaluator": "evaluate_f2f_metrics.py",
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_run": str(run_dir),
        "requested_metrics": sorted(requested),
        "include_terminal_results": args.include_terminal_results,
        "case_ids": [item["case_id"] for item in case_metrics],
        "aggregate": aggregate_case_metrics(case_metrics, requested),
        "metric_protocol": {
            "WER": (
                "assistant text submitted to TTS vs independent offline ASR of played "
                "assistant audio; primary is jieba-tokenized WER; interrupted replies excluded"
            ),
            "LSE": "Wav2Lip SyncNet-v2 LSE-C/LSE-D over assistant-speaking clips only",
            "VBench": (
                "official seven-dimension VBench Quality Score normalization and weights "
                "over assistant-speaking clips; Total Score unavailable without prompt-suite semantics"
            ),
        },
    }
    write_json(output_dir / "summary.json", summary)
    write_csv_summary(output_dir / "metrics.csv", case_metrics)
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote {output_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
