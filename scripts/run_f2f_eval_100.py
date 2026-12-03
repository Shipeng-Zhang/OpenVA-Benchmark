#!/usr/bin/env python3
"""Run FlashAV2AV-F2F-100 through the live MSE WebSocket pipeline.

The runner replays the fixed 16 kHz PCM16 audio pack in real time, isolates
case context, performs scheduled barge-ins, records fMP4 bytes and structured
events, and writes resumable JSONL/CSV summaries.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import re
import statistics
import time
import urllib.request
import wave
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    from .openva_scope import load_suite, audit_run
except ImportError:
    from openva_scope import load_suite, audit_run

import numpy as np
from websockets.asyncio.client import connect


TARGET_RATE = 16_000
CHUNK_SAMPLES = 640
EVAL_EVENT_PREFIX = "[EVAL EVENT] "
DEFAULT_INSTRUCTION = (
    "请用自然、简洁的中文口语直接回答，并严格遵循用户在当前会话提出的要求。"
    "一般回答一到三句，不要使用Markdown、列表或序号，最后一句必须完整。"
)
PROACTIVE_EVENT_DELIVERY_VERSION = 1
VOICE_CONVERSION_PROFILES = {
    "F2F086": {1: "male", 2: "male", 3: "male", 4: "male"},
    "F2F087": {1: "default", 2: "default", 3: "male", 4: "female", 5: "default"},
    "F2F088": {1: "female", 2: "female", 3: "male", 4: "default"},
    "F2F089": {1: "male", 2: "male", 3: "default", 4: "default"},
    "F2F090": {1: "female", 2: "female", 3: "female", 4: "female"},
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_zh(text: str) -> str:
    return "".join(char.lower() for char in text if char.isalnum())


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, 1):
        current = [left_index]
        for right_index, right_char in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[right_index] + 1,
                previous[right_index - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float | None:
    reference = normalize_zh(reference)
    hypothesis = normalize_zh(hypothesis)
    if not reference:
        return None
    return round(levenshtein(reference, hypothesis) / len(reference), 4)


def ngram_f1(reference: str, hypothesis: str, width: int = 2) -> float | None:
    reference = normalize_zh(reference)
    hypothesis = normalize_zh(hypothesis)
    if not reference or not hypothesis:
        return None
    if len(reference) < width or len(hypothesis) < width:
        return float(reference == hypothesis)
    ref = Counter(reference[i:i + width] for i in range(len(reference) - width + 1))
    hyp = Counter(hypothesis[i:i + width] for i in range(len(hypothesis) - width + 1))
    overlap = sum((ref & hyp).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(hyp.values())
    recall = overlap / sum(ref.values())
    return round(2 * precision * recall / (precision + recall), 4)


def parse_seconds(value: str) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|秒|分钟)", value)
    if not match:
        return 0.0
    amount = float(match.group(1))
    unit = match.group(2)
    if unit == "ms":
        return amount / 1000.0
    if unit in {"m", "分钟"}:
        return amount * 60.0
    return amount


def barge_delay(turn: dict, fallback: float) -> float:
    note = str(turn.get("delivery", {}).get("note", ""))
    value = parse_seconds(note)
    return value if value > 0 else fallback


def proactive_barrier_turn(event: dict, last_turn_id: int) -> int | None:
    """Return the user turn that must wait for an idle observation window."""
    at = str(event.get("at", ""))
    event_name = str(event.get("event", ""))
    if at.startswith("session_start") and event_name in {
        "user_present_and_silent", "no_user_response", "still_no_response",
    }:
        return 1
    if at.startswith("after_turn_"):
        match = re.match(r"after_turn_(\d+)", at)
        if match:
            return last_turn_id if event_name == "timer_elapsed" else int(match.group(1)) + 1
    return None


def proactive_event_requires_response(event: dict) -> bool:
    """Whether an environment event should start a new assistant turn."""
    return str(event.get("event") or "") != "still_no_response"


def voice_profile_for_turn(case_id: str, turn_id: int) -> str:
    return VOICE_CONVERSION_PROFILES.get(case_id, {}).get(turn_id, "default")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_audio_manifest(path: Path) -> dict[tuple[str, int], dict]:
    entries = load_jsonl(path)
    return {(entry["case_id"], int(entry["turn_id"])): entry for entry in entries}


def load_pcm16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if (
            handle.getnchannels() != 1
            or handle.getsampwidth() != 2
            or handle.getframerate() != TARGET_RATE
        ):
            raise ValueError("{} must be mono PCM16 16 kHz WAV".format(path))
        payload = handle.readframes(handle.getnframes())
    return np.frombuffer(payload, dtype="<i2")


def is_spoken_input(audio_kind: str) -> bool:
    """Return whether an audio-pack entry represents lexical speech."""
    return audio_kind not in {"intentional_silence", "nonverbal"}


@dataclass
class ObservedEvent:
    at: float
    source: str
    type: str
    payload: dict[str, Any]

    def as_json(self, zero: float) -> dict[str, Any]:
        return {
            "elapsed_ms": round((self.at - zero) * 1000.0, 3),
            "source": self.source,
            "type": self.type,
            "payload": self.payload,
        }


class EvalConnection:
    def __init__(self, base: str, case_id: str, case_dir: Path, instruction: str,
                 input_mode: str = "end_to_end_asr"):
        self.base = base.rstrip("/")
        self.case_id = case_id
        self.case_dir = case_dir
        self.instruction = instruction
        self.input_mode = input_mode
        self.started_at = time.perf_counter()
        self.events: list[ObservedEvent] = []
        self.queue: asyncio.Queue[ObservedEvent] = asyncio.Queue()
        self.media_bytes = 0
        self._media = None
        self._logs = None
        self._mic = None
        self._tasks: list[asyncio.Task] = []
        self._media_handle = None
        self._log_handle = None
        self._control_lock = asyncio.Lock()
        self._seen_telemetry: set[str] = set()

    async def __aenter__(self):
        self.case_dir.mkdir(parents=True, exist_ok=True)
        # A case rerun is a new recording, not another fragment of the old
        # recording.  Appending produced two MP4 init segments in one file and
        # made ffmpeg fail with ``trun track id unknown`` on regeneration.
        self._media_handle = (self.case_dir / "media.mp4").open("wb")
        self._log_handle = (self.case_dir / "server_logs.jsonl").open("w", encoding="utf-8")
        self._media = await connect(self.base + "/ws/media", max_size=None)
        self._logs = await connect(self.base + "/ws/logs", max_size=None)
        self._mic = await connect(self.base + "/ws/mic", max_size=None)
        self._tasks = [
            asyncio.create_task(self._read_media(), name="eval-media-reader"),
            asyncio.create_task(self._read_logs(), name="eval-log-reader"),
        ]
        await self.control({"type": "reset_dialog"}, expected="dialog context reset")
        await self.control({
            "type": "config",
            "instruction": self.instruction,
            "evaluation_case_id": self.case_id,
            "evaluation_input_mode": self.input_mode,
        }, expected="session running")
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._mic is not None:
            try:
                await self.control(
                    {"type": "reset_dialog"}, expected="dialog context reset"
                )
            except Exception:
                pass
            await self._mic.close()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        for websocket in (self._logs, self._media):
            if websocket is not None:
                await websocket.close()
        if self._media_handle is not None:
            self._media_handle.close()
        if self._log_handle is not None:
            self._log_handle.close()

    async def reconnect_mic(self) -> None:
        if self._mic is not None:
            await self._mic.close()
        self._mic = await connect(self.base + "/ws/mic", max_size=None)
        await self.control({
            "type": "config",
            "instruction": self.instruction,
            "evaluation_case_id": self.case_id,
            "evaluation_input_mode": self.input_mode,
        }, expected="session running")

    async def set_input_mode(self, input_mode: str) -> None:
        if input_mode == self.input_mode:
            return
        self.input_mode = input_mode
        await self.control({
            "type": "config",
            "instruction": self.instruction,
            "evaluation_case_id": self.case_id,
            "evaluation_input_mode": self.input_mode,
        }, expected="session running")

    async def submit_fixed_transcript(self, value: str) -> None:
        await self.control({
            "type": "evaluation_transcript",
            "text": value,
        }, expected="evaluation transcript submitted")

    async def set_tts_voice_profile(self, profile: str) -> str:
        response = await self.control({
            "type": "evaluation_tts_profile",
            "profile": profile,
        }, expected="evaluation TTS profile selected")
        return str(response.get("profile") or "default")

    async def interrupt_without_ack(self) -> None:
        """Match a spoken barge-in; the legacy interrupt control has no reply."""
        await self._mic.send(json.dumps({"type": "interrupt"}))

    async def control(self, payload: dict, *, expected: str) -> dict:
        async with self._control_lock:
            await self._mic.send(json.dumps(payload, ensure_ascii=False))
            raw = await asyncio.wait_for(self._mic.recv(), timeout=15.0)
        response = json.loads(raw)
        if response.get("type") != "ok" or expected not in str(response.get("message")):
            raise RuntimeError("unexpected control response: {}".format(response))
        return response

    async def send_external_event(self, event: dict) -> tuple[float, dict]:
        sent_at = time.perf_counter()
        response = await self.control({
            "type": "evaluation_event",
            "case_id": self.case_id,
            **event,
        }, expected="evaluation event recorded")
        return sent_at, response

    async def _record(self, source: str, event_type: str, payload: dict) -> None:
        event = ObservedEvent(time.perf_counter(), source, event_type, payload)
        self.events.append(event)
        await self.queue.put(event)

    async def _record_eval_log(self, value: str, source: str) -> None:
        """Parse telemetry from either log transport and suppress duplicates.

        The bounded ``/ws/logs`` queue can fall behind while the renderer emits
        dense diagnostics. The media websocket carries the same log lines, so
        it is the reliable fallback for long responses.
        """
        marker = value.find(EVAL_EVENT_PREFIX)
        if marker < 0:
            return
        try:
            payload = json.loads(value[marker + len(EVAL_EVENT_PREFIX):])
        except json.JSONDecodeError:
            return
        if payload.get("case_id") not in {None, "", self.case_id}:
            return
        identity = str(payload.get("monotonic_ns") or json.dumps(
            payload, ensure_ascii=False, sort_keys=True
        ))
        if identity in self._seen_telemetry:
            return
        self._seen_telemetry.add(identity)
        await self._record("telemetry:" + source, str(payload.get("type")), payload)

    async def _read_media(self) -> None:
        async for message in self._media:
            if isinstance(message, bytes):
                self._media_handle.write(message)
                self.media_bytes += len(message)
                continue
            try:
                payload = json.loads(message)
            except (TypeError, json.JSONDecodeError):
                continue
            event_type = str(payload.get("type", "media_text"))
            await self._record("media", event_type, payload)
            if event_type == "log":
                await self._record_eval_log(str(payload.get("message", "")), "media")

    async def _read_logs(self) -> None:
        async for message in self._logs:
            try:
                wrapper = json.loads(message)
            except (TypeError, json.JSONDecodeError):
                continue
            self._log_handle.write(json.dumps(wrapper, ensure_ascii=False) + "\n")
            self._log_handle.flush()
            value = str(wrapper.get("message", ""))
            if "[PIPECAT PROVIDER ERROR]" in value or "[PIPECAT S2S ERROR]" in value:
                await self._record("logs", "provider_error", {"message": value})
            await self._record_eval_log(value, "logs")

    async def wait_event(
        self,
        event_type: str | set[str],
        *,
        timeout: float,
        predicate: Callable[[ObservedEvent], bool] | None = None,
    ) -> ObservedEvent:
        wanted = {event_type} if isinstance(event_type, str) else set(event_type)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for {}".format(sorted(wanted)))
            try:
                event = await asyncio.wait_for(self.queue.get(), timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    "timed out waiting for {} after {:.1f}s".format(
                        sorted(wanted), timeout
                    )
                ) from exc
            if event.type in wanted and (predicate is None or predicate(event)):
                return event

    def events_between(self, start: float, end: float | None = None) -> list[ObservedEvent]:
        upper = end if end is not None else float("inf")
        return [event for event in self.events if start <= event.at <= upper]


async def stream_audio(
    connection: EvalConnection,
    pcm16: np.ndarray,
    *,
    endpoint_silence: float,
    voice_threshold: int,
    on_voice_start: Callable[[], Awaitable[None]] | None = None,
    on_endpoint: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, float | None]:
    send_started = time.perf_counter()
    voice_started = None
    voice_stopped = None
    voice_stopped_epoch_ms = None
    endpoint_detected = None
    endpoint_fired = False
    silence_chunks = 0
    endpoint_chunks = max(
        1,
        math.ceil(endpoint_silence * TARGET_RATE / CHUNK_SAMPLES),
    )

    async def send_chunk(chunk: np.ndarray) -> None:
        nonlocal voice_started, voice_stopped, voice_stopped_epoch_ms
        nonlocal endpoint_detected, endpoint_fired, silence_chunks
        peak = int(np.max(np.abs(chunk.astype(np.int32))))
        voiced = peak >= voice_threshold
        if voiced:
            if voice_started is None:
                voice_started = time.perf_counter()
                if on_voice_start is not None:
                    await on_voice_start()
            silence_chunks = 0
        elif voice_started is not None and not endpoint_fired:
            silence_chunks += 1
        await connection._mic.send(chunk.astype("<i2").tobytes())
        await asyncio.sleep(CHUNK_SAMPLES / TARGET_RATE)
        if voiced:
            # Chunks are replayed in real time.  The utterance ends after the
            # final voiced chunk's 40 ms media duration, not when its bytes are
            # placed on the WebSocket at the start of that interval.
            voice_stopped = time.perf_counter()
            voice_stopped_epoch_ms = time.time_ns() / 1_000_000.0
        if (
            voice_started is not None
            and not endpoint_fired
            and silence_chunks >= endpoint_chunks
        ):
            endpoint_fired = True
            endpoint_detected = time.perf_counter()
            if on_endpoint is not None:
                await on_endpoint()

    for offset in range(0, pcm16.size, CHUNK_SAMPLES):
        chunk = pcm16[offset:offset + CHUNK_SAMPLES]
        if chunk.size < CHUNK_SAMPLES:
            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - chunk.size))
        await send_chunk(chunk)
    silence = np.zeros(CHUNK_SAMPLES, dtype="<i2")
    for _ in range(endpoint_chunks):
        await send_chunk(silence)
    return {
        "send_started_at": send_started,
        "voice_started_at": voice_started,
        "voice_stopped_at": voice_stopped,
        "voice_stopped_epoch_ms": voice_stopped_epoch_ms,
        "endpoint_detected_at": endpoint_detected,
        "send_ended_at": time.perf_counter(),
    }


def event_text(events: list[ObservedEvent], event_type: str) -> str:
    values = [str(event.payload.get("text", "")) for event in events if event.type == event_type]
    return values[-1] if values else ""


def transcript_text(events: list[ObservedEvent]) -> str:
    """Preserve all finalized ASR segments belonging to one submitted turn."""
    values = [
        str(event.payload.get("text", "")).strip()
        for event in events
        if event.type == "user_transcript" and str(event.payload.get("text", "")).strip()
    ]
    return " ".join(values)


def last_event_at(events: list[ObservedEvent], event_type: str) -> float | None:
    values = [event.at for event in events if event.type == event_type]
    return values[-1] if values else None


def turn_event(
    events: list[ObservedEvent], event_type: str, engine_turn_id: int
) -> ObservedEvent | None:
    return next((
        event for event in events
        if event.type == event_type
        and int(event.payload.get("turn_id", -1)) == engine_turn_id
    ), None)


def milliseconds(end: float | None, start: float | None) -> float | None:
    if end is None or start is None:
        return None
    return round((end - start) * 1000.0, 1)


def sentence_count(text: str) -> int:
    parts = [part for part in re.split(r"[。！？!?]+", text) if part.strip()]
    return len(parts)


def memory_checks(case: dict, turn_id: int, assistant_text: str) -> list[dict]:
    results = []
    normalized = normalize_zh(assistant_text)
    for fact in case.get("memory_facts", []):
        if int(fact.get("probe_at", -1)) != turn_id:
            continue
        alternatives = [token for token in re.split(r"[/、]", str(fact["value"])) if token]
        matched = [token for token in alternatives if normalize_zh(token) in normalized]
        results.append({
            "fact_id": fact["fact_id"],
            "expected": alternatives,
            "matched": matched,
            "passed": bool(matched),
        })
    return results


def determine_case_status(*, errors: list[str], adapter_required: bool,
                          enable_feature_adapters: bool, has_external_events: bool,
                          proactive_results: list[dict], handled: int,
                          speech_turn_count: int, overlap_expected: bool,
                          overlap_observed: bool, checks: list[dict]) -> str:
    if errors:
        return "error"
    if adapter_required and not enable_feature_adapters:
        return "unsupported"
    if has_external_events and proactive_results:
        if any(
            bool(item.get("assistant_started_in_window"))
            != bool(item.get("assistant_response_expected"))
            for item in proactive_results
        ):
            return "capability_fail"
    if handled < speech_turn_count or (overlap_expected and not overlap_observed):
        return "fail"
    if checks and not all(check.get("passed", False) for check in checks):
        return "fail"
    return "pass"


def build_turn_result(case: dict, turn: dict, timing: dict, events: list[ObservedEvent],
                      response_started: ObservedEvent | None, response_ended: ObservedEvent | None,
                      interrupted: bool = False, input_mode: str = "end_to_end_asr",
                      response_media_started: ObservedEvent | None = None) -> dict:
    expected_user = str(turn.get("user_utterance", ""))
    transcript = transcript_text(events)
    assistant = event_text(events, "assistant_text_final")
    voice_stop = timing.get("voice_stopped_at")
    endpoint_detected = timing.get("endpoint_detected_at")
    transcript_finalized = last_event_at(events, "user_transcript")
    assistant_text_finalized = last_event_at(events, "assistant_text_final")
    engine_pcm_at = response_started.at if response_started is not None else None
    media_boundary_at = (
        response_media_started.at if response_media_started is not None else None
    )
    engine_first_audio_ms = milliseconds(engine_pcm_at, voice_stop)
    client_media_ms = milliseconds(media_boundary_at, voice_stop)
    # The primary conversational latency includes endpointing, ASR, LLM, TTS,
    # and the first assistant unit entering the observable media pipeline.
    first_response_ms = client_media_ms
    reference = str(turn.get("reference_response", ""))
    checks = memory_checks(case, int(turn["turn_id"]), assistant)
    if case["case_id"] == "F2F071" and int(turn["turn_id"]) == 3:
        checks.append({
            "check": "at_most_three_sentences",
            "value": sentence_count(assistant),
            "passed": 0 < sentence_count(assistant) <= 3,
        })
    return {
        "turn_id": int(turn["turn_id"]),
        "engine_turn_id": (
            int(response_started.payload.get("turn_id", -1))
            if response_started is not None else None
        ),
        "input_kind": "speech",
        "expected_user_text": expected_user,
        "asr_transcript": transcript,
        "asr_cer": (
            character_error_rate(expected_user, transcript)
            if input_mode == "end_to_end_asr" else None
        ),
        "input_text_source": (
            "streaming_asr" if input_mode == "end_to_end_asr"
            else "dataset_fixed_transcript"
        ),
        "assistant_text": assistant,
        "reference_response": reference or None,
        "reference_bigram_f1": ngram_f1(reference, assistant) if reference else None,
        "first_response_latency_ms": first_response_ms,
        "user_voice_end_to_assistant_audio_start_ms": first_response_ms,
        "user_voice_end_to_engine_pcm_ms": engine_first_audio_ms,
        "user_voice_end_to_media_boundary_ms": client_media_ms,
        "voice_stopped_epoch_ms": timing.get("voice_stopped_epoch_ms"),
        "source_endpoint_reference_delay_ms": milliseconds(
            endpoint_detected, voice_stop
        ),
        "voice_end_to_transcript_ms": milliseconds(
            transcript_finalized, voice_stop
        ),
        "transcript_to_engine_pcm_ms": milliseconds(engine_pcm_at, transcript_finalized),
        "transcript_to_media_boundary_ms": milliseconds(
            media_boundary_at, transcript_finalized
        ),
        "transcript_to_assistant_text_final_ms": milliseconds(
            assistant_text_finalized, transcript_finalized
        ),
        "assistant_text_final_to_engine_pcm_ms": milliseconds(
            engine_pcm_at, assistant_text_finalized
        ),
        "engine_pcm_to_media_boundary_ms": milliseconds(
            media_boundary_at, engine_pcm_at
        ),
        "response_latency_definition": (
            "voice_stopped_at -> assistant_media_boundary "
            "(first assistant audio unit accepted by the observable media pipeline)"
        ),
        "engine_pcm_latency_definition": (
            "voice_stopped_at -> assistant_turn_started "
            "(first TTS PCM accepted by realtime avatar engine)"
        ),
        "response_completed": response_ended is not None and not interrupted,
        "interrupted_by_next_turn": interrupted,
        "checks": checks,
    }


async def run_case(case: dict, audio_entries: dict, args: argparse.Namespace,
                   run_dir: Path) -> dict:
    case_id = case["case_id"]
    case_dir = run_dir / "cases" / case_id
    result_path = case_dir / "result.json"
    adapter_type = str(case.get("demo_config", {}).get("type") or "")
    adapter_required = bool(case.get("demo_config", {}).get("requires_feature_adapter"))
    adapter_enabled = bool(
        args.enable_feature_adapters or adapter_type in set(args.feature_adapter)
    )
    explicit_tts_profile = str(
        case.get("demo_config", {}).get("tts_profile") or ""
    ).strip()
    if args.resume:
        completed = resume_completed_case_or_archive(
            case_dir,
            run_dir,
            rerun_provider_errors=args.rerun_provider_errors,
            rerun_unsupported=adapter_required and adapter_enabled,
        )
        if completed is not None:
            return completed
    started_wall = now_iso()
    started_perf = time.perf_counter()
    turn_results = []
    errors = []
    proactive_results: list[dict] = []
    scheduled_tasks: list[asyncio.Task] = []
    turn_done = {int(turn["turn_id"]): asyncio.Event() for turn in case["turns"]}
    external_done = {
        str(event["event_id"]): asyncio.Event() for event in case.get("external_events", [])
    }
    event_barriers: dict[int, list[str]] = {}
    last_turn_id = int(case["turns"][-1]["turn_id"])
    for event in case.get("external_events", []):
        barrier_turn = proactive_barrier_turn(event, last_turn_id)
        if barrier_turn is not None and barrier_turn <= last_turn_id:
            event_barriers.setdefault(barrier_turn, []).append(str(event["event_id"]))
    connection: EvalConnection | None = None

    try:
        async with EvalConnection(
            args.base, case_id, case_dir, args.instruction, args.input_mode
        ) as connection:
            await wait_for_case_quiescence(args.base, args.case_reset_timeout)
            async def schedule_external(event: dict):
                event_id = str(event["event_id"])
                try:
                    at = str(event.get("at", ""))
                    if at.startswith("after_turn_"):
                        turn_match = re.match(r"after_turn_(\d+)", at)
                        if not turn_match:
                            return
                        await turn_done[int(turn_match.group(1))].wait()
                        suffix = at[turn_match.end():]
                        delay = parse_seconds(suffix) * args.event_time_scale
                    elif at.startswith("session_start"):
                        delay = parse_seconds(at.split("+", 1)[1]) * args.event_time_scale if "+" in at else 0.0
                        target = started_perf + delay
                        await asyncio.sleep(max(0.0, target - time.perf_counter()))
                        delay = 0.0
                    else:
                        delay = 0.0
                    if delay:
                        await asyncio.sleep(delay)
                    sent_at, control_response = await connection.send_external_event(event)
                    response_expected = proactive_event_requires_response(event)
                    server_expected = bool(
                        control_response.get("assistant_response_expected")
                    )
                    if server_expected != response_expected:
                        raise RuntimeError(
                            "runner/server disagree about proactive event behavior: "
                            + str(event.get("event"))
                        )
                    deadline = time.monotonic() + args.proactive_observe_seconds
                    observed = False
                    observed_start = None
                    while time.monotonic() < deadline:
                        starts = [
                            item for item in connection.events
                            if item.type == "assistant_turn_started"
                            and sent_at <= item.at <= deadline
                        ]
                        observed_start = starts[-1] if starts else None
                        observed = observed_start is not None
                        if observed and response_expected:
                            break
                        await asyncio.sleep(0.1)
                    media_completed = False
                    if observed_start is not None and response_expected:
                        engine_turn_id = int(
                            observed_start.payload.get("turn_id", -1)
                        )
                        media_deadline = time.monotonic() + args.media_timeout
                        while time.monotonic() < media_deadline:
                            media_completed = any(
                                item.type == "assistant_media_ended"
                                and item.at >= observed_start.at
                                and int(item.payload.get("turn_id", -1))
                                == engine_turn_id
                                for item in connection.events
                            )
                            if media_completed:
                                break
                            await asyncio.sleep(0.1)
                        if not media_completed:
                            raise TimeoutError(
                                "proactive assistant media did not end after "
                                f"{args.media_timeout:.1f}s"
                            )
                    proactive_results.append({
                        "event_id": event_id,
                        "scheduled_at": at,
                        "sent_elapsed_ms": round((sent_at - started_perf) * 1000.0, 1),
                        "assistant_started_in_window": observed,
                        "assistant_media_completed": media_completed,
                        "assistant_response_expected": response_expected,
                        "expected": event.get("expected"),
                    })
                finally:
                    external_done[event_id].set()

            for external in case.get("external_events", []):
                scheduled_tasks.append(asyncio.create_task(schedule_external(external)))

            reconnect_turns = {
                int(turn_id)
                for session in case.get("sessions", [])
                if session.get("restart_client_before")
                for turn_id in session.get("turn_ids", [])[:1]
            }
            turns = case["turns"]
            index = 0
            while index < len(turns):
                turn = turns[index]
                turn_id = int(turn["turn_id"])
                for event_id in event_barriers.get(turn_id, []):
                    print("    waiting proactive event {} before turn {}".format(
                        event_id, turn_id
                    ), flush=True)
                    await external_done[event_id].wait()
                print("    turn {}/{} input={}".format(
                    turn_id, len(turns), audio_entries[(case_id, turn_id)]["audio_kind"]
                ), flush=True)
                if turn_id in reconnect_turns:
                    await connection.reconnect_mic()
                entry = audio_entries[(case_id, turn_id)]
                voice_profile = "default"
                if explicit_tts_profile and args.input_mode == "fixed_transcript":
                    voice_profile = await connection.set_tts_voice_profile(
                        explicit_tts_profile
                    )
                elif adapter_type == "voice_conversion" and adapter_enabled:
                    voice_profile = await connection.set_tts_voice_profile(
                        voice_profile_for_turn(case_id, turn_id)
                    )
                await connection.set_input_mode(
                    args.input_mode
                    if is_spoken_input(entry["audio_kind"])
                    else "end_to_end_asr"
                )
                audio_path = args.audio_manifest.parent / entry["path"]
                pcm16 = load_pcm16(audio_path)
                turn_started = time.perf_counter()
                media_before = connection.media_bytes
                fixed_transcript_submitted = False

                async def submit_turn_transcript() -> None:
                    nonlocal fixed_transcript_submitted
                    if fixed_transcript_submitted:
                        return
                    fixed_transcript_submitted = True
                    await connection.submit_fixed_transcript(
                        str(turn.get("user_utterance", ""))
                    )

                timing = await stream_audio(
                    connection,
                    pcm16,
                    endpoint_silence=(0.0 if entry["audio_kind"] == "intentional_silence" else args.endpoint_silence),
                    voice_threshold=args.voice_threshold,
                    on_endpoint=(
                        submit_turn_transcript
                        if args.input_mode == "fixed_transcript"
                        and is_spoken_input(entry["audio_kind"])
                        else None
                    ),
                )
                if (
                    args.input_mode == "fixed_transcript"
                    and is_spoken_input(entry["audio_kind"])
                    and not fixed_transcript_submitted
                ):
                    await submit_turn_transcript()
                if entry["audio_kind"] == "intentional_silence":
                    await asyncio.sleep(args.silence_observe_seconds)
                    events = connection.events_between(turn_started)
                    unexpected = any(event.type == "assistant_turn_started" for event in events)
                    turn_results.append({
                        "turn_id": turn_id,
                        "input_kind": "intentional_silence",
                        "expected_user_text": "",
                        "asr_transcript": event_text(events, "user_transcript"),
                        "response_completed": False,
                        "silence_unexpected_response": unexpected,
                        "media_bytes": connection.media_bytes - media_before,
                        "tts_voice_profile": voice_profile,
                    })
                    turn_done[turn_id].set()
                    index += 1
                    continue

                if entry["audio_kind"] == "nonverbal":
                    await asyncio.sleep(args.nonverbal_observe_seconds)
                    events = connection.events_between(turn_started)
                    response_starts = [
                        event for event in events if event.type == "assistant_turn_started"
                    ]
                    response_started = response_starts[-1] if response_starts else None
                    response_ended = None
                    if response_started is not None:
                        engine_turn_id = int(response_started.payload.get("turn_id", -1))
                        response_ended = await connection.wait_event(
                            "assistant_media_ended",
                            timeout=args.media_timeout,
                            predicate=lambda event: (
                                event.at >= response_started.at
                                and int(event.payload.get("turn_id", -1)) == engine_turn_id
                            ),
                        )
                        events = connection.events_between(turn_started, response_ended.at + 0.01)
                    turn_results.append({
                        "turn_id": turn_id,
                        "input_kind": "nonverbal",
                        "expected_user_text": str(turn.get("user_utterance", "")),
                        "asr_transcript": transcript_text(events),
                        "asr_cer": None,
                        "assistant_text": event_text(events, "assistant_text_final"),
                        "response_completed": response_ended is not None,
                        "nonverbal_response_observed": response_started is not None,
                        "checks": [],
                        "media_bytes": connection.media_bytes - media_before,
                        "tts_voice_profile": voice_profile,
                    })
                    turn_done[turn_id].set()
                    index += 1
                    continue

                next_turn = turns[index + 1] if index + 1 < len(turns) else None
                next_is_overlap = bool(
                    not args.latency_only
                    and
                    next_turn
                    and next_turn.get("delivery", {}).get("overlap_with_avatar")
                )
                first_started = await connection.wait_event(
                    "assistant_turn_started",
                    timeout=args.turn_timeout,
                    predicate=lambda event: event.at >= turn_started,
                )
                first_turn_id = int(first_started.payload.get("turn_id", -1))
                if next_is_overlap:
                    await asyncio.sleep(barge_delay(next_turn, args.barge_in_delay))
                    next_id = int(next_turn["turn_id"])
                    next_entry = audio_entries[(case_id, next_id)]
                    next_voice_profile = "default"
                    if explicit_tts_profile and args.input_mode == "fixed_transcript":
                        next_voice_profile = await connection.set_tts_voice_profile(
                            explicit_tts_profile
                        )
                    elif adapter_type == "voice_conversion" and adapter_enabled:
                        next_voice_profile = await connection.set_tts_voice_profile(
                            voice_profile_for_turn(case_id, next_id)
                        )
                    await connection.set_input_mode(
                        args.input_mode
                        if is_spoken_input(next_entry["audio_kind"])
                        else "end_to_end_asr"
                    )
                    next_pcm = load_pcm16(args.audio_manifest.parent / next_entry["path"])
                    next_started_at = time.perf_counter()
                    next_fixed_transcript_submitted = False

                    async def submit_next_turn_transcript() -> None:
                        nonlocal next_fixed_transcript_submitted
                        if next_fixed_transcript_submitted:
                            return
                        next_fixed_transcript_submitted = True
                        await connection.submit_fixed_transcript(
                            str(next_turn.get("user_utterance", ""))
                        )

                    next_timing = await stream_audio(
                        connection,
                        next_pcm,
                        endpoint_silence=args.endpoint_silence,
                        voice_threshold=args.voice_threshold,
                        on_voice_start=(
                            connection.interrupt_without_ack
                            if args.input_mode == "fixed_transcript" else None
                        ),
                        on_endpoint=(
                            submit_next_turn_transcript
                            if args.input_mode == "fixed_transcript" else None
                        ),
                    )
                    if (
                        args.input_mode == "fixed_transcript"
                        and not next_fixed_transcript_submitted
                    ):
                        await submit_next_turn_transcript()
                    interrupted_event = await connection.wait_event(
                        "assistant_interrupted",
                        timeout=args.turn_timeout,
                        predicate=lambda event: event.at >= next_started_at,
                    )
                    second_started = await connection.wait_event(
                        "assistant_turn_started",
                        timeout=args.turn_timeout,
                        predicate=lambda event: (
                            event.at >= next_started_at
                            and int(event.payload.get("turn_id", -1)) != first_turn_id
                        ),
                    )
                    second_turn_id = int(second_started.payload.get("turn_id", -1))
                    second_ended = await connection.wait_event(
                        "assistant_media_ended",
                        timeout=args.media_timeout,
                        predicate=lambda event: int(event.payload.get("turn_id", -1)) == second_turn_id,
                    )
                    first_events = connection.events_between(turn_started, next_started_at)
                    first_media_started = turn_event(
                        first_events, "assistant_media_boundary", first_turn_id
                    )
                    turn_results.append(build_turn_result(
                        case, turn, timing, first_events, first_started, interrupted_event,
                        interrupted=True, input_mode=args.input_mode,
                        response_media_started=first_media_started,
                    ))
                    turn_results[-1]["tts_voice_profile"] = voice_profile
                    next_events = connection.events_between(next_started_at, second_ended.at + 0.01)
                    second_media_started = turn_event(
                        next_events, "assistant_media_boundary", second_turn_id
                    )
                    next_result = build_turn_result(
                        case, next_turn, next_timing, next_events, second_started,
                        second_ended, input_mode=args.input_mode,
                        response_media_started=second_media_started,
                    )
                    voice_start = next_timing.get("voice_started_at")
                    next_result["barge_in_stop_latency_ms"] = (
                        round((interrupted_event.at - voice_start) * 1000.0, 1)
                        if voice_start is not None else None
                    )
                    next_result["media_bytes"] = connection.media_bytes - media_before
                    next_result["tts_voice_profile"] = next_voice_profile
                    turn_results.append(next_result)
                    turn_done[turn_id].set()
                    turn_done[next_id].set()
                    index += 2
                    continue

                if args.latency_only:
                    # The latency benchmark ends a turn immediately after the
                    # first assistant audio reaches the observable media
                    # pipeline. Waiting for the
                    # entire rendered answer makes runtime depend on answer
                    # duration, although it cannot change first-response
                    # latency.  The interrupt keeps the dialog context/cache
                    # alive while clearing the remaining media for this turn.
                    media_started = await connection.wait_event(
                        "assistant_media_boundary",
                        timeout=args.media_timeout,
                        predicate=lambda event: (
                            event.at >= first_started.at
                            and int(event.payload.get("turn_id", -1)) == first_turn_id
                        ),
                    )
                    await asyncio.sleep(args.latency_only_pre_interrupt_seconds)
                    await connection.interrupt_without_ack()
                    interrupted = await connection.wait_event(
                        "assistant_interrupted",
                        timeout=args.turn_timeout,
                        predicate=lambda event: event.at >= first_started.at,
                    )
                    await asyncio.sleep(args.latency_only_settle_seconds)
                    events = connection.events_between(
                        turn_started, interrupted.at + args.latency_only_settle_seconds
                    )
                    result = build_turn_result(
                        case, turn, timing, events, first_started, interrupted,
                        interrupted=True, input_mode=args.input_mode,
                        response_media_started=media_started,
                    )
                    result["latency_only_truncated_after_first_audio"] = True
                    result["media_bytes"] = connection.media_bytes - media_before
                    result["tts_voice_profile"] = voice_profile
                    turn_results.append(result)
                    turn_done[turn_id].set()
                    index += 1
                    await asyncio.sleep(args.between_turns)
                    continue

                ended = await connection.wait_event(
                    "assistant_media_ended",
                    timeout=args.media_timeout,
                    predicate=lambda event: int(event.payload.get("turn_id", -1)) == first_turn_id,
                )
                events = connection.events_between(turn_started, ended.at + 0.01)
                media_started = turn_event(
                    events, "assistant_media_boundary", first_turn_id
                )
                result = build_turn_result(
                    case, turn, timing, events, first_started, ended,
                    input_mode=args.input_mode,
                    response_media_started=media_started,
                )
                result["media_bytes"] = connection.media_bytes - media_before
                result["tts_voice_profile"] = voice_profile
                turn_results.append(result)
                turn_done[turn_id].set()
                index += 1
                await asyncio.sleep(args.between_turns)

            if scheduled_tasks:
                await asyncio.gather(*scheduled_tasks)
    except Exception as exc:
        errors.append("{}: {}".format(type(exc).__name__, exc))
        for task in scheduled_tasks:
            task.cancel()
        if scheduled_tasks:
            await asyncio.gather(*scheduled_tasks, return_exceptions=True)
    finally:
        if connection is not None:
            all_events = [event.as_json(connection.started_at) for event in connection.events]
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "events.jsonl").write_text(
                "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in all_events),
                encoding="utf-8",
            )
            media_bytes = connection.media_bytes
        else:
            media_bytes = 0

    speech_turns = [turn for turn in turn_results if turn.get("input_kind") == "speech"]
    completed = sum(bool(turn.get("response_completed")) for turn in speech_turns)
    handled = sum(bool(
        turn.get("response_completed") or turn.get("interrupted_by_next_turn")
    ) for turn in speech_turns)
    cer_values = [turn["asr_cer"] for turn in speech_turns if turn.get("asr_cer") is not None]
    first_latency = [
        turn["first_response_latency_ms"] for turn in speech_turns
        if turn.get("first_response_latency_ms") is not None
    ]
    engine_pcm_latency = [
        turn["user_voice_end_to_engine_pcm_ms"] for turn in speech_turns
        if turn.get("user_voice_end_to_engine_pcm_ms") is not None
    ]
    checks = [check for turn in turn_results for check in turn.get("checks", [])]
    overlap_expected = (not args.latency_only) and any(
        turn.get("delivery", {}).get("overlap_with_avatar") for turn in case["turns"]
    )
    overlap_observed = any(turn.get("barge_in_stop_latency_ms") is not None for turn in turn_results)
    status = determine_case_status(
        errors=errors,
        adapter_required=adapter_required,
        enable_feature_adapters=adapter_enabled,
        has_external_events=bool(case.get("external_events")),
        proactive_results=proactive_results,
        handled=handled,
        speech_turn_count=len(speech_turns),
        overlap_expected=overlap_expected,
        overlap_observed=overlap_observed,
        checks=checks,
    )
    provider_error_count = (
        sum(event.type == "provider_error" for event in connection.events)
        if connection is not None else 0
    )
    result = {
        "case_id": case_id,
        "title": case["title"],
        "category": case["primary_category"],
        "status": status,
        "started_at": started_wall,
        "elapsed_seconds": round(time.perf_counter() - started_perf, 3),
        "turns_expected": len(case["turns"]),
        "turns_recorded": len(turn_results),
        "responses_completed": completed,
        "speech_turns_handled": handled,
        "mean_asr_cer": round(statistics.mean(cer_values), 4) if cer_values else None,
        "mean_first_response_latency_ms": round(statistics.mean(first_latency), 1) if first_latency else None,
        "mean_engine_pcm_latency_ms": (
            round(statistics.mean(engine_pcm_latency), 1)
            if engine_pcm_latency else None
        ),
        "max_barge_in_stop_latency_ms": max(
            (turn.get("barge_in_stop_latency_ms") for turn in turn_results if turn.get("barge_in_stop_latency_ms") is not None),
            default=None,
        ),
        "media_bytes": media_bytes,
        "proactive_events": proactive_results,
        "proactive_event_delivery_version": PROACTIVE_EVENT_DELIVERY_VERSION,
        "turns": turn_results,
        "errors": errors,
        "provider_error_count": provider_error_count,
        "input_mode": args.input_mode,
        "latency_only": args.latency_only,
        "latency_definition": (
            "user last voiced audio chunk end -> assistant_media_boundary "
            "(first assistant audio unit accepted by observable media pipeline)"
        ),
        "engine_pcm_latency_definition": (
            "user last voiced audio chunk end -> assistant_turn_started "
            "(first TTS PCM accepted by realtime avatar engine)"
        ),
        "feature_adapter": adapter_type if adapter_enabled else None,
        "automatic_score_scope": {
            "transport_and_lifecycle": True,
            "asr_cer": bool(cer_values),
            "assistant_text": any(turn.get("assistant_text") for turn in turn_results),
            "subjective_motion_naturalness": False,
            "lse_vbench": False,
        },
    }
    case_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def write_run_outputs(run_dir: Path, results: list[dict], metadata: dict) -> None:
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results),
        encoding="utf-8",
    )
    fields = [
        "case_id", "title", "category", "status", "elapsed_seconds",
        "turns_expected", "turns_recorded", "responses_completed", "speech_turns_handled",
        "mean_asr_cer", "mean_first_response_latency_ms", "mean_engine_pcm_latency_ms",
        "max_barge_in_stop_latency_ms", "media_bytes", "errors",
    ]
    with (run_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = {key: result.get(key) for key in fields}
            row["errors"] = " | ".join(result.get("errors", []))
            writer.writerow(row)
    summary = {
        **metadata,
        "finished_at": now_iso(),
        "case_count": len(results),
        "status_counts": dict(Counter(result["status"] for result in results)),
        "mean_case_asr_cer": round(statistics.mean(
            result["mean_asr_cer"] for result in results if result.get("mean_asr_cer") is not None
        ), 4) if any(result.get("mean_asr_cer") is not None for result in results) else None,
        "mean_case_first_response_latency_ms": round(statistics.mean(
            result["mean_first_response_latency_ms"] for result in results
            if result.get("mean_first_response_latency_ms") is not None
        ), 1) if any(result.get("mean_first_response_latency_ms") is not None for result in results) else None,
        "mean_case_engine_pcm_latency_ms": round(statistics.mean(
            result["mean_engine_pcm_latency_ms"] for result in results
            if result.get("mean_engine_pcm_latency_ms") is not None
        ), 1) if any(
            result.get("mean_engine_pcm_latency_ms") is not None for result in results
        ) else None,
        "subjective_metrics_pending": ["motion_naturalness", "motion_diversity"],
        "offline_media_metrics_pending": ["LSE-C", "LSE-D", "VBench"],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def health_url(base: str) -> str:
    value = base.replace("ws://", "http://", 1).replace("wss://", "https://", 1)
    return value.rstrip("/") + "/health"


def check_health(base: str) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(health_url(base), timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if payload.get("status") != "ok":
        raise RuntimeError("FlashAV2AV health is not ok: {}".format(payload))
    return payload


async def wait_for_case_quiescence(base: str, timeout: float) -> dict:
    """Wait until reset/cancellation has fully cleared the previous case."""

    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = await asyncio.to_thread(check_health, base)
        dialog = last.get("dialog_session", {})
        if (
            last.get("state") == "WARMUP_IDLE"
            and int(last.get("speaker_samples") or 0) == 0
            and int(last.get("tail_samples") or 0) == 0
            and int(last.get("user_samples") or 0) == 0
            and not bool(dialog.get("tts_active"))
        ):
            return last
        await asyncio.sleep(1.0)
    raise TimeoutError(
        "previous case did not become quiescent after {:.1f}s: state={} "
        "speaker={} tail={} user={} tts_active={}".format(
            timeout,
            last.get("state"),
            last.get("speaker_samples"),
            last.get("tail_samples"),
            last.get("user_samples"),
            last.get("dialog_session", {}).get("tts_active"),
        )
    )


def attempt_has_provider_error(case_dir: Path) -> bool:
    """Return whether a recorded attempt contains an LLM provider failure."""

    events_path = case_dir / "events.jsonl"
    if not events_path.is_file():
        return False
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            if json.loads(line).get("type") == "provider_error":
                return True
        except json.JSONDecodeError:
            continue
    return False


def resume_completed_case_or_archive(
    case_dir: Path,
    run_dir: Path,
    *,
    rerun_provider_errors: bool = False,
    rerun_unsupported: bool = False,
) -> dict | None:
    """Return a terminal result, or preserve an incomplete/error attempt for retry.

    ``unsupported`` and ``capability_fail`` are valid evaluation outcomes rather
    than transport failures.  Re-running them forever would bias a resumed run
    and, for feature-adapter cases, can never turn them into ``pass`` without a
    runtime configuration change.
    """

    result_path = case_dir / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        terminal = result.get("status") in {"pass", "fail", "unsupported"}
        contaminated = rerun_provider_errors and attempt_has_provider_error(case_dir)
        newly_supported = rerun_unsupported and result.get("status") == "unsupported"
        if terminal and not contaminated and not newly_supported:
            return result
        if (
            result.get("status") == "capability_fail"
            and result.get("proactive_event_delivery_version")
            == PROACTIVE_EVENT_DELIVERY_VERSION
        ):
            return result
        status = str(result.get("status") or "incomplete")
        if contaminated:
            status += "-provider-error"
        elif newly_supported:
            status += "-adapter-enabled"
    else:
        status = "interrupted"
    if not case_dir.exists():
        return None
    attempts_dir = run_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = attempts_dir / f"{case_dir.name}-{stamp}-{status}"
    suffix = 1
    while target.exists():
        target = attempts_dir / f"{case_dir.name}-{stamp}-{status}-{suffix}"
        suffix += 1
    case_dir.rename(target)
    print(f"    archived previous {status} attempt to {target}", flush=True)
    return None


async def run_all(args: argparse.Namespace) -> None:
    cases = load_suite(args.cases)
    audio_entries = load_audio_manifest(args.audio_manifest)
    missing = [
        (case["case_id"], turn["turn_id"])
        for case in cases for turn in case["turns"]
        if (case["case_id"], int(turn["turn_id"])) not in audio_entries
    ]
    if missing:
        raise SystemExit("audio manifest missing {} turn(s): {}".format(len(missing), missing[:5]))
    if args.validate_only:
        print("Full suite validated: 100 cases / 552 turns; no service contacted.")
        return
    health = check_health(args.base)
    if health.get("dialog_backend") != "pipecat":
        raise SystemExit("automated context isolation requires dialog_backend=pipecat")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "runner": "run_f2f_eval_100.py",
        "measurement_protocol_version": 2,
        "started_at": now_iso(),
        "base": args.base,
        "cases_sha256": sha256_file(args.cases),
        "audio_manifest_sha256": sha256_file(args.audio_manifest),
        "selected_case_ids": [case["case_id"] for case in cases],
        "health_at_start": health,
        "event_time_scale": args.event_time_scale,
        "input_mode": args.input_mode,
        "latency_only": args.latency_only,
        "audio_chunk_duration_ms": CHUNK_SAMPLES / TARGET_RATE * 1000.0,
        "endpoint_silence_seconds": args.endpoint_silence,
        "voice_threshold_pcm16": args.voice_threshold,
        "latency_definition": (
            "user last voiced audio chunk end -> assistant_media_boundary "
            "(first assistant audio unit accepted by observable media pipeline)"
        ),
        "engine_pcm_latency_definition": (
            "user last voiced audio chunk end -> assistant_turn_started "
            "(first TTS PCM accepted by realtime avatar engine)"
        ),
        "feature_adapters": list(args.feature_adapter),
    }
    (args.output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    results = []
    for index, case in enumerate(cases, 1):
        print("[{}/{}] {} {}".format(index, len(cases), case["case_id"], case["title"]), flush=True)
        result = await run_case(case, audio_entries, args, args.output)
        results.append(result)
        write_run_outputs(args.output, results, metadata)
        print("  status={} elapsed={}s cer={}".format(
            result["status"], result["elapsed_seconds"], result["mean_asr_cer"]
        ), flush=True)
    audit_run(args.output)
    print("evaluation complete: {}".format(args.output))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="ws://127.0.0.1:7860")
    parser.add_argument("--cases", type=Path, default=Path("datasets/flashav2av_f2f_100/cases.jsonl"))
    parser.add_argument("--audio-manifest", type=Path, default=Path(
        "datasets/flashav2av_f2f_100/audio_fixed_natural_v1/manifest.jsonl"
    ))
    parser.add_argument("--output", type=Path, default=Path("runs/f2f100-{}".format(time.strftime("%Y%m%d-%H%M%S"))))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--memory-gpu", type=int, help="Physical GPU index; sample full-run device memory")
    parser.add_argument(
        "--rerun-provider-errors",
        action="store_true",
        help=(
            "with --resume, archive and rerun otherwise-terminal cases whose "
            "event log contains an LLM provider error"
        ),
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument(
        "--input-mode",
        choices=("end_to_end_asr", "fixed_transcript"),
        default="end_to_end_asr",
        help=(
            "fixed_transcript preserves realtime avatar input audio but uses the "
            "dataset text to drive the LLM; use end_to_end_asr for ASR evaluation"
        ),
    )
    parser.add_argument("--turn-timeout", type=float, default=90.0)
    parser.add_argument("--media-timeout", type=float, default=300.0)
    parser.add_argument("--case-reset-timeout", type=float, default=300.0)
    parser.add_argument("--endpoint-silence", type=float, default=1.2)
    parser.add_argument("--between-turns", type=float, default=0.4)
    parser.add_argument(
        "--latency-only",
        action="store_true",
        help=(
            "record first assistant audio latency, interrupt the remaining media, "
            "and continue without resetting the session context"
        ),
    )
    parser.add_argument(
        "--latency-only-settle-seconds",
        type=float,
        default=0.2,
        help="brief drain period after latency-only interruption",
    )
    parser.add_argument(
        "--latency-only-pre-interrupt-seconds",
        type=float,
        default=0.0,
        help=(
            "keep the response alive after the server media boundary so a "
            "browser playback probe can reach the same media timestamp"
        ),
    )
    parser.add_argument("--barge-in-delay", type=float, default=1.5)
    parser.add_argument("--voice-threshold", type=int, default=300)
    parser.add_argument("--silence-observe-seconds", type=float, default=2.0)
    parser.add_argument("--nonverbal-observe-seconds", type=float, default=4.0)
    parser.add_argument("--proactive-observe-seconds", type=float, default=4.0)
    parser.add_argument("--event-time-scale", type=float, default=1.0)
    parser.add_argument("--enable-feature-adapters", action="store_true")
    parser.add_argument(
        "--feature-adapter",
        action="append",
        choices=("voice_conversion", "speech_translation", "avatar_role"),
        default=[],
        help="enable one implemented downstream adapter without enabling all demos",
    )
    args = parser.parse_args()
    if args.memory_gpu is not None and args.memory_gpu < 0:
        parser.error('--memory-gpu must be a nonnegative physical GPU index')
    for name in (
        "turn_timeout", "media_timeout", "case_reset_timeout", "endpoint_silence", "barge_in_delay",
        "nonverbal_observe_seconds", "proactive_observe_seconds", "event_time_scale",
        "latency_only_settle_seconds",
    ):
        if getattr(args, name) <= 0:
            parser.error("--{} must be positive".format(name.replace("_", "-")))
    if args.latency_only_pre_interrupt_seconds < 0:
        parser.error("--latency-only-pre-interrupt-seconds must be nonnegative")
    return args


if __name__ == "__main__":
    try:
        from .openva_memory import run_with_memory
    except ImportError:
        from openva_memory import run_with_memory
    asyncio.run(run_with_memory(parse_args(), run_all))
