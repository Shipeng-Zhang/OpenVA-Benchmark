#!/usr/bin/env python3
"""Summarize session-first versus later-turn response latency."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def stats(values: list[float]) -> dict:
    if not values:
        return {key: None for key in (
            "n", "mean_ms", "population_variance_ms2", "sample_variance_ms2",
            "std_ms", "median_ms", "p90_ms", "p95_ms", "min_ms", "max_ms",
        )}
    return {
        "n": len(values),
        "mean_ms": statistics.mean(values),
        "population_variance_ms2": statistics.pvariance(values),
        "sample_variance_ms2": statistics.variance(values) if len(values) > 1 else None,
        "std_ms": statistics.pstdev(values),
        "median_ms": statistics.median(values),
        "p90_ms": percentile(values, 0.90),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    results_path = run_dir / "results.jsonl"
    if not results_path.is_file():
        parser.error(f"missing {results_path}")

    rows = []
    interruption_rows = []
    status_counts: dict[str, int] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        result = json.loads(line)
        status = str(result.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        for turn in result.get("turns", []):
            interrupt_value = turn.get("barge_in_stop_latency_ms")
            if isinstance(interrupt_value, (int, float)):
                interruption_rows.append({
                    "case_id": result["case_id"],
                    "turn_id": int(turn["turn_id"]),
                    "latency_ms": float(interrupt_value),
                })
            value = turn.get("user_voice_end_to_assistant_audio_start_ms")
            if value is None:
                value = turn.get("first_response_latency_ms")
            if value is None or turn.get("input_kind") != "speech":
                continue
            turn_id = int(turn["turn_id"])
            rows.append({
                "case_id": result["case_id"],
                "case_status": status,
                "turn_id": turn_id,
                "group": "session_first" if turn_id == 1 else "middle_later",
                "latency_ms": float(value),
                "engine_pcm_latency_ms": (
                    float(turn["user_voice_end_to_engine_pcm_ms"])
                    if turn.get("user_voice_end_to_engine_pcm_ms") is not None
                    else None
                ),
                "source_endpoint_reference_delay_ms": turn.get(
                    "source_endpoint_reference_delay_ms"
                ),
                "voice_end_to_transcript_ms": turn.get("voice_end_to_transcript_ms"),
                "transcript_to_engine_pcm_ms": turn.get("transcript_to_engine_pcm_ms"),
                "transcript_to_media_boundary_ms": turn.get(
                    "transcript_to_media_boundary_ms"
                ),
                "engine_pcm_to_media_boundary_ms": turn.get(
                    "engine_pcm_to_media_boundary_ms"
                ),
            })

    first = [row["latency_ms"] for row in rows if row["turn_id"] == 1]
    later = [row["latency_ms"] for row in rows if row["turn_id"] > 1]
    all_values = [row["latency_ms"] for row in rows]
    engine_values = [
        row["engine_pcm_latency_ms"] for row in rows
        if row["engine_pcm_latency_ms"] is not None
    ]
    avatar_first = [
        float(row["engine_pcm_to_media_boundary_ms"])
        for row in rows
        if row["turn_id"] == 1 and row["engine_pcm_to_media_boundary_ms"] is not None
    ]
    avatar_later = [
        float(row["engine_pcm_to_media_boundary_ms"])
        for row in rows
        if row["turn_id"] > 1 and row["engine_pcm_to_media_boundary_ms"] is not None
    ]
    avatar_all = avatar_first + avatar_later
    by_position = {
        str(turn_id): stats([row["latency_ms"] for row in rows if row["turn_id"] == turn_id])
        for turn_id in sorted({row["turn_id"] for row in rows})
    }
    summary = {
        "schema_version": 1,
        "latency_definition": (
            "end of the user's last voiced audio chunk (voice_stopped_at) to "
            "assistant_media_boundary, emitted when the first assistant audio "
            "unit enters the observable media pipeline"
        ),
        "engine_pcm_latency_definition": (
            "end of the user's last voiced audio chunk (voice_stopped_at) to "
            "assistant_turn_started, emitted when the first TTS PCM is accepted "
            "by the realtime avatar engine"
        ),
        "unit": "milliseconds",
        "variance_convention": {
            "primary": "population variance over all observed turns in the group",
            "secondary": "unbiased sample variance (n-1 denominator)",
        },
        "case_count": sum(status_counts.values()),
        "status_counts": status_counts,
        "measured_turn_count": len(rows),
        "groups": {
            "session_first_turn": stats(first),
            "middle_and_later_turns": stats(later),
            "all_measured_turns": stats(all_values),
            "all_engine_pcm_turns": stats(engine_values),
        },
        "avatar_render_latency": {
            "definition": (
                "assistant_turn_started (first TTS PCM accepted by the avatar engine) "
                "to assistant_media_boundary (first playable media unit accepted by the "
                "observable media pipeline)"
            ),
            "session_first_turn": stats(avatar_first),
            "middle_and_later_turns": stats(avatar_later),
            "all_measured_turns": stats(avatar_all),
        },
        "interruption_latency": {
            "definition": "first valid barge-in voice sample to assistant_interrupted",
            "stats": stats([row["latency_ms"] for row in interruption_rows]),
            "rows": interruption_rows,
        },
        "by_turn_position": by_position,
    }
    if first and later:
        first_mean = statistics.mean(first)
        later_mean = statistics.mean(later)
        summary["first_vs_later"] = {
            "mean_reduction_ms": first_mean - later_mean,
            "later_mean_reduction_percent": (
                (first_mean - later_mean) / first_mean * 100.0 if first_mean else None
            ),
            "first_to_later_speedup_ratio": first_mean / later_mean if later_mean else None,
        }

    (run_dir / "latency_first_vs_middle.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "latency_turns.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "case_id", "case_status", "turn_id", "group", "latency_ms",
            "engine_pcm_latency_ms", "source_endpoint_reference_delay_ms",
            "voice_end_to_transcript_ms", "transcript_to_engine_pcm_ms",
            "transcript_to_media_boundary_ms", "engine_pcm_to_media_boundary_ms",
        ])
        writer.writeheader()
        writer.writerows(rows)

    group_rows = [
        ("会话首次回复（Turn 1）", summary["groups"]["session_first_turn"]),
        ("中间及后续回复（Turn ≥ 2）", summary["groups"]["middle_and_later_turns"]),
        ("全部有效回复", summary["groups"]["all_measured_turns"]),
    ]
    md = [
        "# OpenVA-Dialogue 双卡回复延迟 Benchmark",
        "",
        "主延迟定义：用户最后一个有效语音 chunk 结束（`voice_stopped_at`）到首个助手音频单元进入可观察媒体管线并发布 `assistant_media_boundary`。",
        "后端首包延迟另行记录为 `voice_stopped_at -> assistant_turn_started`，即首个 TTS PCM 进入实时形象引擎。",
        "",
        f"- Case 数：{summary['case_count']}",
        f"- 有效语音轮数：{summary['measured_turn_count']}",
        f"- 状态分布：`{json.dumps(status_counts, ensure_ascii=False)}`",
        "",
        "## 首次回复与中间回复",
        "",
        "| 分组 | N | 均值 ms↓ | 总体方差 ms²↓ | 样本方差 ms²↓ | 标准差 ms↓ | 中位数 ms↓ | P90 ms↓ | P95 ms↓ | 最小 ms | 最大 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in group_rows:
        md.append(
            f"| {label} | {fmt(item['n'])} | {fmt(item['mean_ms'])} | "
            f"{fmt(item['population_variance_ms2'])} | {fmt(item['sample_variance_ms2'])} | "
            f"{fmt(item['std_ms'])} | {fmt(item['median_ms'])} | {fmt(item['p90_ms'])} | "
            f"{fmt(item['p95_ms'])} | {fmt(item['min_ms'])} | {fmt(item['max_ms'])} |"
        )
    comparison = summary.get("first_vs_later", {})
    md.extend([
        "",
        "## 首次到后续的变化",
        "",
        f"- 后续回复均值减少：{fmt(comparison.get('mean_reduction_ms'))} ms",
        f"- 后续回复均值降幅：{fmt(comparison.get('later_mean_reduction_percent'))}%",
        f"- 首次/后续均值比：{fmt(comparison.get('first_to_later_speedup_ratio'), 3)}×",
        "",
        "## 中断延迟",
        "",
        "定义：用户插话的第一个有效语音采样到系统发布 `assistant_interrupted`。",
        "",
        "| N | 均值 ms↓ | 总体方差 ms²↓ | 标准差 ms↓ | 中位数 ms↓ | P95 ms↓ | 最小 ms | 最大 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {fmt(summary['interruption_latency']['stats']['n'])} | "
            f"{fmt(summary['interruption_latency']['stats']['mean_ms'])} | "
            f"{fmt(summary['interruption_latency']['stats']['population_variance_ms2'])} | "
            f"{fmt(summary['interruption_latency']['stats']['std_ms'])} | "
            f"{fmt(summary['interruption_latency']['stats']['median_ms'])} | "
            f"{fmt(summary['interruption_latency']['stats']['p95_ms'])} | "
            f"{fmt(summary['interruption_latency']['stats']['min_ms'])} | "
            f"{fmt(summary['interruption_latency']['stats']['max_ms'])} |"
        ),
        "",
        "## 纯 Avatar 渲染延迟",
        "",
        "定义：首个 TTS PCM 被 Avatar 引擎接收，到首个可播放媒体单元进入可观察媒体管线。",
        "",
        "| 分组 | N | 均值 ms↓ | 总体标准差 ms↓ | 中位数 ms↓ | P95 ms↓ |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            (
                f"| {label} | {fmt(item['n'])} | {fmt(item['mean_ms'])} | "
                f"{fmt(item['std_ms'])} | {fmt(item['median_ms'])} | {fmt(item['p95_ms'])} |"
            )
            for label, item in (
                ("会话首次回复（Turn 1）", summary["avatar_render_latency"]["session_first_turn"]),
                ("中间及后续回复（Turn ≥ 2）", summary["avatar_render_latency"]["middle_and_later_turns"]),
                ("全部有效回复", summary["avatar_render_latency"]["all_measured_turns"]),
            )
        ],
        "",
        "## 按轮次位置分列",
        "",
        "| 轮次位置 | N | 均值 ms↓ | 总体方差 ms²↓ | 标准差 ms↓ | 中位数 ms↓ | P95 ms↓ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for turn_id, item in by_position.items():
        md.append(
            f"| Turn {turn_id} | {fmt(item['n'])} | {fmt(item['mean_ms'])} | "
            f"{fmt(item['population_variance_ms2'])} | {fmt(item['std_ms'])} | "
            f"{fmt(item['median_ms'])} | {fmt(item['p95_ms'])} |"
        )
    md.extend([
        "",
        "注：总体方差以 N 为分母；样本方差以 N−1 为分母。主动事件、纯静音和非语音轮次没有该定义下的用户语音结束时间，因此不计入延迟样本。",
        "",
    ])
    (run_dir / "LATENCY_BENCHMARK.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
