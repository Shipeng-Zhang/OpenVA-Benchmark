#!/usr/bin/env python3
"""Summarize Table-1-aligned full-stack GPU memory for the full 100-case / 552-turn ablation."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path


try:
    from .openva_scope import load_suite, audit_run
except ImportError:
    from openva_scope import load_suite, audit_run

VARIANTS = (
    "SG-Base",
    "SG-EMA",
    "SG-EMA-CFG",
    "SG-Full-Eager",
    "SG-Full-CUDA-Graph",
)


def percentile(values: list[int], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty percentile input")
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def read_samples(path: Path, gpu: int, tzinfo) -> list[tuple[datetime, int]]:
    samples: list[tuple[datetime, int]] = []
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 3 or int(row[0]) != gpu:
                continue
            stamp = datetime.strptime(row[1].strip(), "%Y/%m/%d %H:%M:%S.%f")
            samples.append((stamp.replace(tzinfo=tzinfo), int(row[2])))
    return samples


def summarize_variant(run_dir: Path, case_ids: list[str], gpu: int) -> dict:
    windows: list[tuple[datetime, datetime, str]] = []
    statuses = {}
    run_path = run_dir / "run.json"
    coverage = audit_run(run_dir, require_all_turns=True)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("latency_only"):
        raise ValueError("Memory ablation requires full responses, not latency-only truncation")
    run_start = datetime.fromisoformat(run["started_at"])
    for case_id in case_ids:
        result = json.loads((run_dir / "cases" / case_id / "result.json").read_text())
        start = datetime.fromisoformat(result["started_at"])
        end = start + timedelta(seconds=float(result["elapsed_seconds"]))
        windows.append((start, end, case_id))
        statuses[case_id] = result.get("status")

    samples = read_samples(run_dir / "gpu_memory.csv", gpu, run_start.tzinfo)
    baseline_values = [used for stamp, used in samples if stamp < run_start]
    if not baseline_values:
        raise RuntimeError(f"no pre-run samples in {run_dir}")
    baseline = min(baseline_values)

    case_values: list[int] = []
    per_case_peak = {}
    for start, end, case_id in windows:
        values = [used for stamp, used in samples if start <= stamp <= end]
        if not values:
            raise RuntimeError(f"no memory samples for {run_dir.name}/{case_id}")
        case_values.extend(values)
        per_case_peak[case_id] = max(values) - baseline

    raw_peak = max(case_values)
    attributed = raw_peak - baseline
    peak_case = max(per_case_peak, key=per_case_peak.get)
    return {
        "run_dir": str(run_dir.resolve()),
        "case_count": len(case_ids),
        "turn_count": coverage["recorded_turns"],
        "workload": "full multi-turn cases",
        "case_ids": case_ids,
        "case_statuses": statuses,
        "measurement": "whole-card nvidia-smi memory.used peak in case windows minus minimum pre-run baseline",
        "baseline_mib": baseline,
        "raw_card_peak_mib": raw_peak,
        "attributed_peak_mib": attributed,
        "attributed_peak_gib": attributed / 1024,
        "peak_case_id": peak_case,
        "per_case_peak_mib": per_case_peak,
        "per_case_peak_p50_mib": percentile(list(per_case_peak.values()), 0.50),
        "per_case_peak_p95_mib": percentile(list(per_case_peak.values()), 0.95),
        "sample_count": len(case_values),
    }


def write_report(root: Path, payload: dict) -> None:
    case_count = len(payload["case_ids"])
    hardware = payload["hardware"]
    lines = [
        f"# Full-stack GPU-memory ablation ({case_count} cases)",
        "",
        "## Protocol",
        "",
        f"- Hardware: {hardware['gpu_name']} (physical GPU {hardware['physical_gpu_index']}, {hardware['total_memory_mib']} MiB); ASR runs on CPU and the LLM is remote.",
        "- The measured GPU contains VoxCPM2, DyStream, LIA, CUDA contexts, and CUDA Graph static buffers when enabled.",
        f"- Memory follows Table 1: the maximum whole-card `nvidia-smi memory.used` within the {case_count} case windows minus the stable pre-run device baseline.",
        "- All variants use the same cases, reference assets, rendering settings, and dialogue pipeline.",
        "- `SG-EMA-CFG-H` and `SG-Full(Eager)` are the same configuration under this controlled protocol, so only the latter is reported.",
        "",
        "## Results",
        "",
        "| Variant | Cases | Peak Mem. (GiB) | Peak Mem. (MiB) | Baseline (MiB) | Peak case |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for label in VARIANTS:
        item = payload["variants"].get(label)
        if not item or item.get("status") == "incomplete":
            lines.append(f"| {label} | -- | -- | -- | -- | -- |")
            continue
        lines.append(
            f"| {label} | {item['case_count']} | {item['attributed_peak_gib']:.3f} | "
            f"{item['attributed_peak_mib']} | {item['baseline_mib']} | {item['peak_case_id']} |"
        )
    cfg = payload["variants"].get("SG-EMA-CFG", {})
    eager = payload["variants"].get("SG-Full-Eager", {})
    graph = payload["variants"].get("SG-Full-CUDA-Graph", {})
    if all("attributed_peak_mib" in item for item in (cfg, eager, graph)):
        history_reduction = cfg["attributed_peak_mib"] - eager["attributed_peak_mib"]
        history_reduction_pct = history_reduction / cfg["attributed_peak_mib"] * 100.0
        graph_overhead = graph["attributed_peak_mib"] - eager["attributed_peak_mib"]
        lines.extend(
            [
                "",
                "## Controlled differences",
                "",
                f"- Adding the 8 s bounded audio history after EMA folding and CFG pruning lowers the observed peak by {history_reduction} MiB ({history_reduction_pct:.1f}%).",
                f"- With all other settings fixed, CUDA Graph adds {graph_overhead} MiB over Eager execution; static replay buffers are included.",
                "- Interpret differences together with case outcomes and device capacity; aggregate peaks do not identify individual component allocations.",
            ]
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "These values use the same full-stack device-resident memory scope and GiB conversion as the OpenVA-Dialogue single-GPU entry in Table 1. The workload covers all 100 cases and 552 input turns; hardware, configuration and sampling interval still determine comparability with Table 1. They are not PyTorch `allocated` or `reserved` statistics.",
            "",
        ]
    )
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)

    args = parser.parse_args()
    args.cases = [c["case_id"] for c in load_suite()]

    hardware_path = args.root / "hardware.json"
    if not hardware_path.is_file():
        hardware_path = args.root / VARIANTS[0] / "hardware.json"
    output = {
        "schema_version": 1,
        "design": f"paired five-variant, {len(args.cases)}-case full multi-turn full-stack GPU-memory ablation",
        "memory_scope": "VoxCPM2 + DyStream + LIA + CUDA contexts and graph buffers on one GPU; CPU ASR and remote LLM excluded",
        "memory_metric": "whole-card peak memory.used in case windows minus minimum pre-run baseline",
        "unit": "GiB (MiB / 1024)",
        "hardware": json.loads(hardware_path.read_text(encoding="utf-8")),
        "case_ids": args.cases,
        "variant_configs": {
            "SG-Base": {"ema_folding": False, "cfg_pruning": False, "audio_history_max_sec": 0.0, "cuda_graph": False},
            "SG-EMA": {"ema_folding": True, "cfg_pruning": False, "audio_history_max_sec": 0.0, "cuda_graph": False},
            "SG-EMA-CFG": {"ema_folding": True, "cfg_pruning": True, "audio_history_max_sec": 0.0, "cuda_graph": False},
            "SG-Full-Eager": {"ema_folding": True, "cfg_pruning": True, "audio_history_max_sec": 8.0, "audio_history_keep_sec": 4.0, "cuda_graph": False},
            "SG-Full-CUDA-Graph": {"ema_folding": True, "cfg_pruning": True, "audio_history_max_sec": 8.0, "audio_history_keep_sec": 4.0, "cuda_graph": True},
        },
        "variants": {},
        "row_mapping": {
            "SG-EMA-CFG-H": "SG-Full-Eager",
            "reason": "Both enable EMA folding, CFG pruning, 8 s bounded history, and Eager execution.",
        },
    }
    for label in VARIANTS:
        run_dir = args.root / label
        try:
            output["variants"][label] = summarize_variant(run_dir, args.cases, args.gpu)
        except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            output["variants"][label] = {"status": "incomplete", "error": str(exc)}

    (args.root / "summary.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(args.root, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return int(any(v.get('status') == 'incomplete' for v in output['variants'].values()))


if __name__ == "__main__":
    raise SystemExit(main())
