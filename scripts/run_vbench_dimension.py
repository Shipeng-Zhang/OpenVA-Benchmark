#!/usr/bin/env python3
"""Run one official VBench custom-input dimension in an isolated process."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vbench-root", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--dimension", required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.vbench_root.resolve()))
    from vbench import VBench

    info_path = args.vbench_root / "vbench/VBench_full_info.json"
    args.output.mkdir(parents=True, exist_ok=True)
    evaluator = VBench(args.device, str(info_path), str(args.output))
    evaluator.evaluate(
        videos_path=str(args.videos),
        name=args.name,
        dimension_list=[args.dimension],
        local=True,
        mode="custom_input",
        imaging_quality_preprocessing_mode="longer",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
