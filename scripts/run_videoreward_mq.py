#!/usr/bin/env python3
"""Run the official VideoReward Motion Quality head with SDPA attention."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


EVAL_PROMPT = "A frontal portrait of a person speaking naturally to the camera."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def completed_keys(path: Path) -> set[tuple[str, int]]:
    if not path.exists():
        return set()
    return {
        (str(row["case_id"]), int(row["turn_id"]))
        for row in read_jsonl(path)
        if row.get("status") == "complete"
    }


class SdpaVideoReward:
    """Thin construction adapter around the official VideoAlign implementation.

    The published helper hard-codes FlashAttention 2.  RTX 3090 evaluation works
    reliably with PyTorch SDPA, which changes the attention kernel but not weights,
    prompts, reward heads, or normalization.
    """

    def __init__(self, checkpoint: Path, base_model: Path, device: str):
        import torch
        from data import DataConfig
        from inference import VideoVLMRewardInference, load_configs_from_json
        from train_reward import create_model_and_processor
        from utils import ModelConfig, PEFTLoraConfig, TrainingConfig, load_model_from_checkpoint

        data_dict, _, model_dict, peft_dict, inference_config = load_configs_from_json(
            str(checkpoint / "model_config.json")
        )
        model_dict["model_name_or_path"] = str(base_model)
        data_config = DataConfig(**data_dict)
        model_config = ModelConfig(**model_dict)
        peft_config = PEFTLoraConfig(**peft_dict)
        training_args = TrainingConfig(
            load_from_pretrained=str(checkpoint),
            load_from_pretrained_step=-1,
            gradient_checkpointing=False,
            disable_flash_attn2=True,
            bf16=True,
            fp16=False,
            output_dir="",
            report_to=[],
        )
        model, processor, _ = create_model_and_processor(
            model_config=model_config,
            peft_lora_config=peft_config,
            training_args=training_args,
        )
        model, _ = load_model_from_checkpoint(model, str(checkpoint), -1)
        model.eval().to(device)

        # Reuse the official input preparation/reward implementation without
        # copying its video preprocessing and normalization behavior.
        inference = object.__new__(VideoVLMRewardInference)
        inference.device = device
        inference.model = model
        inference.processor = processor
        inference.data_config = data_config
        inference.inference_config = inference_config
        self.inference = inference
        self.torch = torch

    def score(self, video: Path, num_frames: int) -> tuple[dict[str, float], dict[str, float]]:
        with self.torch.inference_mode():
            raw = self.inference.reward(
                [str(video)], [EVAL_PROMPT], num_frames=num_frames, use_norm=False
            )[0]
            normalized = self.inference._norm(
                {key: float(raw[key]) for key in ("VQ", "MQ", "TA")}
            )
            normalized["Overall"] = normalized["VQ"] + normalized["MQ"] + normalized["TA"]
        return normalized, raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--videoalign-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.force and args.output.exists():
        args.output.unlink()
    done = completed_keys(args.output)
    rows = read_jsonl(args.manifest)
    pending = [row for row in rows if (str(row["case_id"]), int(row["turn_id"])) not in done]
    print(f"VideoReward pending assistant turns: {len(pending)}/{len(rows)}", flush=True)
    if not pending:
        return 0

    sys.path.insert(0, str(args.videoalign_root.resolve()))
    scorer = SdpaVideoReward(args.checkpoint.resolve(), args.base_model.resolve(), args.device)
    for index, row in enumerate(pending, 1):
        key = (str(row["case_id"]), int(row["turn_id"]))
        try:
            normalized, raw = scorer.score(Path(row["video"]), args.num_frames)
            output = {
                **row,
                "status": "complete",
                "evaluation_prompt": EVAL_PROMPT,
                "num_uniform_frames": args.num_frames,
                "mq_normalized": float(normalized["MQ"]),
                "mq_raw": float(raw["MQ"]),
                "videoreward_normalized": normalized,
                "videoreward_raw": raw,
            }
        except Exception as exc:
            output = {
                **row,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        append_jsonl(args.output, output)
        print(f"[{index}/{len(pending)}] {key[0]} turn {key[1]}: {output['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
