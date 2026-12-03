#!/usr/bin/env python3
"""Local Qwen2-VL listener-naturalness judge for generated listener clips."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def sample_frames(path: Path, count: int = 6) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = [round(i * max(0, total - 1) / max(1, count - 1)) for i in range(count)]
    frames = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return frames


def parse_json(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}") + 1
    if start < 0 or end <= start:
        raise ValueError(raw)
    return json.loads(raw[start:end])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listener-active", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--baseline", default="")
    args = ap.parse_args()
    active = json.loads(args.listener_active.read_text(encoding="utf-8"))
    sources = active if isinstance(active, list) else active["rows"]
    processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model), torch_dtype=torch.float16, local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(args.device).eval()
    rows = []
    for index, source in enumerate(sources, 1):
        frames = sample_frames(Path(source["video"]))
        prompt = (
            "You are judging a face-to-face avatar while it listens to this user utterance: "
            f"{source['user_utterance']}\n"
            "The images are ordered frames from the listener interval. Score 1-5 integers: "
            "naturalness (human-like and temporally stable), appropriateness (reaction fits the utterance), "
            "and liveliness (engaged but not overacting). Return only JSON with keys naturalness, "
            "appropriateness, liveliness, reason."
        )
        content = [{"type": "image", "image": frame} for frame in frames]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=frames, padding=True, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=180, do_sample=False)
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        parsed = parse_json(raw)
        scores = {key: max(1, min(5, int(round(float(parsed[key])))))
                  for key in ("naturalness", "appropriateness", "liveliness")}
        row = {**source, **scores, "reason": str(parsed.get("reason", "")), "judge_raw": raw}
        rows.append(row)
        print(f"[{index}/{len(sources)}] {source['case_id']} LNS={statistics.mean(scores.values()):.3f}", flush=True)
    dimensions = {key: statistics.mean(float(row[key]) for row in rows)
                  for key in ("naturalness", "appropriateness", "liveliness")}
    summary = {"baseline": args.baseline, "cases": len(rows), "scored_clips": len(rows), "judge": str(args.model),
               "dimensions_1_to_5": dimensions,
               "listener_naturalness_score": statistics.mean(dimensions.values()),
               "protocol": "local Qwen2-VL-2B judge; six ordered frames plus known user transcript",
               "comparability_note": "not numerically interchangeable with the Doubao Seed LNS-v2 judge",
               "rows": rows}
    output = args.output.resolve() if args.output else args.listener_active.parent / "listener_naturalness.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
