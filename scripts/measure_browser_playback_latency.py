#!/usr/bin/env python3
"""Run the evaluator while Firefox measures actual MSE playback release time."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service


def browser_events(driver: webdriver.Firefox) -> list[dict]:
    return driver.execute_script(
        "return (window.__openvaPlaybackProbe || {}).events || [];"
    )


def wait_probe(driver: webdriver.Firefox, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready = driver.execute_script(
            "return !!(window.__openvaPlaybackProbe && "
            "window.__openvaPlaybackProbe.ready);"
        )
        if ready:
            return
        time.sleep(0.1)
    raise TimeoutError("browser playback probe did not become ready")


def flatten_results(results_path: Path) -> list[dict]:
    rows = []
    with results_path.open(encoding="utf-8") as handle:
        for line in handle:
            case = json.loads(line)
            for turn in case.get("turns", []):
                if turn.get("input_kind") != "speech":
                    continue
                rows.append({"case_id": case["case_id"], **turn})
    return rows


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def rounded(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


def summarize(rows: list[dict], unmatched_browser: list[dict]) -> dict:
    valid = [row for row in rows if row.get("browser_playback_latency_ms") is not None]
    first = [row["browser_playback_latency_ms"] for row in valid if row["turn_id"] == 1]
    later = [row["browser_playback_latency_ms"] for row in valid if row["turn_id"] > 1]
    all_values = [row["browser_playback_latency_ms"] for row in valid]

    def group(values: list[float]) -> dict:
        return {
            "count": len(values),
            "mean_ms": rounded(statistics.mean(values)) if values else None,
            "median_ms": rounded(statistics.median(values)) if values else None,
            "p90_ms": rounded(percentile(values, 0.90)),
            "min_ms": rounded(min(values)) if values else None,
            "max_ms": rounded(max(values)) if values else None,
        }

    return {
        "metric": "browser voice-end -> audible media release",
        "definition": (
            "last voiced 40 ms input chunk end -> Firefox MSE playback timeline "
            "crosses assistant audio boundary and the live video element is unmuted"
        ),
        "clock": "same-host epoch clock: Python time.time_ns and browser performance.timeOrigin + performance.now",
        "all_turns": group(all_values),
        "first_turn_per_case": group(first),
        "later_turns": group(later),
        "matched_turns": len(valid),
        "unmatched_result_turns": len(rows) - len(valid),
        "unmatched_browser_events": len(unmatched_browser),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--geckodriver", required=True)
    parser.add_argument("--firefox-binary", default="/usr/lib/firefox/firefox")
    parser.add_argument("--probe-timeout", type=float, default=30.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("evaluator command is required after --")

    args.output.mkdir(parents=True, exist_ok=True)
    options = Options()
    options.binary_location = args.firefox_binary
    options.add_argument("-headless")
    options.set_preference("media.autoplay.default", 0)
    options.set_preference("media.autoplay.blocking_policy", 0)
    options.set_preference("media.block-autoplay-until-in-foreground", False)
    service = Service(executable_path=args.geckodriver, log_output=str(args.output / "geckodriver.log"))

    driver = webdriver.Firefox(service=service, options=options)
    evaluator = None
    captured: list[dict] = []
    browser_log = ""
    browser_diagnostic: dict = {}
    try:
        driver.get(args.url.rstrip("/") + "/?playback_probe=1")
        wait_probe(driver, args.probe_timeout)
        evaluator = subprocess.Popen(command)
        while evaluator.poll() is None:
            captured = browser_events(driver)
            time.sleep(0.2)
        exit_code = evaluator.wait()
        time.sleep(1.0)
        captured = browser_events(driver)
        if exit_code:
            raise subprocess.CalledProcessError(exit_code, command)
    finally:
        if evaluator is not None and evaluator.poll() is None:
            evaluator.terminate()
            evaluator.wait(timeout=10)
        try:
            if driver.session_id:
                captured = browser_events(driver)
                browser_log = driver.execute_script(
                    "return document.getElementById('log').textContent;"
                )
                browser_diagnostic = driver.execute_script(
                    "return window.__openvaPlaybackProbe.snapshot();"
                )
        except Exception:
            pass
        driver.quit()

    (args.output / "browser_dom.log").write_text(browser_log, encoding="utf-8")
    (args.output / "browser_diagnostic.json").write_text(
        json.dumps(browser_diagnostic, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output / "browser_playback_events.json").write_text(
        json.dumps(captured, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    rows = flatten_results(args.output / "results.jsonl")
    by_engine_turn: dict[int, list[dict]] = {}
    for event in captured:
        by_engine_turn.setdefault(int(event["turnId"]), []).append(event)
    for events in by_engine_turn.values():
        events.sort(key=lambda item: item["playbackEpochMs"])

    unmatched_browser = list(captured)
    for row in rows:
        voice_end = row.get("voice_stopped_epoch_ms")
        candidates = by_engine_turn.get(int(row.get("engine_turn_id") or -1), [])
        # Turn ids may restart after reset; wall-clock ordering disambiguates cases.
        plausible = [
            event for event in candidates
            if voice_end is not None and 0 <= event["playbackEpochMs"] - voice_end <= 120_000
        ]
        event = min(plausible, key=lambda item: item["playbackEpochMs"] - voice_end) if plausible else None
        if event is None:
            row["browser_playback_latency_ms"] = None
            continue
        row["browser_playback_latency_ms"] = round(event["playbackEpochMs"] - voice_end, 3)
        row["browser_playback_epoch_ms"] = event["playbackEpochMs"]
        row["browser_boundary_overshoot_ms"] = event["boundaryOvershootMs"]
        row["browser_video_current_time_s"] = event["videoCurrentTimeSec"]
        if event in unmatched_browser:
            unmatched_browser.remove(event)

    fields = [
        "case_id", "turn_id", "engine_turn_id", "browser_playback_latency_ms",
        "user_voice_end_to_engine_pcm_ms", "user_voice_end_to_media_boundary_ms",
        "browser_boundary_overshoot_ms", "voice_stopped_epoch_ms",
        "browser_playback_epoch_ms",
    ]
    with (args.output / "browser_playback_latency.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, unmatched_browser)
    (args.output / "browser_playback_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["unmatched_result_turns"]:
        print("warning: unmatched result turns", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
