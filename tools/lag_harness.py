#!/usr/bin/env python3
"""Per-stage timing harness for partial=0 vs partial=4 (D6 lag diagnosis).

Measures transcribe (offline/fake engine), matcher.find_matches,
runtime.score_transcript + cascade.run, and evidence WAV writing on
tests/assets/sample_en.wav.  No model weights are downloaded and no real ASR
timing is claimed; the fake transcribe stage exists so the match/runtime/
cascade/evidence stages can be compared deterministically.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from audio_whisper.capture_pipeline import AudioChunk, EvidenceRecorder
from audio_whisper.matcher import KeywordMatcher, parse_keyword_specs
from audio_whisper.runtime import MissionERuntime
from audio_whisper.stats import StatsTracker
from audio_whisper.transcriber import load_wav

DEFAULT_KEYWORD = "vậy là lần cuối đi bên nhau"
DEFAULT_TRANSCRIPT = "vậy là lần cuối đi bên nhau. cuối đi bên nhau."
DEFAULT_AUDIO = PROJECT_ROOT / "tests" / "assets" / "sample_en.wav"
LIMITATION = (
    "Offline/fake ASR engine: the transcribe stage uses a deterministic fake "
    "engine (no Whisper weights downloaded; real GPU/CPU ASR latency is NOT "
    "measured). match, runtime.score_transcript/cascade.run and evidence WAV "
    "writing are the real application code paths on tests/assets audio."
)
STAGES = ("transcribe", "match", "runtime_cascade", "evidence")


class OfflineFakeEngine:
    """Deterministic stand-in for ASR so the downstream stages can be timed."""

    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.calls = 0

    def transcribe(self, samples, params=None) -> str:
        self.calls += 1
        _ = float(np.asarray(samples, dtype=np.float32).reshape(-1).sum())
        return self.transcript


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1))
    return ordered[index]


def _stats_ms(values_s: list[float]) -> dict[str, float]:
    values_ms = [max(0.0, float(value) * 1000.0) for value in values_s]
    return {
        "median_ms": round(statistics.median(values_ms), 6) if values_ms else 0.0,
        "p95_ms": round(_p95(values_ms), 6),
        "mean_ms": round(statistics.fmean(values_ms), 6) if values_ms else 0.0,
    }


def measure(
    partial: int,
    *,
    iterations: int,
    samples: np.ndarray,
    keyword: str,
    transcript: str,
    work_dir: Path,
) -> dict[str, object]:
    spec_text = f"{keyword} | partial={int(partial)}"
    matcher = KeywordMatcher(
        specs=parse_keyword_specs(spec_text), threshold=0.80
    )
    runtime = MissionERuntime(
        keywords=[spec_text],
        threshold=0.80,
        feedback_path=work_dir / f"feedback_{partial}.sqlite3",
        calibration_path=work_dir / "missing_calibration.json",
        stats=StatsTracker(),
    )
    runtime.configure([spec_text], threshold=0.80)
    engine = OfflineFakeEngine(transcript)
    chunk = AudioChunk(
        0,
        0,
        int(samples.size),
        np.asarray(samples, dtype=np.float32).reshape(-1),
        16000,
        captured_at=0.0,
    )
    recorder = EvidenceRecorder(
        work_dir / f"evidence_{partial}", sample_rate=16000, max_files=1000
    )
    recorder.append_chunk(chunk)

    stage_times: dict[str, list[float]] = {stage: [] for stage in STAGES}
    cascade_calls = 0
    matches_total = 0
    runtime_detections = 0
    original_cascade_run = runtime.cascade.run

    def counted_cascade_run(*args, **kwargs):
        nonlocal cascade_calls
        cascade_calls += 1
        return original_cascade_run(*args, **kwargs)

    runtime.cascade.run = counted_cascade_run  # type: ignore[assignment]
    post_samples = int(round(recorder.post_seconds * recorder.sample_rate))
    center = max(1, int(samples.size) - post_samples - 1)
    try:
        for index in range(int(iterations)):
            started = time.perf_counter()
            text = engine.transcribe(samples)
            stage_times["transcribe"].append(time.perf_counter() - started)

            started = time.perf_counter()
            matches = matcher.find_matches(text, floor=0.60)
            stage_times["match"].append(time.perf_counter() - started)
            matches_total += len(matches)

            started = time.perf_counter()
            detections = runtime.score_transcript(
                text,
                "loopback",
                timestamp=float(1000 + index * 10),
                chunk=chunk,
            )
            stage_times["runtime_cascade"].append(time.perf_counter() - started)
            runtime_detections += len(detections)

            started = time.perf_counter()
            recorder.request_match(center, label=keyword, chunk_id=index)
            stage_times["evidence"].append(time.perf_counter() - started)
    finally:
        recorder.flush_all()
        runtime.close()
    return {
        "partial": int(partial),
        "iterations": int(iterations),
        "spec": spec_text,
        "keyword": keyword,
        "transcript": transcript,
        "stages": {
            stage: _stats_ms(stage_times[stage]) for stage in STAGES
        },
        "matches": int(matches_total),
        "cascade_calls": int(cascade_calls),
        "runtime_detections": int(runtime_detections),
        "fake_engine_calls": int(engine.calls),
        "stage_samples": {
            stage: len(stage_times[stage]) for stage in STAGES
        },
    }


def _format_table(results: dict[int, dict[str, object]]) -> str:
    lines = [
        "partial | iterations | stage           | median_ms | p95_ms | matches | cascade_calls | runtime_detections",
        "--------|------------|-----------------|-----------|--------|---------|---------------|-------------------",
    ]
    for partial in sorted(results):
        entry = results[partial]
        for stage in STAGES:
            stats = entry["stages"][stage]
            lines.append(
                f"{partial:>7} | {entry['iterations']:>10} | {stage:<15} | "
                f"{stats['median_ms']:>9.4f} | {stats['p95_ms']:>6.4f} | "
                f"{entry['matches']:>7} | {entry['cascade_calls']:>13} | "
                f"{entry['runtime_detections']:>18}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--audio", default=str(DEFAULT_AUDIO))
    parser.add_argument("--keyword", default=DEFAULT_KEYWORD)
    parser.add_argument("--transcript", default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--out", default=None, help="optional JSON output path")
    parser.add_argument(
        "--partials",
        nargs="+",
        type=int,
        default=[0, 4],
        help="partial values to compare (default: 0 4)",
    )
    parser.add_argument("--work-dir", default=None)
    args = parser.parse_args(argv)
    iterations = max(1, int(args.iterations))
    samples = load_wav(args.audio)
    temp_context = None
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_context = tempfile.TemporaryDirectory(prefix="audio-whisper-lag-")
        work_dir = Path(temp_context.name)
    results: dict[int, dict[str, object]] = {}
    try:
        for partial in args.partials:
            results[int(partial)] = measure(
                int(partial),
                iterations=iterations,
                samples=samples,
                keyword=args.keyword,
                transcript=args.transcript,
                work_dir=work_dir,
            )
    finally:
        if temp_context is not None:
            temp_context.cleanup()
    payload: dict[str, object] = {
        "limitation": LIMITATION,
        "audio": str(args.audio),
        "audio_seconds": round(samples.size / 16000.0, 6),
        "iterations": iterations,
        "stages": list(STAGES),
    }
    for partial, entry in results.items():
        payload[f"partial_{partial}"] = entry
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(LIMITATION)
    print(f"audio={args.audio} seconds={payload['audio_seconds']} iterations={iterations}")
    print(_format_table(results))
    if args.out:
        print(f"json: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
