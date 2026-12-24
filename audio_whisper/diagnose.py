"""Two-minute user diagnostic: record noisy audio + names, print a numeric report.

Usage::

    python3 -m audio_whisper.diagnose --duration 120 --names "Cao Minh Quốc Thái,A,B"

The audio source and transcriber are injectable so tests can use a fake source
and a fake transcriber whose ``transcribe`` signature matches the real
:class:`audio_whisper.transcriber.Transcriber`.
"""
from __future__ import annotations

import argparse
import json
import math
try:                          # POSIX only; on Windows peak RSS is simply reported as None
    import resource
except ImportError:
    resource = None
import sys
import time
import wave
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .matcher import KeywordMatcher, parse_keywords

SAMPLE_RATE = 16000
DEFAULT_DURATION = 120.0
DEFAULT_CHUNK_SECONDS = 5.0
DEFAULT_THRESHOLD = 0.80
POSSIBLE_FLOOR = 0.60


class SoundDeviceRecorder:
    """Default microphone recorder; imports sounddevice only when called."""

    def record(self, duration: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        import sounddevice as sd  # lazy: --input / tests do not need audio devices

        frames = max(1, int(round(float(duration) * int(sample_rate))))
        data = sd.rec(frames, samplerate=int(sample_rate), channels=1, dtype="float32")
        sd.wait()
        return np.asarray(data, dtype=np.float32).reshape(-1)


class WavRecorder:
    """Read a WAV file instead of opening a microphone (used by tests/offline)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, duration: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        with wave.open(str(self.path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
        if width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
        else:
            raise ValueError(f"unsupported WAV width {width}")
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        if rate != sample_rate and data.size:
            target = max(1, int(round(data.size / float(rate) * sample_rate)))
            data = np.interp(
                np.linspace(0.0, 1.0, num=target, endpoint=False),
                np.linspace(0.0, 1.0, num=data.size, endpoint=False),
                data,
            ).astype(np.float32)
        max_samples = max(1, int(round(float(duration) * int(sample_rate))))
        return data[:max_samples].astype(np.float32)


class LocalTranscriberAdapter:
    """Thin adapter with the exact real Transcriber.transcribe signature."""

    def __init__(self, model: str = "", device: str = "cpu", language: str = "vi") -> None:
        self.model_name = model
        self.device = device
        self.language = language
        self._transcriber = None

    def _load(self):
        if self._transcriber is None:
            from .transcriber import Transcriber

            self._transcriber = Transcriber(
                model_name=self.model_name,
                device=self.device,
                language=self.language,
                compute_type=None,
            )
        return self._transcriber

    def transcribe(self, audio, language=None, vad_filter=True, beam_size=5):
        return self._load().transcribe(
            audio,
            language=language or self.language,
            vad_filter=vad_filter,
            beam_size=beam_size,
        )


def _rss_mb() -> float | None:
    try:
        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)
    except Exception:
        return None


def _audio_stats(samples: np.ndarray, sample_rate: int) -> dict[str, float]:
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return {
            "samples": 0, "duration_s": 0.0, "rms": 0.0, "rms_dbfs": -120.0,
            "peak": 0.0, "peak_dbfs": -120.0, "clipping_fraction": 0.0,
            "silence_fraction": 1.0, "estimated_snr_db": 0.0,
        }
    rms = float(np.sqrt(np.mean(np.square(data))))
    peak = float(np.max(np.abs(data)))
    frame_size = max(1, int(0.020 * sample_rate))
    usable = (data.size // frame_size) * frame_size
    if usable >= frame_size:
        frames = data[:usable].reshape(-1, frame_size)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
        floor = float(np.percentile(frame_rms, 10))
        loud = float(np.percentile(frame_rms, 90))
        snr = max(-20.0, min(80.0, 20.0 * math.log10((loud + 1e-9) / (floor + 1e-9))))
        silence = float(np.mean(frame_rms < 0.003))
    else:
        snr = 0.0
        silence = 1.0 if rms < 0.003 else 0.0
    return {
        "samples": int(data.size),
        "duration_s": round(data.size / float(sample_rate), 6),
        "rms": round(rms, 6),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 3),
        "peak": round(peak, 6),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 3),
        "clipping_fraction": round(float(np.mean(np.abs(data) >= 0.999)), 6),
        "silence_fraction": round(silence, 6),
        "estimated_snr_db": round(snr, 3),
    }


def _segment_text(segments) -> str:
    if segments is None:
        return ""
    if isinstance(segments, str):
        return segments
    parts = []
    for segment in segments:
        if isinstance(segment, str):
            parts.append(segment)
        else:
            parts.append(str(getattr(segment, "text", "") or ""))
    return " ".join(part for part in parts if part).strip()


def run_diagnostic(
    duration: float = DEFAULT_DURATION,
    names: str | Iterable[str] = (),
    *,
    sample_rate: int = SAMPLE_RATE,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    threshold: float = DEFAULT_THRESHOLD,
    language: str = "vi",
    beam_size: int = 5,
    recorder=None,
    transcriber=None,
    clock: Callable[[], float] = time.perf_counter,
    model: str = "",
    device: str = "cpu",
) -> dict[str, object]:
    """Record for *duration* seconds, transcribe in chunks and return numbers."""
    name_list = parse_keywords(names)
    if not name_list:
        raise ValueError("at least one name/keyword is required")
    recorder = recorder if recorder is not None else SoundDeviceRecorder()
    transcriber = transcriber if transcriber is not None else LocalTranscriberAdapter(model=model, device=device, language=language)
    matcher = KeywordMatcher(name_list, threshold=float(threshold))
    duration = max(0.1, float(duration))
    chunk_samples = max(1, int(round(float(chunk_seconds) * int(sample_rate))))

    started = float(clock())
    queued = recorder.record(duration, sample_rate)
    if isinstance(queued, np.ndarray):
        chunks = [
            np.asarray(queued, dtype=np.float32).reshape(-1)[index : index + chunk_samples]
            for index in range(0, int(np.asarray(queued).size), chunk_samples)
        ]
        chunks = [chunk for chunk in chunks if chunk.size]
    else:
        chunks = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in queued]
        chunks = [chunk for chunk in chunks if chunk.size]
    if not chunks:
        chunks = [np.zeros(1, dtype=np.float32)]
    recorded = np.concatenate(chunks).astype(np.float32)

    matches: list[dict[str, object]] = []
    per_name: dict[str, dict[str, object]] = {
        name: {
            "matches": 0, "confirmed": 0, "possible": 0,
            "best_similarity": 0.0, "similarity_sum": 0.0,
        }
        for name in name_list
    }
    transcripts: list[str] = []
    transcribe_seconds = 0.0
    for chunk_index, chunk in enumerate(chunks):
        transcribe_started = float(clock())
        segments = transcriber.transcribe(
            chunk,
            language=language,
            vad_filter=True,
            beam_size=beam_size,
        )
        transcribe_seconds += max(0.0, float(clock()) - transcribe_started)
        text = _segment_text(segments)
        transcripts.append(text)
        found = matcher.find_matches(text, floor=min(float(threshold), POSSIBLE_FLOOR))
        for match in found:
            similarity = float(match.similarity)
            if similarity + 1e-12 >= float(threshold):
                level = "xác nhận"
                per_name[match.keyword]["confirmed"] += 1
            else:
                level = "có thể"
                per_name[match.keyword]["possible"] += 1
            per_name[match.keyword]["matches"] += 1
            per_name[match.keyword]["similarity_sum"] += similarity
            per_name[match.keyword]["best_similarity"] = max(
                float(per_name[match.keyword]["best_similarity"]), similarity
            )
            matches.append(
                {
                    "name": match.keyword,
                    "similarity": round(similarity, 6),
                    "level": level,
                    "matched_text": match.matched_text,
                    "chunk": chunk_index,
                    "timestamp_s": round((chunk_index * chunk_samples) / float(sample_rate), 3),
                }
            )
    elapsed = max(0.0, float(clock()) - started)
    audio_stats = _audio_stats(recorded, sample_rate)
    for name, stats in per_name.items():
        count = int(stats["matches"])
        stats["mean_similarity"] = round(float(stats["similarity_sum"]) / count, 6) if count else 0.0
        stats.pop("similarity_sum", None)
    audio_duration = float(audio_stats["duration_s"])
    report = {
        "status": "MEASURED (diagnostic)",
        "duration_requested_s": round(duration, 3),
        "duration_recorded_s": round(audio_duration, 3),
        "chunk_seconds": round(float(chunk_seconds), 3),
        "chunk_count": len(chunks),
        "sample_rate": int(sample_rate),
        "threshold": round(float(threshold), 3),
        "possible_floor": round(min(float(threshold), POSSIBLE_FLOOR), 3),
        "names": name_list,
        "audio": audio_stats,
        "matches_total": len(matches),
        "confirmed_total": sum(1 for item in matches if item["level"] == "xác nhận"),
        "possible_total": sum(1 for item in matches if item["level"] == "có thể"),
        "per_name": per_name,
        "matches": matches,
        "transcripts": transcripts,
        "elapsed_s": round(elapsed, 6),
        "transcribe_s": round(transcribe_seconds, 6),
        "rtf": round(transcribe_seconds / audio_duration, 6) if audio_duration > 0 else 0.0,
        "rss_mb": _rss_mb(),
    }
    return report


def format_report(report: dict[str, object]) -> str:
    audio = report.get("audio", {})
    lines = [
        "audio-whisper — báo cáo chẩn đoán 2 phút (số liệu thực đo trên máy này)",
        f"- Trạng thái: {report.get('status')}",
        f"- Thời lượng ghi: {report.get('duration_recorded_s')} s / yêu cầu {report.get('duration_requested_s')} s",
        f"- Số đoạn: {report.get('chunk_count')} | RMS: {audio.get('rms_dbfs')} dBFS | "
        f"đỉnh: {audio.get('peak_dbfs')} dBFS | SNR ước lượng: {audio.get('estimated_snr_db')} dB",
        f"- Tỷ lệ im lặng: {audio.get('silence_fraction')} | cắt biên: {audio.get('clipping_fraction')}",
        f"- Tổng khớp: {report.get('matches_total')} (xác nhận: {report.get('confirmed_total')}, "
        f"có thể: {report.get('possible_total')})",
        f"- RTF: {report.get('rtf')} | thời gian xử lý: {report.get('transcribe_s')} s | "
        f"tổng thời gian: {report.get('elapsed_s')} s | RAM: {report.get('rss_mb')} MB",
    ]
    for name, stats in (report.get("per_name") or {}).items():
        lines.append(
            f"  * {name}: matches={stats.get('matches')} confirmed={stats.get('confirmed')} "
            f"possible={stats.get('possible')} best={stats.get('best_similarity')} "
            f"mean={stats.get('mean_similarity')}"
        )
    lines.append("Lưu ý: không có phương pháp nào 'luôn bắt được' giọng nói ồn; đây chỉ là số đo cho lần ghi này.")
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    recorder=None,
    transcriber=None,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="Recording seconds (default 120)")
    parser.add_argument("--names", default="", help="Comma-separated names/keywords to watch")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--language", default="vi")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--model", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", default="", help="Read a WAV file instead of the microphone")
    parser.add_argument("--output", default="", help="Write the numeric report JSON to this path")
    args = parser.parse_args(argv)
    names = parse_keywords(args.names)
    if not names:
        parser.error("--names is required (comma-separated)")
    selected_recorder = recorder
    if selected_recorder is None and args.input:
        selected_recorder = WavRecorder(args.input)
    try:
        report = run_diagnostic(
            args.duration,
            names,
            threshold=args.threshold,
            language=args.language,
            beam_size=args.beam_size,
            recorder=selected_recorder,
            transcriber=transcriber,
            clock=clock,
            model=args.model,
            device=args.device,
        )
    except Exception as exc:
        print(f"audio-whisper diagnose failed: {exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CHUNK_SECONDS",
    "DEFAULT_DURATION",
    "DEFAULT_THRESHOLD",
    "LocalTranscriberAdapter",
    "POSSIBLE_FLOOR",
    "SAMPLE_RATE",
    "SoundDeviceRecorder",
    "WavRecorder",
    "format_report",
    "main",
    "run_diagnostic",
]
