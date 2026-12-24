#!/usr/bin/env python3
"""C8 preset measurement for audio-whisper v4.

The script generates *synthetic* audio only (CC0 / own material); it never
downloads media.  It builds clean speech-like audio (espeak-ng/pico TTS when
installed, otherwise a deterministic tone-modulated speech-like fallback),
20/10/5/0 dB white-noise variants, a Zoom-codec simulation (8 kHz band-limit +
8-bit mu-law; ffmpeg low-bitrate conversion when present), a synthetic
harmonic melody ("music"), and the keyword ``xin chào các bạn`` repeated 30
times.

The measurement grid is VAD on/off x no_speech 0.6/0.95/off x chunk 10/30 s
(2 x 3 x 2 = 12 cells per audio class).  Each cell is transcribed with the real
:class:`audio_whisper.engines.LocalEngine` and a real faster-whisper tiny/base
model when one can be installed/downloaded on the worker guest.  If that is not
possible the script prints ``NOT MEASURED: <reason>`` and validates the grid
plumbing with a fake model in ``--dry-run`` mode.  A dry run is explicitly
labelled and is **not** a measurement.

Results are written below ``--output-dir`` (default:
``$AGENTOS_SCRATCH/measure_presets_v4``) and never into the tracked source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_whisper.capture_pipeline import TranscribeParams  # noqa: E402
from audio_whisper.engines import LocalEngine  # noqa: E402
from audio_whisper.matcher import KeywordMatcher  # noqa: E402

SAMPLE_RATE = 16000
KEYWORD = "xin chào các bạn"
FILLER_A = "hôm nay trời đẹp và mọi người đang nói chuyện"
FILLER_B = "chúng ta cùng theo dõi chương trình buổi tối"
KEYWORD_THRESHOLD = 0.80

VAD_OPTIONS: tuple[tuple[bool, str], ...] = ((True, "on"), (False, "off"))
NO_SPEECH_OPTIONS: tuple[tuple[float, str], ...] = (
    (0.6, "0.6"),
    (0.95, "0.95"),
    (1.0, "off (1.0)"),
)
CHUNK_OPTIONS: tuple[int, ...] = (10, 30)

AUDIO_CLASS_NAMES: tuple[str, ...] = (
    "clean",
    "noise_20db",
    "noise_10db",
    "noise_5db",
    "noise_0db",
    "zoom",
    "music",
    "keyword30",
)

TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


# --------------------------------------------------------------------- audio
def _resample(data: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or data.size == 0:
        return data
    count = max(1, int(round(data.size * target_rate / float(source_rate))))
    old = np.linspace(0.0, 1.0, data.size, endpoint=False, dtype=np.float64)
    new = np.linspace(0.0, 1.0, count, endpoint=False, dtype=np.float64)
    return np.interp(new, old, data).astype(np.float32)


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got {width * 8}-bit")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return _resample(data, rate, SAMPLE_RATE)


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(
        "<i2"
    )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def _synthetic_syllables(text: str, seed: int = 0) -> np.ndarray:
    """Deterministic tone-modulated speech-like fallback (not intelligible)."""
    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    for index, token in enumerate(text.split()):
        duration = int(SAMPLE_RATE * (0.16 + 0.012 * min(len(token), 8)))
        t = np.arange(duration, dtype=np.float32) / SAMPLE_RATE
        f0 = 115.0 + 9.0 * (len(token) % 5) + 3.0 * (index % 3)
        signal = np.zeros_like(t)
        for harmonic, amplitude in ((1, 1.0), (2, 0.45), (3, 0.22), (5, 0.12)):
            signal += amplitude * np.sin(
                2 * math.pi * f0 * harmonic * t + rng.uniform(0, math.pi)
            )
        signal *= 0.65 + 0.35 * np.sin(2 * math.pi * 3.7 * t)
        attack = max(1, int(0.012 * SAMPLE_RATE))
        release = max(1, int(0.035 * SAMPLE_RATE))
        envelope = np.ones(duration, dtype=np.float32)
        envelope[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
        envelope[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)
        signal = signal.astype(np.float32) * envelope
        peak = float(np.max(np.abs(signal))) or 1.0
        pieces.append(signal / peak * 0.24)
        pieces.append(np.zeros(int(0.025 * SAMPLE_RATE), dtype=np.float32))
    return np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)


class Tts:
    """Small espeak-ng/pico cache; falls back to synthetic syllables."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        self.pico = shutil.which("pico2wave")
        self.engine = "espeak-ng" if self.espeak else ("pico2wave" if self.pico else "")
        self._cache: dict[str, np.ndarray] = {}
        self.failures = 0

    def _render(self, text: str) -> np.ndarray | None:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        target = self.workdir / f"tts_{digest}.wav"
        commands: list[list[str]] = []
        if self.espeak:
            commands.append(
                [self.espeak, "-v", "vi", "-s", "165", "-w", str(target), text]
            )
        if self.pico:
            commands.append([self.pico, "-l", "vi-VN", "-w", str(target), text])
        for command in commands:
            try:
                subprocess.run(
                    command,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                )
                if target.is_file() and target.stat().st_size > 44:
                    return _read_wav(target)
            except Exception:
                continue
        return None

    def clip(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text].copy()
        rendered = self._render(text) if self.engine else None
        if rendered is None:
            self.failures += 1
            rendered = _synthetic_syllables(text, seed=abs(hash(text)) % 10_000)
        self._cache[text] = rendered
        return rendered.copy()

    @property
    def generator(self) -> str:
        if self.engine and self.failures == 0:
            return self.engine
        if self.engine and self.failures:
            return f"{self.engine}+synthetic-tone-modulated-speech"
        return "synthetic-tone-modulated-speech"


def _concat_pattern(
    pattern: list[tuple[str, bool]],
    tts: Tts,
    *,
    gap_seconds: float = 0.18,
    seed: int = 0,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    rng = np.random.default_rng(seed)
    pieces: list[np.ndarray] = []
    expected: list[tuple[float, float]] = []
    position = 0
    for text, is_keyword in pattern:
        clip = tts.clip(text)
        start = position / float(SAMPLE_RATE)
        if is_keyword:
            expected.append((start, (position + clip.size) / float(SAMPLE_RATE)))
        pieces.append(clip)
        position += clip.size
        gap = np.zeros(
            int(SAMPLE_RATE * (gap_seconds + rng.uniform(0.0, 0.08))),
            dtype=np.float32,
        )
        pieces.append(gap)
        position += gap.size
    return np.concatenate(pieces).astype(np.float32), expected


def build_clean(tts: Tts, min_seconds: float = 12.0) -> tuple[np.ndarray, list]:
    pattern: list[tuple[str, bool]] = []
    index = 0
    estimated = 0.0
    while estimated < min_seconds:
        if index % 2 == 0:
            pattern.append((FILLER_A if index % 4 == 0 else FILLER_B, False))
            estimated += 1.1
        else:
            pattern.append((KEYWORD, True))
            estimated += 0.9
        index += 1
    return _concat_pattern(pattern, tts, seed=7)


def build_keyword30(tts: Tts) -> tuple[np.ndarray, list]:
    pattern = [(KEYWORD, True)] * 30
    return _concat_pattern(pattern, tts, gap_seconds=0.08, seed=30)


def add_noise(signal: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if rms <= 0:
        return signal.copy()
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=signal.size).astype(np.float32)
    return np.clip(signal + noise, -1.0, 1.0).astype(np.float32)


def zoom_codec(
    signal: np.ndarray, workdir: Path, use_ffmpeg: bool | None = None
) -> tuple[np.ndarray, str]:
    """Resample 8 kHz and apply a low-bitrate codec (ffmpeg if available)."""
    ffmpeg = shutil.which("ffmpeg")
    use_ffmpeg = bool(ffmpeg) if use_ffmpeg is None else use_ffmpeg and bool(ffmpeg)
    if use_ffmpeg:
        source = workdir / "zoom_in.wav"
        target = workdir / "zoom_out.wav"
        write_wav(source, signal)
        try:
            subprocess.run(
                [
                    str(ffmpeg),
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source),
                    "-ar",
                    "8000",
                    "-ac",
                    "1",
                    "-b:a",
                    "16k",
                    str(target),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
            return _read_wav(target), "ffmpeg 8 kHz / 16 kbit/s"
        except Exception:
            pass
    downsampled = _resample(signal, SAMPLE_RATE, 8000)
    kernel = np.ones(5, dtype=np.float32) / 5.0
    downsampled = np.convolve(downsampled, kernel, mode="same").astype(np.float32)
    mu = 255.0
    compressed = np.sign(downsampled) * np.log1p(mu * np.abs(downsampled)) / np.log1p(mu)
    quantised = np.round(compressed * 127.0) / 127.0
    expanded = np.sign(quantised) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantised) - 1.0)
    restored = _resample(expanded.astype(np.float32), 8000, SAMPLE_RATE)
    return np.clip(restored, -1.0, 1.0).astype(np.float32), "8 kHz band-limit + 8-bit mu-law"


def synth_music(duration: float = 12.0, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    count = int(duration * SAMPLE_RATE)
    output = np.zeros(count, dtype=np.float64)
    melody = (261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66)
    note_seconds = 0.45
    note_samples = int(note_seconds * SAMPLE_RATE)
    position = 0
    note_index = 0
    while position < count:
        frequency = melody[note_index % len(melody)]
        length = min(note_samples, count - position)
        t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
        envelope = np.minimum(1.0, t / 0.02) * np.exp(-2.2 * t)
        note = np.zeros(length, dtype=np.float64)
        for harmonic in range(1, 6):
            note += (1.0 / harmonic) * np.sin(
                2 * math.pi * frequency * harmonic * t + rng.uniform(0, 0.4)
            )
        note *= envelope * 0.22
        output[position : position + length] += note
        if note_index % 4 == 0:
            output[position : position + length] += 0.12 * np.sin(
                2 * math.pi * (frequency / 2.0) * t
            ) * np.exp(-1.5 * t)
        click_length = min(int(0.04 * SAMPLE_RATE), length)
        output[position : position + click_length] += (
            0.05 * rng.normal(size=click_length) * np.linspace(1, 0, click_length)
        )
        position += length
        note_index += 1
    peak = float(np.max(np.abs(output))) or 1.0
    return np.clip(output / peak * 0.55, -1.0, 1.0).astype(np.float32)


@dataclass
class SyntheticAudio:
    name: str
    samples: np.ndarray
    expected: list[tuple[float, float]]
    description: str
    generator: str


def build_audio_classes(workdir: Path) -> tuple[list[SyntheticAudio], dict]:
    tts = Tts(workdir / "tts")
    workdir.mkdir(parents=True, exist_ok=True)
    clean, expected = build_clean(tts)
    keyword30, expected30 = build_keyword30(tts)
    zoomed, zoom_method = zoom_codec(clean, workdir)
    music = synth_music()
    classes = [
        SyntheticAudio("clean", clean, expected, "TTS/filler speech with keyword", tts.generator),
        SyntheticAudio(
            "noise_20db", add_noise(clean, 20.0, 20), expected,
            "clean speech + white noise at 20 dB SNR", tts.generator,
        ),
        SyntheticAudio(
            "noise_10db", add_noise(clean, 10.0, 10), expected,
            "clean speech + white noise at 10 dB SNR", tts.generator,
        ),
        SyntheticAudio(
            "noise_5db", add_noise(clean, 5.0, 5), expected,
            "clean speech + white noise at 5 dB SNR", tts.generator,
        ),
        SyntheticAudio(
            "noise_0db", add_noise(clean, 0.0, 0), expected,
            "clean speech + white noise at 0 dB SNR", tts.generator,
        ),
        SyntheticAudio(
            "zoom", zoomed, expected, f"Zoom simulation: {zoom_method}", tts.generator,
        ),
        SyntheticAudio(
            "music", music, [], "synthetic harmonic melody + soft beat", "synthetic-harmonic-melody",
        ),
        SyntheticAudio(
            "keyword30", keyword30, expected30,
            "keyword repeated 30 times (TTS/synthetic)", tts.generator,
        ),
    ]
    for item in classes:
        write_wav(workdir / f"{item.name}.wav", item.samples)
    manifest = {
        "licence": "CC0 / own synthetic material; no downloaded audio",
        "sample_rate": SAMPLE_RATE,
        "tts_engine": tts.generator,
        "tts_failures": tts.failures,
        "zoom_method": zoom_method,
        "classes": {
            item.name: {
                "wav": str(workdir / f"{item.name}.wav"),
                "duration_seconds": round(item.samples.size / SAMPLE_RATE, 3),
                "expected_keyword_occurrences": len(item.expected),
                "description": item.description,
                "generator": item.generator,
            }
            for item in classes
        },
    }
    return classes, manifest


# --------------------------------------------------------------------- model
class DryRunModel:
    """Fake WhisperModel with the real faster-whisper transcribe signature."""

    instances: list["DryRunModel"] = []

    def __init__(self, model_ref, **kwargs):  # noqa: ANN001
        self.model_ref = model_ref
        self.init_kwargs = kwargs
        self.calls: list[dict] = []
        DryRunModel.instances.append(self)

    def transcribe(
        self,
        audio,
        language=None,
        task="transcribe",
        beam_size=5,
        best_of=5,
        patience=1.0,
        length_penalty=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        temperature=(0.0,),
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=True,
        prompt_reset_on_temperature=0.5,
        initial_prompt=None,
        prefix=None,
        suppress_blank=True,
        suppress_tokens=(-1,),
        without_timestamps=False,
        max_initial_timestamp=1.0,
        word_timestamps=False,
        prepend_punctuations="\"'“¿([{-",
        append_punctuations="\"'.。,，!！?？:：”)]}、",
        vad_filter=False,
        vad_parameters=None,
        max_new_tokens=None,
        chunk_length=30,
        clip_timestamps="0",
        hallucination_silence_threshold=None,
        hotwords=None,
        language_detection_threshold=None,
        language_detection_segments=1,
        log_progress=False,
        multilingual=False,
    ):
        self.calls.append(
            {
                "language": language,
                "beam_size": beam_size,
                "temperature": temperature,
                "no_speech_threshold": no_speech_threshold,
                "vad_filter": vad_filter,
                "word_timestamps": word_timestamps,
            }
        )
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = (
            float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
            if samples.size
            else 0.0
        )
        if rms < 1e-4:
            return iter(()), SimpleNamespace(language=language or "vi")
        segment = SimpleNamespace(
            start=0.0,
            end=samples.size / float(SAMPLE_RATE),
            text=KEYWORD,
            avg_logprob=-0.2,
            no_speech_prob=0.05,
            compression_ratio=1.2,
            words=(),
        )
        return iter((segment,)), SimpleNamespace(language=language or "vi")


def make_fake_model_dir(root: Path, name: str = "tiny") -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.bin").write_bytes(b"dry-run fake model")
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def dry_run_engine(output_dir: Path) -> LocalEngine:
    model_dir = make_fake_model_dir(output_dir / "fake-model")
    return LocalEngine(
        "tiny",
        models_dir=model_dir.parent,
        model_factory=DryRunModel,
        device="cpu",
        compute_type="int8",
    )


def real_engine(output_dir: Path, model_name: str) -> LocalEngine:
    try:
        import faster_whisper  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the worker guest
        raise RuntimeError(
            "faster-whisper is not installed in this interpreter/venv"
        ) from exc
    models_dir = output_dir / "models"
    engine = LocalEngine(
        model_name,
        device="cpu",
        compute_type="int8",
        language="vi",
        models_dir=str(models_dir),
        allow_download=True,
    )
    engine.load()
    return engine


# ------------------------------------------------------------------- measure
def grid_cells() -> list[dict]:
    cells = []
    for vad, vad_label in VAD_OPTIONS:
        for no_speech, no_speech_label in NO_SPEECH_OPTIONS:
            for chunk in CHUNK_OPTIONS:
                cells.append(
                    {
                        "vad_filter": vad,
                        "vad_label": vad_label,
                        "no_speech_threshold": no_speech,
                        "no_speech_label": no_speech_label,
                        "chunk_seconds": chunk,
                    }
                )
    return cells


def _window_has_expected(
    expected: list[tuple[float, float]], start: float, end: float
) -> bool:
    for begin, finish in expected:
        midpoint = (begin + finish) / 2.0
        if start <= midpoint < end:
            return True
    return False


def measure_class(
    audio: SyntheticAudio,
    engine: LocalEngine,
    grid: list[dict],
    matcher: KeywordMatcher,
) -> list[dict]:
    results = []
    for cell in grid:
        chunk_seconds = int(cell["chunk_seconds"])
        window_samples = int(chunk_seconds * SAMPLE_RATE)
        windows = 0
        with_segment = 0
        expected_windows = 0
        matched_expected = 0
        false_positive_windows = 0
        hallucination_count = 0
        errors = 0
        sample_texts: list[str] = []
        params = TranscribeParams(
            language="vi",
            beam_size=2,
            temperature=TEMPERATURES,
            no_speech_threshold=float(cell["no_speech_threshold"]),
            vad_filter=bool(cell["vad_filter"]),
            word_timestamps=False,
        )
        for start_sample in range(0, audio.samples.size, window_samples):
            window = audio.samples[start_sample : start_sample + window_samples]
            if window.size == 0:
                continue
            windows += 1
            window_start = start_sample / float(SAMPLE_RATE)
            window_end = (start_sample + window.size) / float(SAMPLE_RATE)
            expected_here = _window_has_expected(audio.expected, window_start, window_end)
            if expected_here:
                expected_windows += 1
            try:
                result = engine.transcribe(window, params=params)
            except Exception as exc:  # keep the grid running; count the failure
                errors += 1
                sample_texts.append(f"[error] {type(exc).__name__}: {exc}"[:300])
                continue
            segments = list(result.segments)
            if segments:
                with_segment += 1
            hallucination_count += sum(
                1 for segment in segments if segment.hallucination_reason
            )
            text = result.match_text or result.text or ""
            if text:
                sample_texts.append(text[:300])
            matched = bool(matcher.find_matches(text))
            if matched and expected_here:
                matched_expected += 1
            elif matched and not expected_here:
                false_positive_windows += 1
        recall = (
            matched_expected / float(expected_windows)
            if expected_windows
            else None
        )
        results.append(
            {
                "class": audio.name,
                **cell,
                "windows": windows,
                "windows_with_segment": with_segment,
                "fraction_with_segment": (
                    with_segment / float(windows) if windows else 0.0
                ),
                "expected_keyword_windows": expected_windows,
                "matched_keyword_windows": matched_expected,
                "recall": recall,
                "false_positive_windows": false_positive_windows,
                "hallucination_count": hallucination_count,
                "errors": errors,
                "sample_texts": sample_texts[:4],
            }
        )
    return results


def _mean(values: list[float]) -> float | None:
    clean = [value for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def aggregate_by_config(
    cells: list[dict], classes: tuple[str, ...] | list[str]
) -> list[dict]:
    selected = [cell for cell in cells if cell["class"] in classes]
    rows = []
    for cell in grid_cells():
        key = (
            cell["vad_filter"],
            cell["no_speech_threshold"],
            cell["chunk_seconds"],
        )
        group = [
            item
            for item in selected
            if (
                item["vad_filter"],
                item["no_speech_threshold"],
                item["chunk_seconds"],
            )
            == key
        ]
        if not group:
            continue
        rows.append(
            {
                **cell,
                "classes": len(group),
                "mean_fraction_with_segment": _mean(
                    [item["fraction_with_segment"] for item in group]
                ),
                "mean_recall": _mean([item["recall"] for item in group]),
                "total_false_positive_windows": sum(
                    item["false_positive_windows"] for item in group
                ),
                "total_hallucinations": sum(
                    item["hallucination_count"] for item in group
                ),
                "total_errors": sum(item["errors"] for item in group),
            }
        )
    return rows


def _best_config(rows: list[dict], *, music: bool = False) -> dict | None:
    if not rows:
        return None

    def score(row: dict) -> tuple:
        if music:
            return (
                -row["total_false_positive_windows"],
                -row["total_hallucinations"],
                -(row["mean_fraction_with_segment"] or 0.0),
                row["no_speech_threshold"],
                row["chunk_seconds"],
                not row["vad_filter"],
            )
        return (
            row["mean_recall"] or 0.0,
            -row["total_false_positive_windows"],
            row["mean_fraction_with_segment"] or 0.0,
            -row["total_hallucinations"],
            -row["no_speech_threshold"],
            -row["chunk_seconds"],
            not row["vad_filter"],
        )

    return max(rows, key=score)


def recommend_presets(cells: list[dict], measured: bool) -> dict:
    groups = {
        "Clear speech": ("clean",),
        "Zoom / noisy speech": (
            "noise_20db",
            "noise_10db",
            "noise_5db",
            "noise_0db",
            "zoom",
        ),
        "Music": ("music",),
    }
    presets = {}
    for name, classes in groups.items():
        rows = aggregate_by_config(cells, classes)
        best = _best_config(rows, music=(name == "Music"))
        if best is None:
            continue
        presets[name] = {
            "vad_filter": bool(best["vad_filter"]),
            "no_speech_threshold": float(best["no_speech_threshold"]),
            "chunk_seconds": int(best["chunk_seconds"]),
            "mean_recall": best["mean_recall"],
            "mean_fraction_with_segment": best["mean_fraction_with_segment"],
            "false_positive_windows": best["total_false_positive_windows"],
            "hallucinations": best["total_hallucinations"],
            "measured": measured,
        }
    if not measured:
        for preset in presets.values():
            preset["note"] = "dry-run plumbing only; NOT A MEASUREMENT"
    return presets


# --------------------------------------------------------------------- output
def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summary_markdown(payload: dict) -> str:
    cells = payload["cells"]
    lines = [
        "# C8 synthetic preset measurement",
        "",
        f"Status: **{payload['measurement']}**",
        f"Mode: `{payload['mode']}`",
    ]
    if payload.get("reason"):
        lines.append(f"Reason: {payload['reason']}")
    lines += [
        f"Model: `{payload['model']}` on `{payload['device']}`",
        f"Audio: {payload['audio_manifest']['licence']}",
        f"TTS: {payload['audio_manifest']['tts_engine']}",
        f"Zoom: {payload['audio_manifest']['zoom_method']}",
        f"Generated: {payload['generated_at']}",
        "",
        "Grid: VAD on/off x no_speech 0.6/0.95/off x chunk 10/30 s "
        f"= {payload['grid']['cells_per_class']} cells per audio class, "
        f"{payload['grid']['total_cells']} cells total.",
        "",
        "## Best cell per audio class",
        "",
        "| class | VAD | no_speech | chunk | windows | segment | recall | FP | halluc. | errors |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in payload["audio_classes"]:
        group = [cell for cell in cells if cell["class"] == name]
        if not group:
            continue
        music = name == "music"
        best = _best_config(
            [
                {
                    **cell,
                    "classes": 1,
                    "mean_fraction_with_segment": cell["fraction_with_segment"],
                    "mean_recall": cell["recall"],
                    "total_false_positive_windows": cell["false_positive_windows"],
                    "total_hallucinations": cell["hallucination_count"],
                    "total_errors": cell["errors"],
                }
                for cell in group
            ],
            music=music,
        )
        assert best is not None
        lines.append(
            f"| {name} | {best['vad_label']} | {best['no_speech_label']} | "
            f"{best['chunk_seconds']} s | {best['windows']} | "
            f"{_fmt(best['mean_fraction_with_segment'])} | "
            f"{_fmt(best['mean_recall'])} | "
            f"{best['total_false_positive_windows']} | "
            f"{best['total_hallucinations']} | {best['total_errors']} |"
        )
    lines += [
        "",
        "## Configuration means",
        "",
        "| VAD | no_speech | chunk | classes | mean segment | mean recall | total FP | halluc. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in aggregate_by_config(cells, payload["audio_classes"]):
        lines.append(
            f"| {row['vad_label']} | {row['no_speech_label']} | "
            f"{row['chunk_seconds']} s | {row['classes']} | "
            f"{_fmt(row['mean_fraction_with_segment'])} | "
            f"{_fmt(row['mean_recall'])} | "
            f"{row['total_false_positive_windows']} | "
            f"{row['total_hallucinations']} |"
        )
    lines += ["", "## Presets", ""]
    if payload["presets"]:
        lines += [
            "| preset | VAD | no_speech | chunk | mean recall | mean segment | FP | halluc. | measured |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, preset in payload["presets"].items():
            lines.append(
                f"| {name} | {'on' if preset['vad_filter'] else 'off'} | "
                f"{preset['no_speech_threshold']:.2f} | "
                f"{preset['chunk_seconds']} s | "
                f"{_fmt(preset['mean_recall'])} | "
                f"{_fmt(preset['mean_fraction_with_segment'])} | "
                f"{preset['false_positive_windows']} | "
                f"{preset['hallucinations']} | {preset['measured']} |"
            )
    else:
        lines.append("No presets could be derived.")
    lines += [
        "",
        "Measurements are synthetic and CPU-only; see `docs/MEASUREMENTS_v4.md` "
        "for limitations.  No claim is made that noisy speech is always caught.",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    output_dir = Path(
        args.output_dir
        or (
            Path(os.environ.get("AGENTOS_SCRATCH", tempfile.gettempdir()))
            / "measure_presets_v4"
        )
    ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    started = time.time()
    audio_classes, manifest = build_audio_classes(audio_dir)
    grid = grid_cells()
    requested = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if getattr(args, "classes", None)
        else list(AUDIO_CLASS_NAMES)
    )
    unknown = sorted(set(requested) - set(AUDIO_CLASS_NAMES))
    if unknown:
        raise SystemExit(f"unknown audio class(es): {', '.join(unknown)}")
    selected_audio = [item for item in audio_classes if item.name in requested]

    reason = ""
    mode = "dry-run" if args.dry_run else "real"
    engine = None
    if args.dry_run:
        status = "NOT MEASURED (dry-run, fake model, plumbing only)"
        reason = "--dry-run requested: fake model validates grid plumbing; NOT A MEASUREMENT"
        print(f"NOT MEASURED: {reason}")
        engine = dry_run_engine(output_dir)
    else:
        try:
            engine = real_engine(output_dir, args.model)
            status = "MEASURED"
            print(f"MEASURED: using faster-whisper {args.model} on CPU/int8")
        except Exception as exc:
            status = "NOT MEASURED"
            reason = f"{type(exc).__name__}: {exc}"
            print(f"NOT MEASURED: {reason}")
            print("Running --dry-run fake model to validate grid plumbing (NOT A MEASUREMENT)")
            engine = dry_run_engine(output_dir)
            mode = "dry-run"

    matcher = KeywordMatcher([KEYWORD], threshold=KEYWORD_THRESHOLD)
    cells: list[dict] = []
    try:
        for audio in selected_audio:
            print(f"[{audio.name}] {len(audio.expected)} expected keyword occurrence(s)")
            cells.extend(measure_class(audio, engine, grid, matcher))
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        status = "NOT MEASURED"
        reason = f"{type(exc).__name__}: {exc}"
        print(f"NOT MEASURED: {reason}")

    if status == "MEASURED" and cells and all(
        cell["windows"] > 0 and cell["errors"] >= cell["windows"] for cell in cells
    ):
        status = "NOT MEASURED"
        reason = "every window failed transcription"

    measured = status == "MEASURED"
    presets = recommend_presets(cells, measured) if cells else {}
    payload = {
        "measurement": status,
        "mode": mode,
        "reason": reason,
        "model": args.model,
        "device": "cpu/int8",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - started, 2),
        "keyword": KEYWORD,
        "keyword_threshold": KEYWORD_THRESHOLD,
        "grid": {
            "vad": [value for value, _ in VAD_OPTIONS],
            "no_speech": [value for value, _ in NO_SPEECH_OPTIONS],
            "no_speech_labels": [label for _, label in NO_SPEECH_OPTIONS],
            "chunk_seconds": list(CHUNK_OPTIONS),
            "cells_per_class": len(grid),
            "total_cells": len(grid) * len(selected_audio),
        },
        "audio_classes": [item.name for item in selected_audio],
        "audio_manifest": manifest,
        "cells": cells,
        "presets": presets,
        "notes": (
            "Synthetic audio only.  CPU tiny/base model; not large-v3-turbo, "
            "not Windows/GTX 1080 Ti.  Dry-run cells are plumbing checks, not "
            "measurements.  No claim that noisy speech is always caught."
        ),
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "audio_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = summary_markdown(payload)
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"Wrote {output_dir / 'results.json'}")
    print(f"Wrote {output_dir / 'summary.md'}")
    print(f"Status: {status}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use a fake model to validate the grid; NOT a measurement",
    )
    parser.add_argument("--model", default="tiny", help="faster-whisper model (tiny/base)")
    parser.add_argument(
        "--output-dir",
        "--out",
        dest="output_dir",
        default=None,
        help="output directory (default: $AGENTOS_SCRATCH/measure_presets_v4)",
    )
    parser.add_argument(
        "--classes",
        default=None,
        help="comma-separated subset of audio classes (default: all)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
