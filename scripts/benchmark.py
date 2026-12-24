#!/usr/bin/env python3
"""Benchmark faster-whisper models on this machine.

Reports real-time factor (RTF = processing_time / audio_duration) per model.
Accuracy (WER/CER) is only reported when *reference transcripts are supplied*
(``clip.wav`` next to ``clip.txt``).  No accuracy claim is made otherwise.

``--help`` works with only the standard library installed.  Real runs need
faster-whisper/ctranslate2 and an installed model (``python3 -m
audio_whisper.models install NAME``).

Test audio: Google FLEURS ``vi_vn`` is CC-BY-4.0 (attribution required,
commercial use allowed).  ``--download-fleurs N`` uses the optional
``datasets`` package and writes clips only to the scratch/output directory you
choose.  VIVOS is CC-BY-NC-SA and is deliberately not used.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from audio_whisper import models as model_registry
except Exception:  # pragma: no cover - allows --help from odd cwd
    model_registry = None  # type: ignore[assignment]

FLEURS_LICENSE = (
    "Google FLEURS vi_vn — CC-BY-4.0. Cite: Conneau et al., FLEURS: "
    "Few-shot Learning Evaluation of Universal Representations of Speech."
)


@dataclass
class ClipResult:
    audio: str
    audio_seconds: float
    processing_seconds: float
    rtf: float
    text: str
    reference: str | None = None
    wer: float | None = None
    cer: float | None = None


@dataclass
class ModelResult:
    model: str
    device: str
    compute_type: str
    clips: list[ClipResult]
    audio_seconds: float
    processing_seconds: float
    rtf: float
    mean_rtf: float
    wer: float | None = None
    cer: float | None = None
    note: str = ""


def compute_rtf(processing_seconds: float, audio_seconds: float) -> float:
    if audio_seconds <= 0:
        return float("inf")
    return max(0.0, float(processing_seconds)) / float(audio_seconds)


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance over tokens/characters (no external deps)."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (0 if ref_item == hyp_item else 1)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


_METRIC_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_METRIC_SPACE = re.compile(r"\s+", re.UNICODE)


def normalise_for_metric(text: str) -> str:
    """Lowercase and remove punctuation before WER/CER (diacritics kept)."""
    return _METRIC_SPACE.sub(
        " ", _METRIC_PUNCT.sub(" ", str(text).casefold())
    ).strip()


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = normalise_for_metric(reference).split()
    hyp_words = normalise_for_metric(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return edit_distance(ref_words, hyp_words) / len(ref_words)


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref_chars = list(normalise_for_metric(reference).replace(" ", ""))
    hyp_chars = list(normalise_for_metric(hypothesis).replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return edit_distance(ref_chars, hyp_chars) / len(ref_chars)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return frames / float(rate) if rate else 0.0


def discover_clips(audio_dir: Path) -> list[tuple[Path, Path | None]]:
    clips: list[tuple[Path, Path | None]] = []
    for path in sorted(audio_dir.glob("*.wav")):
        reference = path.with_suffix(".txt")
        other = path.with_suffix(".lab")
        clips.append(
            (
                path,
                reference
                if reference.is_file()
                else (other if other.is_file() else None),
            )
        )
    return clips


def download_fleurs(limit: int, destination: Path) -> list[tuple[Path, Path | None]]:
    """Download a few FLEURS vi_vn samples (explicit opt-in flag only)."""
    try:
        from datasets import Audio, load_dataset  # type: ignore[import-not-found]
    except Exception as exc:
        raise SystemExit(
            "The optional 'datasets' package is required for --download-fleurs: "
            "pip install datasets"
        ) from exc
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except Exception as exc:
        raise SystemExit(
            "soundfile is required for --download-fleurs: pip install soundfile"
        ) from exc
    destination.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "google/fleurs", "vi_vn", split="test", streaming=True
    )
    # Newer datasets versions need torchcodec to decode Audio automatically,
    # which is a large optional dependency.  Read the raw bytes instead.
    try:
        dataset = dataset.cast_column("audio", Audio(decode=False))
    except Exception:
        pass
    clips: list[tuple[Path, Path | None]] = []
    for index, sample in enumerate(dataset):
        if index >= limit:
            break
        audio_path = destination / f"fleurs_vi_{index:03d}.wav"
        text_path = audio_path.with_suffix(".txt")
        audio = sample["audio"]
        if isinstance(audio, dict) and audio.get("bytes"):
            array, rate = sf.read(io.BytesIO(audio["bytes"]))
        elif isinstance(audio, dict) and audio.get("path"):
            array, rate = sf.read(audio["path"])
        else:
            raise SystemExit(f"Unsupported FLEURS audio payload: {type(audio)}")
        sf.write(str(audio_path), array, rate)
        text = (
            sample.get("transcription")
            or sample.get("raw_transcription")
            or sample.get("text")
            or ""
        )
        text_path.write_text(str(text), encoding="utf-8")
        clips.append((audio_path, text_path))
    return clips


def benchmark_model(
    model_name: str,
    clips: list[tuple[Path, Path | None]],
    *,
    device: str,
    compute_type: str,
    language: str,
    models_dir: str | None,
    allow_download: bool,
    beam_size: int,
    vad_filter: bool,
) -> ModelResult:
    from audio_whisper.engines import LocalEngine

    engine = LocalEngine(
        model_name,
        device=device,
        compute_type=compute_type,
        language=language,
        models_dir=models_dir,
        allow_download=allow_download,
        beam_size=beam_size,
        vad_filter=vad_filter,
    )
    engine.load()
    results: list[ClipResult] = []
    total_audio = 0.0
    total_processing = 0.0
    all_ref: list[str] = []
    all_hyp: list[str] = []
    for audio_path, reference_path in clips:
        duration = wav_duration(audio_path)
        started = time.perf_counter()
        result = engine.transcribe(str(audio_path))
        elapsed = time.perf_counter() - started
        text = result.text
        reference = (
            reference_path.read_text(encoding="utf-8").strip()
            if reference_path is not None
            else None
        )
        wer = word_error_rate(reference, text) if reference else None
        cer = character_error_rate(reference, text) if reference else None
        if reference:
            all_ref.append(reference)
            all_hyp.append(text)
        total_audio += duration
        total_processing += elapsed
        results.append(
            ClipResult(
                audio=audio_path.name,
                audio_seconds=round(duration, 3),
                processing_seconds=round(elapsed, 3),
                rtf=round(compute_rtf(elapsed, duration), 4),
                text=text,
                reference=reference,
                wer=round(wer, 4) if wer is not None else None,
                cer=round(cer, 4) if cer is not None else None,
            )
        )
    rtf = compute_rtf(total_processing, total_audio)
    mean_rtf = (
        statistics.fmean(clip.rtf for clip in results) if results else float("inf")
    )
    return ModelResult(
        model=model_name,
        device=device,
        compute_type=compute_type,
        clips=results,
        audio_seconds=round(total_audio, 3),
        processing_seconds=round(total_processing, 3),
        rtf=round(rtf, 4),
        mean_rtf=round(mean_rtf, 4),
        wer=(
            round(word_error_rate(" ".join(all_ref), " ".join(all_hyp)), 4)
            if all_ref
            else None
        ),
        cer=(
            round(character_error_rate(" ".join(all_ref), " ".join(all_hyp)), 4)
            if all_ref
            else None
        ),
    )


def default_selection() -> tuple[str, str, str, str]:
    if model_registry is None:
        return "small", "cpu", "int8", "faster-whisper is not installed"
    selection = model_registry.recommend()
    return (
        selection.model,
        selection.device,
        selection.compute_type,
        selection.reason,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Measure faster-whisper real-time factor (RTF) on this machine. "
            "Accuracy is reported only for clips with .txt references."
        ),
        epilog=(
            "Test audio: " + FLEURS_LICENSE + " VIVOS (NC) is not used. "
            "Windows behaviour is NOT_LIVE_VERIFIED."
        ),
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model names (default: the recommended model).",
    )
    parser.add_argument(
        "--audio-dir",
        default="",
        help="Directory of *.wav files (optional .txt references).",
    )
    parser.add_argument(
        "--download-fleurs",
        type=int,
        default=0,
        metavar="N",
        help="Download N FLEURS vi_vn test clips (CC-BY-4.0; needs datasets).",
    )
    parser.add_argument(
        "--fleurs-dir",
        default="",
        help="Where to store downloaded FLEURS clips (default: ./fleurs_vi_vn).",
    )
    parser.add_argument("--language", default="vi")
    parser.add_argument("--device", default="", choices=["", "cpu", "cuda"])
    parser.add_argument(
        "--compute-type",
        default="",
        help="int8, int8_float16, float16 … (default: per-device recommendation)",
    )
    parser.add_argument("--models-dir", default=None)
    parser.add_argument(
        "--install-missing",
        action="store_true",
        help="Allow the benchmark to download missing models (explicit).",
    )
    parser.add_argument("--beam-size", type=int, default=2)
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable the VAD filter (not recommended).",
    )
    parser.add_argument(
        "--json",
        default="",
        help="Write the full JSON report to this path ('-' for stdout).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    model_name, device, compute_type, reason = default_selection()
    device = args.device or device
    compute_type = args.compute_type or compute_type
    requested_models = [
        item.strip() for item in args.models.split(",") if item.strip()
    ] or [model_name]
    print(f"Recommended: {model_name} on {device}/{compute_type} — {reason}")

    clips: list[tuple[Path, Path | None]] = []
    if args.download_fleurs:
        destination = Path(args.fleurs_dir or "fleurs_vi_vn").expanduser()
        print(f"Downloading {args.download_fleurs} FLEURS vi_vn clips to {destination}")
        print(FLEURS_LICENSE)
        clips = download_fleurs(args.download_fleurs, destination)
    elif args.audio_dir:
        audio_dir = Path(args.audio_dir).expanduser()
        if not audio_dir.is_dir():
            print(f"error: audio directory not found: {audio_dir}", file=sys.stderr)
            return 2
        clips = discover_clips(audio_dir)
    if not clips:
        print(
            "No audio clips. Provide --audio-dir DIR with .wav files or "
            "--download-fleurs N. Accuracy claims require .txt references.",
            file=sys.stderr,
        )
        return 2

    reports: list[ModelResult] = []
    failures = 0
    for name in requested_models:
        try:
            result = benchmark_model(
                name,
                clips,
                device=device,
                compute_type=compute_type,
                language=args.language,
                models_dir=args.models_dir,
                allow_download=args.install_missing,
                beam_size=args.beam_size,
                vad_filter=not args.no_vad,
            )
        except Exception as exc:
            failures += 1
            print(f"{name}: FAILED — {exc}", file=sys.stderr)
            continue
        reports.append(result)
        accuracy = (
            f" WER {result.wer:.2%} CER {result.cer:.2%}"
            if result.wer is not None
            else " WER n/a (no references)"
        )
        print(
            f"{name:20s} {device:4s} {compute_type:12s} "
            f"audio {result.audio_seconds:7.2f}s  "
            f"proc {result.processing_seconds:7.2f}s  "
            f"RTF {result.rtf:5.3f}  xRT {1/result.rtf if result.rtf else 0:5.2f}"
            + accuracy
        )

    if args.json:
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "language": args.language,
            "recommendation": reason,
            "fleurs_license": FLEURS_LICENSE,
            "models": [asdict(report) for report in reports],
        }
        encoded = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.json == "-":
            print(encoded)
        else:
            Path(args.json).write_text(encoded + "\n", encoding="utf-8")
            print(f"JSON report written to {args.json}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
