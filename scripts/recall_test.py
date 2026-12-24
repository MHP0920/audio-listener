#!/usr/bin/env python3
"""Measure repeated-word recall for each decoder configuration.

This is a measurement tool, not a claim.  If faster-whisper or a model is not
available it writes ``NOT MEASURED`` (honest) instead of inventing a number.

Examples:
    python3 scripts/recall_test.py --help
    python3 scripts/recall_test.py --models tiny --audio repeated.wav \
        --word "dinh" --repeats 12 --out recall.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    name: str
    condition_on_previous_text: bool
    vad_filter: bool
    word_timestamps: bool
    no_speech_threshold: float
    log_prob_threshold: float
    compression_ratio_threshold: float


CONFIGS: tuple[Config, ...] = (
    Config(
        name="v2-defaults",
        condition_on_previous_text=True,
        vad_filter=True,
        word_timestamps=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    ),
    Config(
        name="v3-gapless",
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=True,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    ),
    Config(
        name="v3-sensitive",
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=True,
        no_speech_threshold=0.85,
        log_prob_threshold=-1.5,
        compression_ratio_threshold=3.0,
    ),
    Config(
        name="v3-light-vad",
        condition_on_previous_text=False,
        vad_filter=True,
        word_timestamps=True,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
    ),
)


def _not_measured(note: str, models: list[str], out: Path | None) -> int:
    payload = {
        "status": "NOT MEASURED",
        "reason": note,
        "models": models,
        "configs": [asdict(config) for config in CONFIGS],
        "results": [],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(f"NOT MEASURED: {note}")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


def _load_model(name: str):
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    return WhisperModel(name, device="cpu", compute_type="int8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure repeated-word recall per decoder configuration."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["tiny"],
        metavar="NAME",
        help="faster-whisper model names to try (default: tiny; base is allowed).",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        help="WAV file containing the repeated word; required for a measurement.",
    )
    parser.add_argument(
        "--word",
        default="dinh",
        help="Word/phrase whose occurrences are counted (default: dinh).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=0,
        help="How many times the word was actually spoken (0 = unknown).",
    )
    parser.add_argument(
        "--language", default="vi", help="Language code (default: vi)."
    )
    parser.add_argument(
        "--out", type=Path, help="Write a JSON report to this path."
    )
    args = parser.parse_args(argv)

    if not args.audio:
        return _not_measured(
            "no --audio file supplied; nothing can be measured", args.models, args.out
        )
    if not args.audio.is_file():
        return _not_measured(
            f"audio file not found: {args.audio}", args.models, args.out
        )
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        return _not_measured(
            "faster-whisper is not installed; install requirements-gpu.txt/"
            "requirements.txt to measure",
            args.models,
            args.out,
        )

    results = []
    for model_name in args.models or ["tiny"]:
        try:
            model = _load_model(model_name)
        except Exception as exc:
            return _not_measured(
                f"model {model_name!r} could not be downloaded/loaded: {exc}",
                args.models,
                args.out,
            )
        for config in CONFIGS:
            try:
                segments, _info = model.transcribe(
                    str(args.audio),
                    language=args.language,
                    beam_size=2,
                    condition_on_previous_text=config.condition_on_previous_text,
                    temperature=0.0,
                    no_speech_threshold=config.no_speech_threshold,
                    log_prob_threshold=config.log_prob_threshold,
                    compression_ratio_threshold=config.compression_ratio_threshold,
                    vad_filter=config.vad_filter,
                    word_timestamps=config.word_timestamps,
                )
                text = " ".join(str(getattr(segment, "text", "")) for segment in segments)
            except Exception as exc:
                results.append(
                    {
                        "model": model_name,
                        "config": config.name,
                        "error": str(exc),
                        "detected": None,
                        "recall": None,
                    }
                )
                continue
            detected = text.casefold().count(args.word.casefold())
            recall = (
                min(1.0, detected / float(args.repeats)) if args.repeats > 0 else None
            )
            results.append(
                {
                    "model": model_name,
                    "config": config.name,
                    "detected": detected,
                    "expected": args.repeats or None,
                    "recall": recall,
                    "text": text,
                }
            )
    payload = {
        "status": "MEASURED",
        "reason": "",
        "models": args.models,
        "audio": str(args.audio),
        "word": args.word,
        "expected": args.repeats or None,
        "configs": [asdict(config) for config in CONFIGS],
        "results": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
