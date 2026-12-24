"""Automatic alias/template generation (Mission E, item 5).

Multi-voice / multi-speed espeak-ng TTS utterances are pushed through the
noisy ASR, mis-hearings become candidate aliases, and candidates are kept only
when adding them does not increase false positives on TUNE.  The kept aliases
are then confirmed on HELD-OUT without tuning on it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .matcher import (
    KeywordMatcher,
    KeywordSpec,
    make_keyword_spec,
    normalize,
    phonetic_phrase_score,
)

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16000
TTS_VOICES = ("vi", "vi-vn-x-central", "vi-vn-x-south")
TTS_SPEEDS = (135, 160, 180)


def tts_available() -> bool:
    return shutil.which("espeak-ng") is not None or shutil.which("espeak") is not None


def synthesize_variant(text: str, path: str | Path, *, voice: str = "vi", speed: int = 150) -> Path | None:
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if executable is None:
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [executable, "-v", str(voice), "-s", str(int(speed)), "-w", str(target), str(text)],
            check=True,
            capture_output=True,
            timeout=20,
        )
    except Exception as exc:
        logger.warning("espeak synthesis failed (%s, %s): %s", voice, speed, exc)
        return None
    return target if target.is_file() else None


def synthesize_variants(
    text: str,
    out_dir: str | Path,
    *,
    voices: Sequence[str] = TTS_VOICES,
    speeds: Sequence[int] = TTS_SPEEDS,
    limit: int | None = None,
) -> list[dict[str, object]]:
    variants: list[dict[str, object]] = []
    if not tts_available():
        return variants
    root = Path(out_dir)
    for voice_index, voice in enumerate(voices):
        for speed_index, speed in enumerate(speeds):
            if limit is not None and len(variants) >= int(limit):
                return variants
            slug = f"{voice_index}_{speed}_{speed_index}".replace("-", "_")
            path = root / f"tts_{slug}.wav"
            created = synthesize_variant(text, path, voice=voice, speed=speed)
            if created is not None:
                variants.append({"wav": str(created), "voice": voice, "speed": int(speed)})
    return variants


def read_wav(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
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
        duration = data.size / float(rate)
        length = max(1, int(round(duration * sample_rate)))
        data = np.interp(
            np.linspace(0.0, 1.0, num=length, endpoint=False),
            np.linspace(0.0, 1.0, num=data.size, endpoint=False),
            data,
        ).astype(np.float32)
    return data.astype(np.float32)


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes((data * 32767.0).astype("<i2").tobytes())
    return target


def add_noise(samples: np.ndarray, *, seed: int = 0, snr_db: float = 0.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    clean = np.asarray(samples, dtype=np.float32).reshape(-1)
    if clean.size == 0:
        return clean
    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal(clean.size).astype(np.float32)
    room = np.convolve(white, np.ones(16, dtype=np.float32) / 16.0, mode="same")
    keyboard = np.zeros(clean.size, dtype=np.float32)
    clicks = max(1, int(round(clean.size / float(sample_rate) * 2.0)))
    for _ in range(clicks):
        position = int(rng.integers(0, max(1, clean.size - 400)))
        burst = rng.standard_normal(320).astype(np.float32) * np.exp(-np.arange(320, dtype=np.float32) / 60.0)
        keyboard[position : position + burst.size] += burst
    noise = 0.7 * room + 0.3 * keyboard
    clean_power = float(np.mean(np.square(clean))) or 1e-9
    noise_power = float(np.mean(np.square(noise))) or 1e-9
    target_power = clean_power / (10.0 ** (float(snr_db) / 10.0))
    mixed = clean + noise * float(np.sqrt(target_power / noise_power))
    return np.clip(mixed, -1.0, 1.0).astype(np.float32)


def _best_mishearing_window(target: str, hypothesis: str) -> tuple[str, float]:
    target_tokens = target.split()
    hypothesis_tokens = hypothesis.split()
    size = len(target_tokens)
    if not target_tokens or not hypothesis_tokens:
        return "", 0.0
    best_score = 0.0
    best_window = ""
    if len(hypothesis_tokens) >= size:
        for index in range(0, len(hypothesis_tokens) - size + 1):
            window = " ".join(hypothesis_tokens[index : index + size])
            score = phonetic_phrase_score(target, window)
            if score > best_score:
                best_score = score
                best_window = window
    return best_window, best_score


def collect_mishearings(
    transcribe: Callable[[np.ndarray], str],
    text: str,
    out_dir: str | Path,
    *,
    tts_paths: Sequence[str | Path] | None = None,
    variants: Sequence[Mapping[str, object]] | None = None,
    voices: Sequence[str] = TTS_VOICES,
    speeds: Sequence[int] = TTS_SPEEDS,
    snr_db: float = 0.0,
    seed: int = 0,
    floor: float = 0.50,
    ceiling: float = 0.995,
) -> dict[str, object]:
    """Run TTS variants through noisy ASR and collect mis-hearings as aliases."""
    if variants is None:
        if tts_paths is not None:
            variants = [{"wav": str(path)} for path in tts_paths]
        else:
            variants = synthesize_variants(
                text, out_dir, voices=voices, speeds=speeds,
                limit=max(1, len(voices) * len(speeds)),
            )
    if not variants:
        return {
            "status": "NOT_MEASURED: espeak-ng/espeak not installed or no TTS variants",
            "variants_tested": 0,
            "candidates": [],
        }
    counts: dict[str, dict[str, object]] = {}
    variants_tested = 0
    hypotheses: list[str] = []
    for index, variant in enumerate(variants):
        wav_path = variant.get("wav") if isinstance(variant, Mapping) else variant
        try:
            audio = read_wav(wav_path)
        except Exception as exc:
            logger.warning("could not read TTS variant %s: %s", wav_path, exc)
            continue
        noisy = add_noise(audio, seed=int(seed) + index, snr_db=snr_db)
        try:
            hypothesis = str(transcribe(noisy) or "").strip()
        except Exception as exc:
            logger.warning("ASR failed for alias variant %s: %s", wav_path, exc)
            continue
        variants_tested += 1
        hypotheses.append(hypothesis)
        window, score = _best_mishearing_window(text, hypothesis)
        if not window:
            continue
        if score + 1e-12 < floor or score >= ceiling:
            continue
        if " ".join(window.split()).casefold() == " ".join(str(text).split()).casefold():
            continue
        entry = counts.setdefault(
            window,
            {"alias": window, "count": 0, "best_score": 0.0, "hypotheses": []},
        )
        entry["count"] = int(entry["count"]) + 1
        entry["best_score"] = round(max(float(entry["best_score"]), float(score)), 6)
        if hypothesis not in entry["hypotheses"]:
            entry["hypotheses"].append(hypothesis)
    candidates = sorted(
        counts.values(),
        key=lambda item: (-int(item["count"]), -float(item["best_score"]), str(item["alias"])),
    )
    return {
        "status": "MEASURED (espeak-ng TTS)" if variants_tested else "NOT_MEASURED: no variant transcribed",
        "variants_tested": variants_tested,
        "candidates": candidates,
        "hypotheses": hypotheses,
    }


def _false_positive_count(spec: KeywordSpec, texts: Sequence[str], threshold: float) -> int:
    matcher = KeywordMatcher(specs=[spec], threshold=threshold)
    count = 0
    for text in texts:
        if matcher.find_matches(str(text or "")):
            count += 1
    return count


def _recall_count(spec: KeywordSpec, texts: Sequence[str], threshold: float) -> int:
    matcher = KeywordMatcher(specs=[spec], threshold=threshold)
    return sum(1 for text in texts if matcher.find_matches(str(text or "")))


def filter_aliases_on_tune(
    target: str,
    candidates: Sequence[str | Mapping[str, object]],
    positive_texts: Sequence[str],
    negative_texts: Sequence[str],
    *,
    threshold: float = 0.80,
    base_aliases: Sequence[str] = (),
) -> dict[str, object]:
    """Greedily keep candidate aliases that do not raise TUNE false positives."""
    base_spec = make_keyword_spec(target)
    base_aliases = tuple(base_aliases)
    spec = KeywordSpec(
        text=base_spec.text,
        aliases=base_aliases,
        partial_syllables=base_spec.partial_syllables,
        partial_mode=base_spec.partial_mode,
        proper_name=base_spec.proper_name,
        threshold=base_spec.threshold,
        is_proper_name=base_spec.is_proper_name,
    )
    base_fp = _false_positive_count(spec, negative_texts, threshold)
    base_recall = _recall_count(spec, positive_texts, threshold)
    kept: list[str] = []
    rejected: list[dict[str, object]] = []
    current_aliases = list(base_aliases)
    current_fp = base_fp
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            alias = str(candidate.get("alias") or candidate.get("text") or "").strip()
            evidence = dict(candidate)
        else:
            alias = str(candidate or "").strip()
            evidence = {"alias": alias}
        if not alias or normalize(alias) == normalize(target) or alias in current_aliases:
            continue
        trial_spec = KeywordSpec(
            text=base_spec.text,
            aliases=tuple(current_aliases + [alias]),
            partial_syllables=base_spec.partial_syllables,
            partial_mode=base_spec.partial_mode,
            proper_name=base_spec.proper_name,
            threshold=base_spec.threshold,
            is_proper_name=base_spec.is_proper_name,
        )
        trial_fp = _false_positive_count(trial_spec, negative_texts, threshold)
        if trial_fp > current_fp:
            rejected.append(
                {
                    "alias": alias,
                    "reason": "raises_tune_false_positives",
                    "tune_fp_without": current_fp,
                    "tune_fp_with": trial_fp,
                    "evidence": evidence,
                }
            )
            continue
        current_aliases.append(alias)
        current_fp = trial_fp
        kept.append(alias)
    final_spec = KeywordSpec(
        text=base_spec.text,
        aliases=tuple(current_aliases),
        partial_syllables=base_spec.partial_syllables,
        partial_mode=base_spec.partial_mode,
        proper_name=base_spec.proper_name,
        threshold=base_spec.threshold,
        is_proper_name=base_spec.is_proper_name,
    )
    return {
        "target": target,
        "kept": kept,
        "rejected": rejected,
        "tune_fp_before": base_fp,
        "tune_fp_after": current_fp,
        "tune_recall_before": base_recall,
        "tune_recall_after": _recall_count(final_spec, positive_texts, threshold),
        "tune_positive_count": len(positive_texts),
        "tune_negative_count": len(negative_texts),
    }


def confirm_aliases_on_heldout(
    target: str,
    aliases: Sequence[str],
    positive_texts: Sequence[str],
    negative_texts: Sequence[str],
    *,
    threshold: float = 0.80,
    base_aliases: Sequence[str] = (),
) -> dict[str, object]:
    """Confirm kept aliases on HELD-OUT without changing the TUNE decision."""
    base_spec = make_keyword_spec(target)
    base_fp = _false_positive_count(
        KeywordSpec(text=base_spec.text, aliases=tuple(base_aliases),
                    partial_syllables=base_spec.partial_syllables,
                    partial_mode=base_spec.partial_mode,
                    proper_name=base_spec.proper_name,
                    threshold=base_spec.threshold,
                    is_proper_name=base_spec.is_proper_name),
        negative_texts,
        threshold,
    )
    base_recall = _recall_count(
        KeywordSpec(text=base_spec.text, aliases=tuple(base_aliases),
                    partial_syllables=base_spec.partial_syllables,
                    partial_mode=base_spec.partial_mode,
                    proper_name=base_spec.proper_name,
                    threshold=base_spec.threshold,
                    is_proper_name=base_spec.is_proper_name),
        positive_texts,
        threshold,
    )
    confirmed: list[str] = []
    rejected: list[dict[str, object]] = []
    current = list(base_aliases)
    current_fp = base_fp
    for alias in aliases:
        trial_spec = KeywordSpec(
            text=base_spec.text,
            aliases=tuple(current + [alias]),
            partial_syllables=base_spec.partial_syllables,
            partial_mode=base_spec.partial_mode,
            proper_name=base_spec.proper_name,
            threshold=base_spec.threshold,
            is_proper_name=base_spec.is_proper_name,
        )
        trial_fp = _false_positive_count(trial_spec, negative_texts, threshold)
        if trial_fp > current_fp:
            rejected.append(
                {
                    "alias": alias,
                    "reason": "raises_heldout_false_positives",
                    "heldout_fp_without": current_fp,
                    "heldout_fp_with": trial_fp,
                }
            )
            continue
        current.append(alias)
        current_fp = trial_fp
        confirmed.append(alias)
    final_spec = KeywordSpec(
        text=base_spec.text,
        aliases=tuple(current),
        partial_syllables=base_spec.partial_syllables,
        partial_mode=base_spec.partial_mode,
        proper_name=base_spec.proper_name,
        threshold=base_spec.threshold,
        is_proper_name=base_spec.is_proper_name,
    )
    return {
        "target": target,
        "input_aliases": list(aliases),
        "confirmed": confirmed,
        "rejected": rejected,
        "heldout_fp_before": base_fp,
        "heldout_fp_after": current_fp,
        "heldout_recall_before": base_recall,
        "heldout_recall_after": _recall_count(final_spec, positive_texts, threshold),
        "heldout_positive_count": len(positive_texts),
        "heldout_negative_count": len(negative_texts),
    }


def generate_aliases(
    targets: Sequence[str],
    transcribe: Callable[[np.ndarray], str],
    tune_positives: Mapping[str, Sequence[str]],
    tune_negatives: Sequence[str],
    heldout_positives: Mapping[str, Sequence[str]],
    heldout_negatives: Sequence[str],
    out_dir: str | Path,
    *,
    threshold: float = 0.80,
    snr_db: float = 0.0,
    seed: int = 0,
    voices: Sequence[str] = TTS_VOICES,
    speeds: Sequence[int] = TTS_SPEEDS,
    output_path: str | Path | None = None,
) -> dict[str, object]:
    """Full alias pipeline: TTS -> noisy ASR -> TUNE filter -> HELD-OUT confirm."""
    root = Path(out_dir)
    per_target: dict[str, object] = {}
    for target in targets:
        safe = "".join(ch if ch.isalnum() else "_" for ch in target)[:40]
        digest = hashlib.sha1(target.encode("utf-8")).hexdigest()[:8]
        tts_dir = root / f"{safe}_{digest}"
        collected = collect_mishearings(
            transcribe,
            target,
            tts_dir,
            voices=voices,
            speeds=speeds,
            snr_db=snr_db,
            seed=seed,
        )
        candidates = [item["alias"] for item in collected.get("candidates", [])]
        tune = filter_aliases_on_tune(
            target,
            candidates,
            tune_positives.get(target, ()),
            tune_negatives,
            threshold=threshold,
        )
        heldout = confirm_aliases_on_heldout(
            target,
            tune["kept"],
            heldout_positives.get(target, ()),
            heldout_negatives,
            threshold=threshold,
        )
        per_target[target] = {
            "collection": {
                "status": collected.get("status", ""),
                "variants_tested": collected.get("variants_tested", 0),
                "candidate_count": len(candidates),
                "candidates": collected.get("candidates", []),
            },
            "tune_filter": tune,
            "heldout_confirm": heldout,
            "approved_aliases": heldout["confirmed"],
        }
    payload = {
        "version": 1,
        "seed": int(seed),
        "threshold": float(threshold),
        "tts_engine": "espeak-ng" if tts_available() else "unavailable",
        "status": "MEASURED (TTS mis-hearings)" if tts_available() else "NOT_MEASURED: TTS unavailable",
        "targets": per_target,
    }
    if output_path is not None:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return payload


__all__ = [
    "TTS_SPEEDS",
    "TTS_VOICES",
    "add_noise",
    "collect_mishearings",
    "confirm_aliases_on_heldout",
    "filter_aliases_on_tune",
    "generate_aliases",
    "read_wav",
    "synthesize_variant",
    "synthesize_variants",
    "tts_available",
    "write_wav",
]
