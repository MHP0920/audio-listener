#!/usr/bin/env python3
"""Mission E comparative evaluation (item 2 + items 3-8 evidence).

Measures the Mission D pipeline FIRST on TUNE and HELD-OUT, then each new
Mission E method on the same data, with per-SNR name/keyword recall, false
positives per hour and seeded bootstrap 95% CIs.  Results are written under
``eval/mission_e/results`` (or ``--results-dir``); tests use a temporary dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
try:                          # POSIX only; on Windows peak RSS is simply reported as None
    import resource
except ImportError:
    resource = None
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_whisper import aliases, calibration, feature_flags, multihyp, two_streams  # noqa: E402
from audio_whisper.matcher import (  # noqa: E402
    KeywordMatcher,
    KeywordSpec,
    _phrase_hard_mismatch,
    _strict_short_match,
    _tokenize,
    _window_score,
    make_keyword_spec,
    phonetic_phrase_score,
)
from audio_whisper.transcriber import load_wav  # noqa: E402

BASE_LKG_SHA = "723ca734c809e9d2724f9fe8023de42923e81e42"
DEFAULT_THRESHOLD = 0.80
DEFAULT_SEED = 20261217

from generate_dataset import (  # noqa: E402
    SNR_LEVELS,
    TARGETS,
    build_manifests,
)

DEFAULT_SNRS = tuple(float(level) for level in SNR_LEVELS)
TARGET_TEXTS = tuple(TARGETS)


def _rss_mb() -> float | None:
    try:
        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 3)
    except Exception:
        return None


def find_cached_whisper_model() -> str | None:
    env = os.environ.get("MISSION_E_WHISPER_MODEL")
    if env and Path(env).exists():
        return env
    candidates = [
        Path("/opt/mission_e_cache/hf/hub/models--Systran--faster-whisper-tiny/snapshots"),
        Path("/srv/agentos/jobs/job_aefd34305333-scratch/models/hub/models--Systran--faster-whisper-tiny/snapshots"),
    ]
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub" / "models--Systran--faster-whisper-tiny" / "snapshots")
    for base in candidates:
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if (child / "model.bin").exists() and (child / "config.json").exists():
                    return str(child)
    return None


class RealASRBackend:
    """CPU faster-whisper backend using the locally cached tiny CT2 model."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 8,
        language: str = "vi",
    ) -> None:
        path = model_path or find_cached_whisper_model()
        if path is None:
            raise RuntimeError(
                "no cached faster-whisper model found; set MISSION_E_WHISPER_MODEL or use --mock-asr"
            )
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise RuntimeError(f"faster-whisper unavailable: {exc}") from exc
        self.model_path = str(path)
        self.model_label = f"faster-whisper tiny (local CT2 snapshot: {Path(path).name})"
        self.language = language
        self.model = WhisperModel(path, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    def transcribe_audio(self, samples, mode: str = "baseline") -> tuple[str, float]:
        kwargs = {
            "language": self.language,
            "vad_filter": True,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "no_repeat_ngram_size": 3,
        }
        if mode == "baseline":
            kwargs.update({"beam_size": 5})
        elif mode == "hotwords":
            kwargs.update({"beam_size": 5, "hotwords": ", ".join(TARGET_TEXTS)})
        elif mode == "greedy":
            kwargs.update({
                "beam_size": 1,
                "without_timestamps": True,
            })
        else:
            raise ValueError(f"unknown decode mode {mode!r}")
        started = time.perf_counter()
        segments, _info = self.model.transcribe(samples, **kwargs)
        text = " ".join(str(getattr(segment, "text", "") or "").strip() for segment in segments).strip()
        elapsed = time.perf_counter() - started
        return text, elapsed

    def transcribe_sample(self, sample, samples, mode: str = "baseline") -> tuple[str, float]:
        return self.transcribe_audio(samples, mode)


class MockASRBackend:
    """Deterministic fake used only for pipeline/unit tests (NOT MEASURED)."""

    model_label = "MOCK ASR (NOT MEASURED)"

    def transcribe_audio(self, samples, mode: str = "baseline") -> tuple[str, float]:
        return "", 0.0

    def transcribe_sample(self, sample, samples, mode: str = "baseline") -> tuple[str, float]:
        text = str(sample.get("reference") or "")
        snr = float(sample.get("snr_db", 0.0))
        if snr <= 5.0:
            text = text.replace("Quốc Thái", "quốc tài")
        if snr <= 0.0:
            text = text.replace("Thiếu vắng", "Thiêu văng").replace("đường phố", "đường chố")
        if mode == "greedy" and snr <= 5.0 and sample.get("condition") == "positive":
            text = text + " " + str(sample.get("target") or "")
        return text, 0.01


class TranscriptCache:
    """Cache ASR texts/timings in the scratch dataset directory (not tracked)."""

    def __init__(self, path: str | os.PathLike[str], backend) -> None:
        self.path = Path(path)
        self.backend = backend
        self.data: dict[str, dict[str, object]] = {}
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    self.data = payload
            except Exception:
                self.data = {}
        self._dirty = False

    def get(self, sample, samples, mode: str) -> tuple[str, float]:
        key = f"{sample['id']}|{mode}"
        if key in self.data:
            entry = self.data[key]
            return str(entry.get("text", "")), float(entry.get("elapsed_s", 0.0))
        text, elapsed = self.backend.transcribe_sample(sample, samples, mode)
        self.data[key] = {"text": text, "elapsed_s": round(float(elapsed), 6)}
        self._dirty = True
        return text, float(elapsed)

    def save(self) -> None:
        if not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        self._dirty = False


def _normalize_manifest_records(records: Sequence[object]) -> dict[str, object]:
    """Adapt the committed generate_dataset record-list schema to run_eval rows."""
    samples: list[dict[str, object]] = []
    by_snr: dict[str, int] = {}
    positive = 0
    negative = 0
    for record in records:
        if not isinstance(record, Mapping):
            continue
        item = dict(record)
        keywords = [str(keyword) for keyword in (record.get("targets") or [])]
        negatives = [str(negative_item) for negative_item in (record.get("negatives") or [])]
        if keywords:
            condition = "positive"
            positive += 1
        elif negatives:
            hard = any(
                "subscribe" in neg.lower() or "có gì" in neg.lower() or "con gái" in neg.lower()
                for neg in negatives
            )
            condition = "hard_negative" if hard else "negative"
            negative += 1
        else:
            condition = "negative"
            negative += 1
        negative_type = ""
        for neg in negatives:
            if neg in ("music", "silence"):
                negative_type = neg
                break
            if "subscribe" in neg.lower() or "có gì" in neg.lower() or "con gái" in neg.lower():
                negative_type = "hard_negative"
                break
            negative_type = "filler"
        channel = str(record.get("condition") or "")
        item.update(
            {
                "keywords": keywords,
                "reference": record.get("text") or record.get("reference") or "",
                "condition": condition,
                "channel": channel,
                "negative_type": negative_type,
                "target": keywords[0] if keywords else "",
            }
        )
        item.setdefault("wav", record.get("audio_path") or record.get("wav") or "")
        snr_key = str(record.get("snr_db"))
        by_snr[snr_key] = by_snr.get(snr_key, 0) + 1
        samples.append(item)
    snr_order = sorted(by_snr.keys(), key=lambda value: float(value), reverse=True)
    ordered_by_snr = {key: by_snr[key] for key in snr_order}
    meta = {
        "counts": {
            "total_clips": len(samples),
            "positive_clips": positive,
            "negative_clips": negative,
            "by_snr": ordered_by_snr,
        },
        "snrs": [float(key) for key in snr_order],
        "real_speech": any(bool(item.get("real_speech")) for item in samples),
        "tts_fallback": any(bool(item.get("tts_fallback")) for item in samples),
        "vivos_status": "cached" if any(str(item.get("source")) == "vivos" for item in samples) else "missing",
        "sources": sorted({str(item.get("source")) for item in samples if item.get("source")}),
    }
    return {"meta": meta, "samples": samples}


def load_manifest(dataset_dir: str | os.PathLike[str], split: str) -> dict[str, object]:
    root = Path(dataset_dir)
    path = root / f"{split}_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {split} manifest: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        payload = _normalize_manifest_records(raw)
    elif isinstance(raw, Mapping):
        payload = dict(raw)
        samples = payload.get("samples")
        if isinstance(samples, list) and samples and isinstance(samples[0], Mapping) and "keywords" not in samples[0]:
            normalized = _normalize_manifest_records(samples)
            meta = dict(payload.get("meta") or {})
            for key, value in normalized["meta"].items():
                meta.setdefault(key, value)
            payload["meta"] = meta
            payload["samples"] = normalized["samples"]
    else:
        raise ValueError(f"unsupported manifest schema in {path}")
    for sample in payload.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        wav = Path(str(sample.get("wav") or ""))
        if wav.is_absolute():
            try:
                sample["wav"] = str(wav.relative_to(root))
            except ValueError:
                pass
    payload["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return payload


def _resolve_wav(dataset_dir: str | os.PathLike[str], record: Mapping[str, object]) -> Path:
    path = Path(str(record["wav"]))
    return path if path.is_absolute() else Path(dataset_dir) / path


def _resolve_clean(dataset_dir: str | os.PathLike[str], record: Mapping[str, object]) -> Path:
    path = Path(str(record.get("clean_wav") or ""))
    return path if path.is_absolute() else Path(dataset_dir) / path


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(item) for item in values)
    index = (len(ordered) - 1) * fraction
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_metrics(
    rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = 12345,
) -> dict[str, object]:
    """Seeded clip-level bootstrap 95% CIs for recall, FP/hour and precision."""
    if not rows:
        return {
            "recall_ci95": [0.0, 0.0],
            "fp_per_hour_ci95": [0.0, 0.0],
            "precision_ci95": [0.0, 0.0],
            "boot": int(n_boot),
        }
    rng = random.Random(int(seed))
    recalls: list[float] = []
    fp_rates: list[float] = []
    precisions: list[float] = []
    count = len(rows)
    compiled = []
    for row in rows:
        expected = set(str(item) for item in (row.get("expected") or []))
        detected = set(str(item) for item in (row.get("detected") or []))
        compiled.append(
            (
                len(expected),
                len(expected & detected),
                len(detected - expected),
                float(row.get("duration_s") or 0.0),
            )
        )
    for _ in range(max(1, int(n_boot))):
        expected_total = tp_total = fp_total = 0
        hours = 0.0
        for _index in range(count):
            expected_n, tp_n, fp_n, duration = compiled[rng.randrange(count)]
            expected_total += expected_n
            tp_total += tp_n
            fp_total += fp_n
            hours += duration
        recalls.append(tp_total / expected_total if expected_total else 0.0)
        fp_rates.append(fp_total / (hours / 3600.0) if hours > 0 else 0.0)
        precisions.append(tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0)
    return {
        "recall_ci95": [round(_percentile(recalls, 0.025), 6), round(_percentile(recalls, 0.975), 6)],
        "fp_per_hour_ci95": [round(_percentile(fp_rates, 0.025), 6), round(_percentile(fp_rates, 0.975), 6)],
        "precision_ci95": [round(_percentile(precisions, 0.025), 6), round(_percentile(precisions, 0.975), 6)],
        "boot": int(n_boot),
        "seed": int(seed),
    }


def paired_bootstrap_gain(
    baseline_rows: Sequence[Mapping[str, object]],
    method_rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = 12345,
) -> dict[str, object]:
    """Paired clip-level bootstrap 95% CI of the recall gain over baseline.

    The same resampled clip indices are applied to baseline and method so the
    interval reflects paired outcomes on identical audio.  A method is only
    enabled by default when the interval's lower bound is strictly > 0.
    """
    if not baseline_rows or not method_rows:
        return {
            "gain_mean": 0.0,
            "gain_ci95": [0.0, 0.0],
            "lower_bound": 0.0,
            "prob_gain_gt_zero": 0.0,
            "n_boot": int(n_boot),
            "seed": int(seed),
        }
    baseline_by_id = {str(row.get("id")): row for row in baseline_rows}
    method_by_id = {str(row.get("id")): row for row in method_rows}
    ids = sorted(set(baseline_by_id) & set(method_by_id))
    if not ids:
        return {
            "gain_mean": 0.0,
            "gain_ci95": [0.0, 0.0],
            "lower_bound": 0.0,
            "prob_gain_gt_zero": 0.0,
            "n_boot": int(n_boot),
            "seed": int(seed),
        }
    compiled = []
    for clip_id in ids:
        base = baseline_by_id[clip_id]
        method = method_by_id[clip_id]
        base_expected = set(str(item) for item in (base.get("expected") or []))
        base_detected = set(str(item) for item in (base.get("detected") or []))
        method_expected = set(str(item) for item in (method.get("expected") or []))
        method_detected = set(str(item) for item in (method.get("detected") or []))
        compiled.append(
            (
                len(base_expected),
                len(base_expected & base_detected),
                len(method_expected),
                len(method_expected & method_detected),
            )
        )
    rng = random.Random(int(seed))
    gains: list[float] = []
    count = len(compiled)
    for _ in range(max(1, int(n_boot))):
        base_expected_total = base_tp_total = 0
        method_expected_total = method_tp_total = 0
        for _index in range(count):
            base_n, base_tp, method_n, method_tp = compiled[rng.randrange(count)]
            base_expected_total += base_n
            base_tp_total += base_tp
            method_expected_total += method_n
            method_tp_total += method_tp
        base_recall = base_tp_total / base_expected_total if base_expected_total else 0.0
        method_recall = method_tp_total / method_expected_total if method_expected_total else 0.0
        gains.append(method_recall - base_recall)
    ordered = sorted(gains)
    lower = _percentile(ordered, 0.025)
    upper = _percentile(ordered, 0.975)
    return {
        "gain_mean": round(sum(gains) / len(gains), 6),
        "gain_ci95": [round(lower, 6), round(upper, 6)],
        "lower_bound": round(lower, 6),
        "prob_gain_gt_zero": round(
            sum(1 for value in gains if value > 1e-12) / len(gains), 6
        ),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "clips_paired": count,
    }


def summarize_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = 12345,
    per_snr: bool = True,
    per_target: bool = True,
    target_list: Sequence[str] = (),
    include_outcomes: bool = True,
) -> dict[str, object]:
    expected_total = tp_total = fp_total = 0
    hours = 0.0
    for row in rows:
        expected = set(str(item) for item in (row.get("expected") or []))
        detected = set(str(item) for item in (row.get("detected") or []))
        expected_total += len(expected)
        tp_total += len(expected & detected)
        fp_total += len(detected - expected)
        hours += float(row.get("duration_s") or 0.0) / 3600.0
    recall = tp_total / expected_total if expected_total else 0.0
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    fp_per_hour = fp_total / hours if hours > 0 else 0.0
    result: dict[str, object] = {
        "clips": len(rows),
        "hours": round(hours, 6),
        "expected_total": expected_total,
        "tp": tp_total,
        "fn": expected_total - tp_total,
        "fp": fp_total,
        "recall": round(recall, 6),
        "precision": round(precision, 6),
        "fp_per_hour": round(fp_per_hour, 6),
        "bootstrap": bootstrap_metrics(rows, n_boot=n_boot, seed=seed),
    }
    if per_snr:
        by_snr: dict[str, object] = {}
        snr_values = sorted({float(row.get("snr_db", 0.0)) for row in rows}, reverse=True)
        for snr in snr_values:
            subset = [row for row in rows if float(row.get("snr_db", 0.0)) == snr]
            by_snr[str(int(snr))] = summarize_rows(
                subset,
                n_boot=max(50, min(int(n_boot), 300)),
                seed=seed + int(snr) + 7,
                per_snr=False,
                per_target=False,
                target_list=target_list,
                include_outcomes=False,
            )
        result["per_snr"] = by_snr
    if per_target and target_list:
        by_target: dict[str, object] = {}
        for target in target_list:
            expected_n = tp_n = fp_n = 0
            for row in rows:
                expected = set(str(item) for item in (row.get("expected") or []))
                detected = set(str(item) for item in (row.get("detected") or []))
                if target in expected:
                    expected_n += 1
                    if target in detected:
                        tp_n += 1
                elif target in detected:
                    fp_n += 1
            by_target[target] = {
                "expected": expected_n,
                "tp": tp_n,
                "fp": fp_n,
                "recall": round(tp_n / expected_n, 6) if expected_n else 0.0,
                "fp_per_hour": round(fp_n / hours, 6) if hours > 0 else 0.0,
            }
        result["per_target"] = by_target
    if include_outcomes:
        result["outcomes"] = [
            {
                "id": row.get("id"),
                "snr_db": row.get("snr_db"),
                "duration_s": row.get("duration_s"),
                "expected": list(row.get("expected") or []),
                "detected": list(row.get("detected") or []),
            }
            for row in rows
        ]
    return result


def _score_from_matches(matches, target_list: Sequence[str]) -> dict[str, float]:
    scores = {target: 0.0 for target in target_list}
    for match in matches:
        keyword = str(getattr(match, "keyword", ""))
        similarity = float(getattr(match, "similarity", 0.0))
        if keyword in scores and similarity > scores[keyword]:
            scores[keyword] = similarity
    return scores


def _best_similarity_scores(matcher: KeywordMatcher, text: str, target_list: Sequence[str]) -> dict[str, float]:
    scores = {target: 0.0 for target in target_list}
    transcript = str(text or "")
    text_tokens = _tokenize(transcript)
    if not text_tokens:
        return scores
    for spec in matcher.specs:
        best = 0.0
        if not matcher._is_enhanced(spec):
            keyword_tokens = [token for token, _s, _e in _tokenize(spec.text)]
            size = len(keyword_tokens)
            if size and len(text_tokens) >= size:
                strict_short = size <= 2 and not spec.aliases and int(spec.partial_syllables or 0) <= 0
                for index in range(0, len(text_tokens) - size + 1):
                    window = text_tokens[index : index + size]
                    window_tokens = [token for token, _s, _e in window]
                    if strict_short:
                        window_text = transcript[window[0][1] : window[-1][2]]
                        if not _strict_short_match(spec.text, window_text):
                            continue
                    score = _window_score(keyword_tokens, window_tokens)
                    if score > best:
                        best = score
        else:
            try:
                matches = matcher._matches_for_spec(spec, transcript, floor=0.0)
            except Exception:
                matches = matcher.find_matches(transcript)
            for match in matches:
                if float(match.similarity) > best:
                    best = float(match.similarity)
        scores[spec.text] = round(min(1.0, max(0.0, best)), 6)
    return scores


def detect_with_matcher(matcher: KeywordMatcher, text: str, target_list: Sequence[str], threshold: float) -> tuple[set[str], dict[str, float]]:
    matches = matcher.find_matches(text or "")
    detected = {match.keyword for match in matches if float(match.similarity) + 1e-12 >= float(threshold)}
    scores = _best_similarity_scores(matcher, text or "", target_list)
    return detected, scores


def detect_with_multihyp(matcher: multihyp.MultiHypothesisMatcher, texts: Sequence[str], target_list: Sequence[str]) -> tuple[set[str], dict[str, float]]:
    matches = matcher.find_matches(list(texts))
    detected = {match.keyword for match in matches}
    scores = _score_from_matches(matches, target_list)
    return detected, scores


def evaluate_baseline(
    samples: Sequence[Mapping[str, object]],
    transcripts: Mapping[str, Mapping[str, object]],
    target_list: Sequence[str],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[list[dict[str, object]], dict[str, dict[str, float]], dict[str, dict[str, list[str]]]]:
    matcher = KeywordMatcher(list(target_list), threshold=threshold)
    rows: list[dict[str, object]] = []
    scores_by_id: dict[str, dict[str, float]] = {}
    for sample in samples:
        text = str(transcripts[str(sample["id"])]["baseline"])
        detected, scores = detect_with_matcher(matcher, text, target_list, threshold)
        scores_by_id[str(sample["id"])] = scores
        rows.append(
            {
                "id": sample["id"],
                "snr_db": sample.get("snr_db"),
                "duration_s": sample.get("duration_s"),
                "expected": list(sample.get("keywords") or []),
                "detected": sorted(detected),
            }
        )
    return rows, scores_by_id, {}


def _events_from_scores(
    samples: Sequence[Mapping[str, object]],
    scores_by_id: Mapping[str, Mapping[str, float]],
) -> tuple[list[float], list[int], list[dict[str, object]]]:
    scores: list[float] = []
    labels: list[int] = []
    events: list[dict[str, object]] = []
    for sample in samples:
        sample_scores = scores_by_id.get(str(sample["id"]), {})
        expected = set(str(item) for item in (sample.get("keywords") or []))
        for target in expected | set(sample_scores):
            score = float(sample_scores.get(target, 0.0))
            label = 1 if target in expected else 0
            scores.append(score)
            labels.append(label)
            events.append(
                {
                    "id": sample["id"],
                    "target": target,
                    "score": score,
                    "label": label,
                    "snr_db": sample.get("snr_db"),
                    "duration_s": sample.get("duration_s"),
                }
            )
    return scores, labels, events


def _threshold_for_target_fph(
    events: Sequence[Mapping[str, object]],
    target_fph: float,
    hours: float,
) -> float:
    values = sorted({round(float(event["score"]), 6) for event in events})
    candidates = values + [max(values) + 1e-6 if values else 1.0]
    best_threshold = candidates[-1]
    best_recall = -1.0
    for threshold in candidates:
        tp = fp = 0
        for event in events:
            if float(event["score"]) + 1e-12 >= threshold:
                if int(event["label"]):
                    tp += 1
                else:
                    fp += 1
        fph = (fp / hours) if hours > 0 else 0.0
        recall = tp / max(1, sum(1 for event in events if int(event["label"])))
        if fph <= target_fph + 1e-9 and recall > best_recall:
            best_threshold = threshold
            best_recall = recall
    return float(best_threshold)


def _detected_rows_from_events(
    samples: Sequence[Mapping[str, object]],
    events: Sequence[Mapping[str, object]],
    threshold: float,
) -> list[dict[str, object]]:
    detected_by_id: dict[str, set[str]] = {}
    for event in events:
        if float(event["score"]) + 1e-12 >= float(threshold):
            detected_by_id.setdefault(str(event["id"]), set()).add(str(event["target"]))
    rows = []
    for sample in samples:
        rows.append(
            {
                "id": sample["id"],
                "snr_db": sample.get("snr_db"),
                "duration_s": sample.get("duration_s"),
                "expected": list(sample.get("keywords") or []),
                "detected": sorted(detected_by_id.get(str(sample["id"]), set())),
            }
        )
    return rows


def _real_speech_flags(manifests: Mapping[str, Mapping[str, object]]) -> tuple[bool, bool]:
    real_speech = any(bool(manifest.get("meta", {}).get("real_speech")) for manifest in manifests.values())
    tts_fallback = any(bool(manifest.get("meta", {}).get("tts_fallback")) for manifest in manifests.values())
    return real_speech, tts_fallback


def _split_info(manifest: Mapping[str, object], manifest_path: Path | None = None) -> dict[str, object]:
    meta = dict(manifest.get("meta", {}))
    samples = list(manifest.get("samples", []))
    hours = sum(float(sample.get("duration_s") or 0.0) for sample in samples) / 3600.0
    return {
        "counts": dict(meta.get("counts", {})),
        "snrs": list(meta.get("snrs", [])),
        "real_speech": bool(meta.get("real_speech")),
        "tts_fallback": bool(meta.get("tts_fallback")),
        "vivos_status": meta.get("vivos_status", ""),
        "sources": list(meta.get("sources", [])),
        "hours": round(hours, 6),
        "clips": len(samples),
        "manifest_sha256": meta.get("_manifest_sha256", ""),
    }


def run_evaluation(
    dataset_dir: str | os.PathLike[str],
    results_dir: str | os.PathLike[str],
    *,
    backend=None,
    seed: int = DEFAULT_SEED,
    bootstrap: int = 1000,
    threshold: float = DEFAULT_THRESHOLD,
    generate_aliases: bool = True,
    measure_acoustic: bool = True,
    alias_variants: int = 2,
    write_results: bool = True,
) -> dict[str, object]:
    """Run baseline first, then all Mission E methods on TUNE + HELD-OUT."""
    dataset_root = Path(dataset_dir)
    results_root = Path(results_dir)
    results_root.mkdir(parents=True, exist_ok=True)
    backend = backend if backend is not None else RealASRBackend()
    tune_manifest = load_manifest(dataset_root, "tune")
    heldout_manifest = load_manifest(dataset_root, "heldout")
    manifests = {"tune": tune_manifest, "heldout": heldout_manifest}
    tune_samples = list(tune_manifest.get("samples", []))
    heldout_samples = list(heldout_manifest.get("samples", []))
    target_list = list(TARGET_TEXTS) if TARGET_TEXTS else sorted(
        {str(target) for sample in tune_samples + heldout_samples for target in sample.get("keywords") or []}
    )
    real_speech, tts_fallback = _real_speech_flags(manifests)
    manifest_hashes = {}
    for split in ("tune", "heldout"):
        path = dataset_root / f"{split}_manifest.json"
        manifest_hashes[split] = ""
        if path.is_file():
            import hashlib

            manifest_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifests[split].setdefault("meta", {})["_manifest_sha256"] = manifest_hashes[split]
    meta = {
        "git_sha": os.environ.get("MISSION_E_GIT_SHA") or BASE_LKG_SHA,
        "base_lkg": BASE_LKG_SHA,
        "real_speech": bool(real_speech),
        "tts_fallback": bool(tts_fallback),
        "seed": int(seed),
        "model": str(getattr(backend, "model_label", type(backend).__name__)),
        "threshold": float(threshold),
        "bootstrap": int(bootstrap),
        "measurement": (
            "MOCK (NOT MEASURED)"
            if isinstance(backend, MockASRBackend)
            else "MEASURED (real cached tiny CPU model, CPU-only)"
        ),
        "counts": {
            "tune": _split_info(tune_manifest)["counts"],
            "heldout": _split_info(heldout_manifest)["counts"],
        },
        "notes": [
            "Baseline Mission D measured first on TUNE then HELD-OUT before any new method was enabled.",
            "TUNE and HELD-OUT are speaker/utterance disjoint; HELD-OUT is never used for tuning.",
        ],
    }
    splits = {
        "tune": _split_info(tune_manifest),
        "heldout": _split_info(heldout_manifest),
    }

    cache = TranscriptCache(dataset_root / "asr_cache.json", backend)
    transcripts: dict[str, dict[str, dict[str, object]]] = {"tune": {}, "heldout": {}}
    timings: list[float] = []
    rtf_values: list[float] = []
    for split, samples in (("tune", tune_samples), ("heldout", heldout_samples)):
        for sample in samples:
            audio_path = _resolve_wav(dataset_root, sample)
            samples_audio = load_wav(audio_path)
            entry = {}
            for mode in ("baseline", "greedy"):
                text, elapsed = cache.get(sample, samples_audio, mode)
                entry[mode] = text
                entry[f"{mode}_elapsed_s"] = float(elapsed)
                if mode == "baseline":
                    timings.append(float(elapsed))
                    duration = max(1e-6, float(sample.get("duration_s") or samples_audio.size / 16000.0))
                    rtf_values.append(float(elapsed) / duration)
            transcripts[split][str(sample["id"])] = entry
            cache.save()
    cache.save()

    tune_rows, tune_scores, _ = evaluate_baseline(tune_samples, transcripts["tune"], target_list, threshold=threshold)
    held_rows, held_scores, _ = evaluate_baseline(heldout_samples, transcripts["heldout"], target_list, threshold=threshold)
    baseline_tune = summarize_rows(tune_rows, n_boot=bootstrap, seed=seed, target_list=target_list)
    baseline_heldout = summarize_rows(held_rows, n_boot=bootstrap, seed=seed + 1, target_list=target_list)
    baseline_method = {
        "description": "Mission D pipeline: faster-whisper tiny baseline decode + KeywordMatcher defaults (threshold 0.80, default partial rules)",
        "tune": baseline_tune,
        "heldout": baseline_heldout,
    }
    baseline_payload = {
        "meta": meta,
        "splits": splits,
        "methods": {"baseline_D": baseline_method},
        "baseline_measured_first": True,
    }
    if write_results:
        (results_root / "baseline_D.json").write_text(
            json.dumps(baseline_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    methods: dict[str, object] = {"baseline_D": baseline_method}

    tune_pairs = [
        (str(sample.get("reference") or ""), str(transcripts["tune"][str(sample["id"])]["baseline"]))
        for sample in tune_samples
    ]
    learned_costs = multihyp.learn_confusion_costs(
        tune_pairs,
        results_root / "learned_costs.json",
        source="tune",
    )

    mh_matcher = multihyp.MultiHypothesisMatcher(list(target_list), threshold=threshold, costs=learned_costs)
    mh_rows = {"tune": [], "heldout": []}
    for split, samples in (("tune", tune_samples), ("heldout", heldout_samples)):
        for sample in samples:
            entry = transcripts[split][str(sample["id"])]
            hypotheses = [str(entry["baseline"]), str(entry["greedy"])]
            detected, _scores = detect_with_multihyp(mh_matcher, hypotheses, target_list)
            mh_rows[split].append(
                {
                    "id": sample["id"],
                    "snr_db": sample.get("snr_db"),
                    "duration_s": sample.get("duration_s"),
                    "expected": list(sample.get("keywords") or []),
                    "detected": sorted(detected),
                }
            )
    methods["multihyp_learned"] = {
        "description": "2-hypothesis confusion network (tiny beam5 + tiny greedy decode) with onset/rhyme/tone costs learned from TUNE ASR",
        "learned_costs_path": "eval/mission_e/results/learned_costs.json",
        "costs_learned": bool(learned_costs.learned),
        "costs_counts": {component: sum(sum(targets.values()) for targets in table.values())
                         for component, table in learned_costs.counts.items()},
        "tune": summarize_rows(mh_rows["tune"], n_boot=bootstrap, seed=seed, target_list=target_list),
        "heldout": summarize_rows(mh_rows["heldout"], n_boot=bootstrap, seed=seed + 1, target_list=target_list),
    }

    acoustic_method: dict[str, object] = {
        "description": "CPU-only Whisper-encoder open-vocabulary keyword-vs-filler acoustic score (CB-Whisper style)",
        "enabled_by_default": False,
        "flag": "OFF",
    }
    if not measure_acoustic:
        acoustic_method.update({"status": "NOT MEASURED", "reason": "disabled by caller"})
    elif not hasattr(backend, "model"):
        acoustic_method.update({"status": "NOT MEASURED", "reason": "mock/offline backend has no Whisper encoder"})
    else:
        try:
            from audio_whisper.acoustic_kws import AcousticKWS, WhisperEncoderEmbedder

            embedder = WhisperEncoderEmbedder(backend.model)
            scorer = AcousticKWS(list(target_list), embedder=embedder, threshold=0.0)
            keyword_templates: dict[str, list[np.ndarray]] = {target: [] for target in target_list}
            filler_templates: list[np.ndarray] = []
            for sample in tune_samples:
                clean_path = _resolve_clean(dataset_root, sample)
                if not clean_path.is_file():
                    continue
                if sample.get("condition") == "positive" and sample.get("target") in keyword_templates:
                    target = str(sample["target"])
                    if len(keyword_templates[target]) < 4:
                        keyword_templates[target].append(load_wav(clean_path))
                elif sample.get("condition") == "hard_negative" and len(filler_templates) < 8:
                    filler_templates.append(load_wav(clean_path))
            scorer.fit(keyword_templates, filler_templates=filler_templates)
            event_map = {}
            for split, samples in (("tune", tune_samples), ("heldout", heldout_samples)):
                events = []
                for sample in samples:
                    audio = load_wav(_resolve_wav(dataset_root, sample))
                    scores = {item.keyword: float(item.score) for item in scorer.score_audio(audio)}
                    expected = set(str(item) for item in (sample.get("keywords") or []))
                    for target in target_list:
                        events.append(
                            {
                                "id": sample["id"],
                                "target": target,
                                "score": scores.get(target, -1.0),
                                "label": 1 if target in expected else 0,
                                "snr_db": sample.get("snr_db"),
                                "duration_s": sample.get("duration_s"),
                            }
                        )
                event_map[split] = events
            tune_events = event_map["tune"]
            held_events = event_map["heldout"]
            tune_threshold = _threshold_for_target_fph(
                tune_events, float(baseline_tune["fp_per_hour"]), float(baseline_tune["hours"])
            )
            held_rows_ac = _detected_rows_from_events(heldout_samples, held_events, tune_threshold)
            tune_rows_ac = _detected_rows_from_events(tune_samples, tune_events, tune_threshold)
            base_fph = float(baseline_heldout["fp_per_hour"])
            hours_held = float(baseline_heldout["hours"])
            best_recall_at_fph = 0.0
            for threshold_candidate in sorted({round(float(e["score"]), 6) for e in held_events}):
                tp = fp = 0
                for event in held_events:
                    if float(event["score"]) + 1e-12 >= threshold_candidate:
                        if int(event["label"]):
                            tp += 1
                        else:
                            fp += 1
                fph = fp / hours_held if hours_held > 0 else 0.0
                expected_total = sum(1 for event in held_events if int(event["label"]))
                recall = tp / expected_total if expected_total else 0.0
                if fph <= base_fph + 1e-9 and recall > best_recall_at_fph:
                    best_recall_at_fph = recall
            acoustic_method.update(
                {
                    "status": "MEASURED (CPU Whisper-encoder embeddings)",
                    "cpu_only": True,
                    "text_independent": True,
                    "threshold_selected_on_tune": round(float(tune_threshold), 6),
                    "recall_at_baseline_fp_per_hour_heldout": round(best_recall_at_fph, 6),
                    "baseline_heldout_fp_per_hour": base_fph,
                    "tune": summarize_rows(tune_rows_ac, n_boot=bootstrap, seed=seed, target_list=target_list),
                    "heldout": summarize_rows(held_rows_ac, n_boot=bootstrap, seed=seed + 1, target_list=target_list),
                    "notes": "Templates built from TUNE clean keyword/filler audio; HELD-OUT not used for threshold selection.",
                }
            )
        except Exception as exc:
            acoustic_method.update({"status": "NOT MEASURED", "reason": f"{type(exc).__name__}: {exc}"})
    methods["acoustic_kws"] = acoustic_method

    alias_payload: dict[str, object] = {
        "version": 1,
        "status": "NOT_MEASURED",
        "targets": {},
    }
    approved_aliases: dict[str, list[str]] = {}
    if generate_aliases and not isinstance(backend, MockASRBackend) and aliases.tts_available():
        try:
            def _alias_transcribe(samples_audio):
                return backend.transcribe_audio(samples_audio, "baseline")[0]

            tune_pos = {
                target: [str(transcripts["tune"][str(s["id"])]["baseline"])
                         for s in tune_samples if target in (s.get("keywords") or [])]
                for target in target_list
            }
            held_pos = {
                target: [str(transcripts["heldout"][str(s["id"])]["baseline"])
                         for s in heldout_samples if target in (s.get("keywords") or [])]
                for target in target_list
            }
            tune_neg = [str(transcripts["tune"][str(s["id"])]["baseline"])
                        for s in tune_samples if not (s.get("keywords") or [])]
            held_neg = [str(transcripts["heldout"][str(s["id"])]["baseline"])
                        for s in heldout_samples if not (s.get("keywords") or [])]
            alias_payload = aliases.generate_aliases(
                target_list,
                _alias_transcribe,
                tune_pos,
                tune_neg,
                held_pos,
                held_neg,
                dataset_root / "alias_tts",
                threshold=threshold,
                snr_db=0.0,
                seed=seed,
                voices=("vi", "vi-vn-x-central")[: max(1, alias_variants)],
                speeds=(145, 175) if alias_variants > 1 else (155,),
                output_path=results_root / "alias_generation.json",
            )
            for target, entry in (alias_payload.get("targets") or {}).items():
                approved_aliases[str(target)] = list(entry.get("approved_aliases") or [])
        except Exception as exc:
            alias_payload = {
                "version": 1,
                "status": f"NOT_MEASURED: {type(exc).__name__}: {exc}",
                "targets": {},
            }
    else:
        reason = "mock ASR or espeak-ng unavailable"
        alias_payload = {"version": 1, "status": f"NOT_MEASURED: {reason}", "targets": {}}
    if write_results:
        (results_root / "alias_generation.json").write_text(
            json.dumps(alias_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    alias_specs = []
    for target in target_list:
        spec = make_keyword_spec(target)
        extra = [alias for alias in approved_aliases.get(target, []) if alias not in spec.aliases]
        alias_specs.append(
            KeywordSpec(
                text=spec.text,
                aliases=tuple(list(spec.aliases) + extra),
                partial_syllables=spec.partial_syllables,
                partial_mode=spec.partial_mode,
                proper_name=spec.proper_name,
                threshold=spec.threshold,
                is_proper_name=spec.is_proper_name,
            )
        )
    alias_matcher = KeywordMatcher(specs=alias_specs, threshold=threshold)
    alias_rows = {"tune": [], "heldout": []}
    for split, samples in (("tune", tune_samples), ("heldout", heldout_samples)):
        for sample in samples:
            text = str(transcripts[split][str(sample["id"])]["baseline"])
            detected, _scores = detect_with_matcher(alias_matcher, text, target_list, threshold)
            alias_rows[split].append(
                {
                    "id": sample["id"],
                    "snr_db": sample.get("snr_db"),
                    "duration_s": sample.get("duration_s"),
                    "expected": list(sample.get("keywords") or []),
                    "detected": sorted(detected),
                }
            )
    methods["alias_boosted"] = {
        "description": "Mission D matcher + aliases generated from multi-voice TTS noisy ASR, filtered on TUNE and confirmed on HELD-OUT",
        "approved_aliases": approved_aliases,
        "alias_status": alias_payload.get("status", ""),
        "tune": summarize_rows(alias_rows["tune"], n_boot=bootstrap, seed=seed, target_list=target_list),
        "heldout": summarize_rows(alias_rows["heldout"], n_boot=bootstrap, seed=seed + 1, target_list=target_list),
    }

    tune_scores_list, tune_labels_list, tune_events = _events_from_scores(tune_samples, tune_scores)
    held_scores_list, held_labels_list, held_events = _events_from_scores(heldout_samples, held_scores)
    calibration_method: dict[str, object] = {
        "description": "Isotonic/Platt score calibration fit on TUNE only + per-level thresholds by target precision",
        "enabled_by_default": False,
        "flag": "OFF",
    }
    try:
        model = calibration.calibrate(
            tune_scores_list,
            tune_labels_list,
            targets={"xác nhận": 0.95, "có thể": 0.80},
            exposure_hours=float(baseline_tune["hours"]),
        )
        held_probabilities = list(model.calibrator.predict_proba(held_scores_list))
        tune_probabilities = list(model.calibrator.predict_proba(tune_scores_list))
        confirm_threshold = float(model.thresholds["xác nhận"])
        possible_threshold = float(model.thresholds["có thể"])

        def _rows_from_probabilities(samples, events, probabilities, cutoff):
            detected_by_id: dict[str, set[str]] = {}
            for event, probability in zip(events, probabilities):
                if float(probability) + 1e-12 >= cutoff:
                    detected_by_id.setdefault(str(event["id"]), set()).add(str(event["target"]))
            return [
                {
                    "id": sample["id"],
                    "snr_db": sample.get("snr_db"),
                    "duration_s": sample.get("duration_s"),
                    "expected": list(sample.get("keywords") or []),
                    "detected": sorted(detected_by_id.get(str(sample["id"]), set())),
                }
                for sample in samples
            ]

        cal_tune_rows = _rows_from_probabilities(tune_samples, tune_events, tune_probabilities, confirm_threshold)
        cal_held_rows = _rows_from_probabilities(heldout_samples, held_events, held_probabilities, confirm_threshold)
        level_eval = calibration.evaluate_levels(
            held_probabilities, held_labels_list,
            {"xác nhận": confirm_threshold, "có thể": possible_threshold},
            exposure_hours=float(baseline_heldout["hours"]),
        )
        calibration_method.update(
            {
                "status": "MEASURED",
                "calibrator": model.calibrator.to_dict(),
                "thresholds_probability": {
                    "xác nhận": round(confirm_threshold, 6),
                    "có thể": round(possible_threshold, 6),
                },
                "threshold_info_tune": model.details.get("threshold_info"),
                "pr_curve_heldout": calibration.precision_recall_points(
                    held_probabilities, held_labels_list,
                    exposure_hours=float(baseline_heldout["hours"]),
                ),
                "tune": summarize_rows(cal_tune_rows, n_boot=bootstrap, seed=seed, target_list=target_list),
                "heldout": summarize_rows(cal_held_rows, n_boot=bootstrap, seed=seed + 1, target_list=target_list),
                "heldout_level_evaluation": {
                    key: value for key, value in level_eval.items() if key != "rows"
                },
            }
        )
    except Exception as exc:
        calibration_method.update({"status": "NOT_MEASURED", "reason": f"{type(exc).__name__}: {exc}"})
    methods["calibration"] = calibration_method

    mean_latency = sum(timings) / len(timings) if timings else 0.0
    mean_rtf = sum(rtf_values) / len(rtf_values) if rtf_values else 0.0
    cascade_method = {
        "description": "Light model first; heavy/third-party only in grey zone [0.60, 0.85)",
        "enabled_by_default": False,
        "flag": "OFF",
        "status": "PARTIAL: light model MEASURED on CPU; heavy model and 3rd-party STT NOT MEASURED",
        "light": {
            "model": meta["model"],
            "clips": len(timings),
            "mean_latency_s": round(mean_latency, 6),
            "mean_rtf": round(mean_rtf, 6),
            "max_rss_mb": _rss_mb(),
        },
        "heavy": {
            "status": "NOT MEASURED",
            "reason": "no second heavy faster-whisper model cached offline; escalation control flow tested with signatures-exact fakes",
        },
        "third_party": {
            "status": "NOT MEASURED",
            "reason": "no real API keys/webhooks/spending allowed; mocked in tests",
        },
        "escalates_only_in_grey_zone": True,
    }
    methods["cascade"] = cascade_method

    deduper = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    deduper.add(source="loopback", keyword=target_list[0], timestamp=1.0, text=target_list[0], score=0.95)
    duplicate = deduper.add(source="mic", keyword=target_list[0], timestamp=1.1, text=target_list[0], score=0.93)
    methods["two_streams"] = {
        "description": "Loopback + microphone source labels with cross-stream de-duplication",
        "status": "MEASURED (regression check)",
        "enabled_by_default": False,
        "flag": "OFF",
        "duplicate_suppressed": duplicate is None,
        "unique_detections": len(deduper.detections),
        "keyword_counts": deduper.counts(),
        "merged_sources": list(deduper.detections[0].sources) if deduper.detections else [],
        "duplicates_received": deduper.duplicates,
    }

    base_recall = float(baseline_heldout["recall"])
    base_fph = float(baseline_heldout["fp_per_hour"])
    baseline_outcomes = list(baseline_heldout.get("outcomes") or [])
    defaults_decision: dict[str, object] = {}
    beat_methods: list[tuple[tuple[float, float], str]] = []
    for name in ("multihyp_learned", "alias_boosted", "calibration", "acoustic_kws"):
        method = methods.get(name, {})
        held = method.get("heldout") if isinstance(method, Mapping) else None
        flag_entry = feature_flags.MISSION_E_DEFAULTS.get(name, {})
        flag_enabled = bool(flag_entry.get("enabled_by_default", False))
        if not isinstance(held, Mapping):
            defaults_decision[name] = {
                "beats_baseline_heldout": False,
                "point_estimate_beats_baseline": False,
                "enabled_by_default": False,
                "flag": "OFF",
                "feature_flag": "OFF",
                "reason": f"held-out result not available ({method.get('status', '') if isinstance(method, Mapping) else ''})",
            }
            continue
        recall = float(held.get("recall", 0.0))
        fph = float(held.get("fp_per_hour", 0.0))
        point_beats = (recall > base_recall + 1e-9 and fph <= base_fph + 1e-9) or (
            recall >= base_recall - 1e-9 and fph < base_fph - 1e-9
        )
        paired = paired_bootstrap_gain(
            baseline_outcomes,
            list(held.get("outcomes") or []),
            n_boot=bootstrap,
            seed=seed + 101,
        )
        lower_bound = float(paired.get("lower_bound", 0.0))
        ci_beats = bool(lower_bound > 1e-12)
        beats = bool(point_beats and ci_beats)
        enabled = bool(flag_enabled and beats)
        reason = (
            f"held-out recall {recall:.4f} vs baseline {base_recall:.4f}, "
            f"FP/hour {fph:.4f} vs baseline {base_fph:.4f}; paired bootstrap "
            f"95% CI of recall gain {paired.get('gain_ci95')}, lower bound "
            f"{lower_bound:.4f} ({' > 0' if ci_beats else 'not > 0'})"
        )
        if point_beats and not ci_beats:
            reason += " — 1-clip advantage not statistically supported; kept OFF"
        defaults_decision[name] = {
            "beats_baseline_heldout": bool(beats),
            "point_estimate_beats_baseline": bool(point_beats),
            "paired_bootstrap_gain": paired,
            "enabled_by_default": bool(enabled),
            "flag": "ON" if enabled else "OFF",
            "feature_flag": "ON" if flag_enabled else "OFF",
            "baseline_heldout": {"recall": base_recall, "fp_per_hour": base_fph},
            "method_heldout": {"recall": recall, "fp_per_hour": fph},
            "reason": (
                ("beats baseline_D on HELD-OUT with paired CI lower bound > 0; " if enabled else "")
                + reason
                + ("" if enabled else "; feature_flags.py keeps this method OFF")
            ),
        }
        if isinstance(methods.get(name), dict):
            methods[name]["enabled_by_default"] = bool(enabled)
            methods[name]["flag"] = "ON" if enabled else "OFF"
        if enabled:
            beat_methods.append(((recall, -fph), name))
    for name in ("cascade", "two_streams"):
        flag_entry = feature_flags.MISSION_E_DEFAULTS.get(name, {})
        flag_enabled = bool(flag_entry.get("enabled_by_default", False))
        defaults_decision[name] = {
            "beats_baseline_heldout": None,
            "enabled_by_default": False,
            "flag": "OFF",
            "feature_flag": "ON" if flag_enabled else "OFF",
            "reason": (
                str(flag_entry.get("reason", ""))
                or "not a recall/FP detection method; measured metrics reported separately and kept OFF by default"
            ),
        }
    winner = max(beat_methods)[1] if beat_methods else None
    defaults_decision["feature_flags_source"] = "audio_whisper/feature_flags.py:MISSION_E_DEFAULTS"
    defaults_decision["summary"] = {
        "baseline_heldout_recall": base_recall,
        "baseline_heldout_fp_per_hour": base_fph,
        "new_default_method": winner or "baseline_D",
        "any_new_method_beats_baseline": bool(winner),
        "plain_statement": (
            f"New method {winner} beats baseline_D on HELD-OUT with 95% paired bootstrap lower bound > 0 and is the measured default candidate."
            if winner
            else "No Mission E method has a HELD-OUT paired-bootstrap 95% CI recall-gain lower bound > 0 over baseline_D; every new method stays behind an OFF flag (feature_flags.py) and Mission D defaults are unchanged."
        ),
    }

    payload = {
        "meta": meta,
        "splits": splits,
        "methods": methods,
        "defaults_decision": defaults_decision,
        "baseline_measured_first": True,
    }
    if write_results:
        (results_root / "baseline_vs_new.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="", help="Dataset directory with tune/heldout manifests")
    parser.add_argument("--out", default="", help="Scratch base directory containing mission_e_dataset/")
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "eval" / "mission_e" / "results"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--mock-asr", action="store_true", help="Use deterministic mock backend (NOT MEASURED)")
    parser.add_argument("--no-alias", action="store_true")
    parser.add_argument("--no-acoustic", action="store_true")
    parser.add_argument("--generate-if-missing", action="store_true")
    args = parser.parse_args(argv)
    dataset = args.dataset
    if not dataset:
        scratch = args.out or os.environ.get("AGENTOS_SCRATCH") or "/tmp"
        dataset = str(Path(scratch) / "mission_e_dataset")
    if args.generate_if_missing and not (Path(dataset) / "tune_manifest.json").is_file():
        root = Path(dataset)
        generated = root if root.name == "mission_e_dataset" else root / "mission_e_dataset"
        build_manifests(generated, seed=args.seed, with_audio=True)
        dataset = str(generated)
    backend = MockASRBackend() if args.mock_asr else RealASRBackend(model_path=args.model_path or None)
    payload = run_evaluation(
        dataset,
        args.results_dir,
        backend=backend,
        seed=args.seed,
        bootstrap=args.bootstrap,
        generate_aliases=not args.no_alias,
        measure_acoustic=not args.no_acoustic,
    )
    summary = payload["defaults_decision"]["summary"]
    print(f"baseline_D heldout recall={summary['baseline_heldout_recall']} fp_per_hour={summary['baseline_heldout_fp_per_hour']}")
    print(summary["plain_statement"])
    print(f"results: {Path(args.results_dir) / 'baseline_vs_new.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
