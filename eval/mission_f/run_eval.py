#!/usr/bin/env python3
"""Mission F deterministic baseline/final evaluation harness.

CLI::

    python eval/mission_f/run_eval.py --version lkg --split both \
        --out eval/mission_f/results/baseline_and_final.json \
        --seed 20261219 --scratch "$AGENTOS_SCRATCH"

Reuses Mission E helpers without editing them: ``bootstrap_metrics``,
``paired_bootstrap_gain``, ``TranscriptCache`` and the tiny baseline decode
configuration are loaded from ``eval/mission_e/run_eval.py``.  ``lkg`` is the
Mission D/LKG pipeline (cached tiny model, beam 5, no hotwords/initial_prompt).
``new`` is the opt-in configuration inside eval/mission_f only: a stronger
cached CT2 model (default small; ``--new-model`` can select tiny/small/medium/
turbo) plus hotwords/initial_prompt built from the Mission F keyword list.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
MISSION_E_DIR = PROJECT_ROOT / "eval" / "mission_e"
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audio_whisper.matcher import KeywordMatcher  # noqa: E402
from audio_whisper.transcriber import load_wav  # noqa: E402
import split as mf_split  # noqa: E402


def _load_mission_e_run_eval():
    path = MISSION_E_DIR / "run_eval.py"
    spec = importlib.util.spec_from_file_location("mission_f_mission_e_run_eval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


me = _load_mission_e_run_eval()
TranscriptCache = me.TranscriptCache
bootstrap_metrics = me.bootstrap_metrics
paired_bootstrap_gain = me.paired_bootstrap_gain

DEFAULT_THRESHOLD = 0.80
DEFAULT_SEED = mf_split.DEFAULT_SEED
TARGETS = tuple(mf_split.TARGETS)
BASE_LKG_SHA = "dc3de0e02be6017c68be194beb7f130cfcf2390b"
LKG_MATCHER_PATH = SCRIPT_DIR / "lkg_matcher.py"
LKG_MATCHER_SOURCE_SHA256 = "fc8167e5266d7bed21852c752eaa9d1e293d76834807b23c60e98bb4f06827d9"


def _load_lkg_matcher():
    spec = importlib.util.spec_from_file_location(
        "mission_f_lkg_matcher", LKG_MATCHER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_LKG_MATCHER_MODULE = _load_lkg_matcher()
LKGKeywordMatcher = _LKG_MATCHER_MODULE.KeywordMatcher
LKG_MATCHER_SHA256 = hashlib.sha256(LKG_MATCHER_PATH.read_bytes()).hexdigest()
MODEL_REPO_DIRS = {
    "tiny": "models--Systran--faster-whisper-tiny",
    "small": "models--Systran--faster-whisper-small",
    "medium": "models--Systran--faster-whisper-medium",
    "turbo": "models--deepdml--faster-whisper-large-v3-turbo-ct2",
}


def model_search_roots(
    scratch: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return explicit, reproducible Hugging Face hub roots to search for models.

    No other job's scratch directory is hard-coded: callers point at a cache via
    ``scratch``/``AGENTOS_SCRATCH``, ``MISSION_F_MODEL_HUB``, ``HF_HOME`` or the
    stable shared ``/opt/mission_e_cache/hf/hub`` location.
    """
    env = os.environ if environ is None else environ
    roots: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = str(path)
        if key not in seen:
            seen.add(key)
            roots.append(path)

    if scratch:
        add(Path(scratch) / "models_hf" / "hub")
    agentos_scratch = env.get("AGENTOS_SCRATCH")
    if agentos_scratch:
        add(Path(agentos_scratch) / "models_hf" / "hub")
    model_hub = env.get("MISSION_F_MODEL_HUB")
    if model_hub:
        add(Path(model_hub))
    add(Path("/opt/mission_e_cache/hf/hub"))
    hf_home = env.get("HF_HOME")
    if hf_home:
        add(Path(hf_home) / "hub")
    return roots


def find_model_path(name: str = "tiny", scratch: str | os.PathLike[str] | None = None) -> str:
    env_key = "MISSION_F_WHISPER_MODEL" if name == "tiny" else f"MISSION_F_NEW_MODEL_PATH"
    env = os.environ.get(env_key)
    if env and Path(env).is_dir():
        return env
    repo_dir = MODEL_REPO_DIRS.get(name, name)
    roots = model_search_roots(scratch)
    for base in roots:
        cand = base / repo_dir / "snapshots"
        if cand.is_dir():
            for child in sorted(cand.iterdir()):
                if (child / "model.bin").is_file() and (child / "config.json").is_file():
                    return str(child)
    if Path(name).is_dir():
        return str(Path(name))
    raise RuntimeError(
        f"no cached model for {name!r}; expected {repo_dir} under {[str(r) for r in roots]}"
    )


def _decode_kwargs(
    version: str,
    hotwords: str = "",
    initial_prompt: str = "",
    mode: str = "baseline",
    *,
    language: str = "vi",
) -> dict[str, object]:
    """Pure helper building faster-whisper kwargs for a decode call.

    Keyword bias (``hotwords`` / ``initial_prompt``) is injected only for the
    ``new`` version or an explicit ``hotwords`` decode mode; the ``lkg``
    baseline path stays bit-for-bit the Mission E decode configuration.
    Empty or whitespace-only strings are omitted after stripping.
    """
    kwargs: dict[str, object] = {
        "language": language,
        "vad_filter": True,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "no_repeat_ngram_size": 3,
        "beam_size": 5,
    }
    if version == "new" or mode == "hotwords":
        hotword_text = str(hotwords or "").strip()
        prompt_text = str(initial_prompt or "").strip()
        if hotword_text:
            kwargs["hotwords"] = hotword_text
        if prompt_text:
            kwargs["initial_prompt"] = prompt_text
    return kwargs


class MissionFASRBackend:
    """faster-whisper CPU int8 backend matching Mission E decode settings."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        model_name: str = "tiny",
        version: str = "lkg",
        hotwords: str = "",
        initial_prompt: str = "",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 8,
        language: str = "vi",
        scratch: str | os.PathLike[str] | None = None,
    ) -> None:
        path = model_path or find_model_path(model_name, scratch)
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise RuntimeError(f"faster-whisper unavailable: {exc}") from exc
        self.model_path = str(path)
        self.model_name = model_name
        self.version = version
        self.hotwords = hotwords
        self.initial_prompt = initial_prompt
        self.language = language
        self.model_label = f"faster-whisper {model_name} (local CT2 snapshot: {Path(path).name})"
        self.model = WhisperModel(path, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    def transcribe_audio(self, samples, mode: str = "baseline") -> tuple[str, float]:
        kwargs = _decode_kwargs(
            self.version,
            self.hotwords,
            self.initial_prompt,
            mode,
            language=self.language,
        )
        started = time.perf_counter()
        segments, _info = self.model.transcribe(samples, **kwargs)
        text = " ".join(str(getattr(seg, "text", "") or "").strip() for seg in segments).strip()
        return text, time.perf_counter() - started

    def transcribe_sample(self, sample, samples, mode: str = "baseline") -> tuple[str, float]:
        return self.transcribe_audio(samples, mode)


def load_dataset_manifest(dataset_dir: str | os.PathLike[str], split_name: str) -> dict[str, object]:
    path = Path(dataset_dir) / f"{split_name}_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing dataset manifest: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raise ValueError(f"Mission F manifest must be an object with samples: {path}")
    raw["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return raw


def _pearson_ci_percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * fraction
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return ordered[lo]
    w = idx - lo
    return ordered[lo] * (1.0 - w) + ordered[hi] * w


def _row_counts(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    expected_total = tp_total = fp_total = 0
    hours = 0.0
    kw_free_hours = 0.0
    kw_free_fp = 0
    class_counts = {target: {"expected": 0, "tp": 0, "fp": 0, "fn": 0} for target in TARGETS}
    for row in rows:
        expected = set(str(x) for x in (row.get("expected") or []))
        detected = set(str(x) for x in (row.get("detected") or []))
        duration = float(row.get("duration_s") or 0.0)
        expected_total += len(expected)
        tp_total += len(expected & detected)
        fp_total += len(detected - expected)
        hours += duration / 3600.0
        if not expected:
            kw_free_hours += duration / 3600.0
            kw_free_fp += len(detected)
        for target in TARGETS:
            if target in expected:
                class_counts[target]["expected"] += 1
                if target in detected:
                    class_counts[target]["tp"] += 1
                else:
                    class_counts[target]["fn"] += 1
            elif target in detected:
                class_counts[target]["fp"] += 1
    per_class: dict[str, dict[str, object]] = {}
    for target, c in class_counts.items():
        expected_n = int(c["expected"])
        tp_n = int(c["tp"])
        fp_n = int(c["fp"])
        precision = tp_n / (tp_n + fp_n) if (tp_n + fp_n) else 0.0
        recall = tp_n / expected_n if expected_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[target] = {
            "expected": expected_n,
            "tp": tp_n,
            "fp": fp_n,
            "fn": int(c["fn"]),
            "recall": round(recall, 6),
            "precision": round(precision, 6),
            "f1": round(f1, 6),
        }
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    recall = tp_total / expected_total if expected_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "clips": len(rows),
        "hours": round(hours, 6),
        "expected_total": expected_total,
        "tp": tp_total,
        "fp": fp_total,
        "fn": expected_total - tp_total,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "fp_keyword_free": kw_free_fp,
        "keyword_free_hours": round(kw_free_hours, 6),
        "fp_per_hour": round(kw_free_fp / kw_free_hours, 6) if kw_free_hours > 0 else 0.0,
        "fp_all_per_hour": round(fp_total / hours, 6) if hours > 0 else 0.0,
        "per_class": per_class,
        "counts": {
            "expected": expected_total,
            "tp": tp_total,
            "fp": fp_total,
            "fn": expected_total - tp_total,
            "by_class": class_counts,
        },
    }


def _f1_ci(
    rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = 12345,
) -> list[float]:
    if not rows:
        return [0.0, 0.0]
    compiled = []
    for row in rows:
        expected = set(str(x) for x in (row.get("expected") or []))
        detected = set(str(x) for x in (row.get("detected") or []))
        compiled.append((len(expected), len(expected & detected), len(detected - expected)))
    rng = random.Random(int(seed))
    values: list[float] = []
    n = len(compiled)
    for _ in range(max(1, int(n_boot))):
        exp_total = tp_total = fp_total = 0
        for _i in range(n):
            e, tp, fp = compiled[rng.randrange(n)]
            exp_total += e
            tp_total += tp
            fp_total += fp
        precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
        recall = tp_total / exp_total if exp_total else 0.0
        values.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return [
        round(_pearson_ci_percentile(values, 0.025), 6),
        round(_pearson_ci_percentile(values, 0.975), 6),
    ]


def summarize_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    counts = _row_counts(rows)
    boot = bootstrap_metrics(rows, n_boot=n_boot, seed=seed)
    neg_rows = [row for row in rows if not (row.get("expected") or [])]
    neg_boot = bootstrap_metrics(neg_rows, n_boot=n_boot, seed=seed + 17)
    boot["f1_ci95"] = _f1_ci(rows, n_boot=n_boot, seed=seed + 31)
    boot["keyword_free_fp_per_hour_ci95"] = neg_boot.get("fp_per_hour_ci95", [0.0, 0.0])
    boot["fp_per_hour_ci95_note"] = "fp_per_hour_ci95 is over all clips; keyword_free_fp_per_hour_ci95 over keyword-free clips"
    payload = dict(counts)
    payload["bootstrap"] = boot
    payload["per_class"] = counts["per_class"]
    return payload


def matcher_for_version(version: str, threshold: float = DEFAULT_THRESHOLD):
    """Baseline (``lkg``) scores with the vendored LKG matcher; new with candidate."""
    matcher_cls = LKGKeywordMatcher if version == "lkg" else KeywordMatcher
    return matcher_cls(list(TARGETS), threshold=threshold)


def score_rows(
    samples: Sequence[Mapping[str, object]],
    transcripts: Mapping[str, Mapping[str, object]],
    version: str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict[str, object]]:
    matcher = matcher_for_version(version, threshold)
    rows: list[dict[str, object]] = []
    for sample in samples:
        entry = transcripts[str(sample["id"])]
        text = str(entry.get("hotwords" if version == "new" else "baseline", ""))
        matches = matcher.find_matches(text or "")
        detected = sorted({m.keyword for m in matches if float(m.similarity) + 1e-12 >= float(threshold)})
        expected = list(sample.get("keywords") or [])
        rows.append({
            "id": sample["id"],
            "snr_db": sample.get("snr_db"),
            "duration_s": sample.get("duration_s"),
            "expected": expected,
            "detected": detected,
            "noise": sample.get("noise"),
            "overlap": sample.get("overlap"),
            "negative_type": sample.get("negative_type", ""),
            "keyword_free": not expected,
        })
    return rows


def _decode_config(version: str, backend, threshold: float) -> dict[str, object]:
    return {
        "version": version,
        "model": getattr(backend, "model_label", type(backend).__name__),
        "model_path": getattr(backend, "model_path", ""),
        "mode": "hotwords" if version == "new" else "baseline",
        "hotwords": getattr(backend, "hotwords", "") if version == "new" else "",
        "initial_prompt": getattr(backend, "initial_prompt", "") if version == "new" else "",
        "threshold": float(threshold),
        "decode": {
            "language": "vi", "vad_filter": True, "temperature": 0.0,
            "condition_on_previous_text": False, "no_repeat_ngram_size": 3, "beam_size": 5,
        },
    }


def transcribe_run(
    dataset_dir: str | os.PathLike[str],
    split_name: str,
    samples: Sequence[Mapping[str, object]],
    backend,
    *,
    version: str,
    scratch: str | os.PathLike[str],
    cache_tag: str,
) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
    dataset_root = Path(dataset_dir)
    mode = "hotwords" if version == "new" else "baseline"
    cfg_hash = hashlib.sha256(
        json.dumps(_decode_config(version, backend, DEFAULT_THRESHOLD), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:12]
    cache_path = Path(scratch) / "asr_cache" / f"{version}_{cache_tag}_{split_name}_{cfg_hash}.json"
    cache = TranscriptCache(cache_path, backend)
    transcripts: dict[str, dict[str, object]] = {}
    timing: list[float] = []
    rtf: list[float] = []
    cold_decodes = 0
    cache_hits = 0
    for sample in samples:
        wav_path = Path(str(sample.get("audio_path") or sample.get("wav") or ""))
        if not wav_path.is_absolute():
            wav_path = dataset_root / wav_path
        audio = load_wav(wav_path)
        cache_sample = dict(sample)
        cache_sample["id"] = f"{sample['id']}|{str(sample.get('sha256', ''))[:12]}"
        key = f"{cache_sample['id']}|{mode}"
        hit = key in cache.data
        text, elapsed = cache.get(cache_sample, audio, mode)
        if hit:
            cache_hits += 1
        else:
            cold_decodes += 1
        transcripts[str(sample["id"])] = {mode: text, f"{mode}_elapsed_s": float(elapsed)}
        timing.append(float(elapsed))
        duration = max(1e-6, float(sample.get("duration_s") or audio.size / 16000.0))
        rtf.append(float(elapsed) / duration)
    cache.save()
    info = {
        "cache_path": str(cache_path),
        "cache_hits": cache_hits,
        "cold_decodes": cold_decodes,
        "first_run_was_cold": cold_decodes > 0,
        "mean_clip_s": round(sum(timing) / len(timing), 6) if timing else 0.0,
        "mean_rtf": round(sum(rtf) / len(rtf), 6) if rtf else 0.0,
    }
    return transcripts, info


def _dataset_leakage_check(
    dataset_dir: str | os.PathLike[str],
    split_manifest_path: str | os.PathLike[str],
) -> dict[str, object]:
    split_manifest = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    for split_name in ("dev", "heldout"):
        manifest = load_dataset_manifest(dataset_dir, split_name)
        for sample in manifest.get("samples", []):
            records.append({
                "split": split_name,
                "speaker": sample.get("speaker"),
                "utterance_id": sample.get("utterance_id") or sample.get("source_id"),
                "noise_seed": sample.get("noise_seed"),
                "tts_engine": sample.get("tts_engine"),
                "carrier": sample.get("carrier"),
            })
    combined = dict(split_manifest)
    combined["records"] = records
    mf_split.check_no_leakage(combined)
    return {
        "passed": True,
        "records_checked": len(records),
        "manifest_sha256": hashlib.sha256(Path(split_manifest_path).read_bytes()).hexdigest(),
        "detail": "speaker, utterance/source id, TTS engine, carrier and noise-seed disjointness verified",
    }


def evaluate_version(
    *,
    version: str,
    dataset_dir: str | os.PathLike[str],
    split_names: Sequence[str],
    backend,
    seed: int = DEFAULT_SEED,
    runs: int = 3,
    bootstrap: int = 1000,
    threshold: float = DEFAULT_THRESHOLD,
    scratch: str | os.PathLike[str] | None = None,
    split_manifest_path: str | os.PathLike[str] | None = None,
) -> dict[str, object]:
    dataset_root = Path(dataset_dir)
    scratch_root = Path(scratch or os.environ.get("AGENTOS_SCRATCH") or "/tmp")
    cache_tag = hashlib.sha256(
        (str(getattr(backend, "model_label", type(backend).__name__)) + str(getattr(backend, "model_path", ""))).encode()
    ).hexdigest()[:10]
    result: dict[str, object] = {"meta": _decode_config(version, backend, threshold)}
    result["meta"].update({
        "matcher": (
            "eval/mission_f/lkg_matcher.py" if version == "lkg"
            else "audio_whisper/matcher.py"
        ),
        "lkg_matcher_sha256": LKG_MATCHER_SHA256,
        "lkg_matcher_source_sha256": LKG_MATCHER_SOURCE_SHA256,
    })
    leakage = _dataset_leakage_check(dataset_root, split_manifest_path or mf_split.DEFAULT_MANIFEST)
    result["leakage_check"] = leakage
    for split_name in split_names:
        manifest = load_dataset_manifest(dataset_root, split_name)
        samples = list(manifest.get("samples") or [])
        cache_path = (
            scratch_root / "asr_cache" / f"{version}_{cache_tag}_{split_name}_"
            f"{hashlib.sha256(json.dumps(_decode_config(version, backend, threshold), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]}.json"
        )
        cache = TranscriptCache(cache_path, backend)
        mode = "hotwords" if version == "new" else "baseline"
        run_metrics: list[dict[str, object]] = []
        run_walls: list[float] = []
        rows: list[dict[str, object]] = []
        total_cold = 0
        total_hits = 0
        mean_clip = 0.0
        mean_rtf = 0.0
        for run_idx in range(max(1, int(runs))):
            started = time.perf_counter()
            transcripts: dict[str, dict[str, object]] = {}
            timings: list[float] = []
            for sample in samples:
                wav_path = Path(str(sample.get("audio_path") or sample.get("wav") or ""))
                if not wav_path.is_absolute():
                    wav_path = dataset_root / wav_path
                audio = load_wav(wav_path)
                cache_sample = dict(sample)
                cache_sample["id"] = f"{sample['id']}|{str(sample.get('sha256', ''))[:12]}"
                key = f"{cache_sample['id']}|{mode}"
                hit = key in cache.data
                text, elapsed = cache.get(cache_sample, audio, mode)
                if run_idx == 0:
                    if hit:
                        total_hits += 1
                    else:
                        total_cold += 1
                transcripts[str(sample["id"])] = {mode: text, f"{mode}_elapsed_s": float(elapsed)}
                timings.append(float(elapsed))
                if not hit and len(timings) % 5 == 0:
                    cache.save()
                    print(f"[{version}/{split_name}] decoded {len(timings)}/{len(samples)} run={run_idx}", file=sys.stderr, flush=True)
            cache.save()
            rows = score_rows(samples, transcripts, version, threshold=threshold)
            summary = summarize_rows(rows, n_boot=bootstrap, seed=seed + (0 if split_name == "dev" else 1))
            run_metrics.append({
                key: summary[key] for key in ("precision", "recall", "f1", "tp", "fp", "fn", "fp_per_hour", "fp_keyword_free")
            })
            run_walls.append(time.perf_counter() - started)
            mean_clip = round(sum(timings) / len(timings), 6) if timings else 0.0
            mean_rtf = round(
                sum(float(transcripts[str(s["id"])][f"{mode}_elapsed_s"]) for s in samples)
                / max(1e-6, sum(float(s.get("duration_s") or 0.0) for s in samples)),
                6,
            )
        variance = {}
        for key in ("precision", "recall", "f1", "fp_per_hour"):
            values = [float(item[key]) for item in run_metrics]
            variance[key] = round(statistics.pvariance(values) if len(values) > 1 else 0.0, 12)
        summary["outcomes"] = [
            {
                "id": row["id"],
                "snr_db": row["snr_db"],
                "duration_s": row["duration_s"],
                "expected": row["expected"],
                "detected": row["detected"],
            }
            for row in rows
        ]
        summary["repeated_run_variance"] = variance
        summary["run_metrics"] = run_metrics
        summary["runs"] = len(run_metrics)
        summary["transcribe"] = {
            "cache_path": str(cache_path),
            "cache_hits_first_run": total_hits,
            "cold_decodes_first_run": total_cold,
            "first_run_was_cold": total_cold > 0,
            "mean_clip_s": mean_clip,
            "mean_rtf": mean_rtf,
            "run_walls_s": [round(w, 4) for w in run_walls],
        }
        summary["manifest_sha256"] = manifest.get("manifest_sha256", "")
        summary["counts"] = dict(summary["counts"])
        summary["leakage_check"] = leakage
        result[split_name] = summary
    return result


def paired_f1_gain(
    baseline_rows: Sequence[Mapping[str, object]],
    method_rows: Sequence[Mapping[str, object]],
    *,
    n_boot: int = 1000,
    seed: int = 12345,
) -> dict[str, object]:
    base_by = {str(r["id"]): r for r in baseline_rows}
    meth_by = {str(r["id"]): r for r in method_rows}
    ids = sorted(set(base_by) & set(meth_by))

    def _stats(row: Mapping[str, object]) -> tuple[int, int, int]:
        e = set(str(x) for x in (row.get("expected") or []))
        d = set(str(x) for x in (row.get("detected") or []))
        return len(e), len(e & d), len(d - e)

    compiled = [(ids[i], _stats(base_by[cid]), _stats(meth_by[cid])) for i, cid in enumerate(ids)]
    rng = random.Random(int(seed))
    gains: list[float] = []
    n = len(compiled)
    if n == 0:
        return {"gain_mean": 0.0, "gain_ci95": [0.0, 0.0], "se": 0.0, "lower_bound": 0.0, "n_boot": n_boot, "seed": seed}
    for _ in range(max(1, int(n_boot))):
        b_exp = b_tp = b_fp = m_exp = m_tp = m_fp = 0
        for _i in range(n):
            _, (be, btp, bfp), (mexp, mtp, mfp) = compiled[rng.randrange(n)]
            b_exp += be; b_tp += btp; b_fp += bfp
            m_exp += mexp; m_tp += mtp; m_fp += mfp
        bp = b_tp / (b_tp + b_fp) if (b_tp + b_fp) else 0.0
        br = b_tp / b_exp if b_exp else 0.0
        bf1 = 2 * bp * br / (bp + br) if (bp + br) else 0.0
        mp = m_tp / (m_tp + m_fp) if (m_tp + m_fp) else 0.0
        mr = m_tp / m_exp if m_exp else 0.0
        mf1 = 2 * mp * mr / (mp + mr) if (mp + mr) else 0.0
        gains.append(mf1 - bf1)
    mean_gain = sum(gains) / len(gains)
    se = statistics.pstdev(gains) if len(gains) > 1 else 0.0
    ordered = sorted(gains)
    return {
        "gain_mean": round(mean_gain, 6),
        "gain_ci95": [
            round(_pearson_ci_percentile(ordered, 0.025), 6),
            round(_pearson_ci_percentile(ordered, 0.975), 6),
        ],
        "lower_bound": round(_pearson_ci_percentile(gains, 0.025), 6),
        "se": round(se, 6),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "clips_paired": n,
    }


def compute_comparison(
    baseline: Mapping[str, object],
    new: Mapping[str, object],
    *,
    baseline_rows: Sequence[Mapping[str, object]] | None = None,
    new_rows: Sequence[Mapping[str, object]] | None = None,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    f1_gain = round(float(new.get("f1", 0.0)) - float(baseline.get("f1", 0.0)), 6)
    recall_gain = round(float(new.get("recall", 0.0)) - float(baseline.get("recall", 0.0)), 6)
    fp_not_worse = float(new.get("fp_per_hour", 0.0)) <= float(baseline.get("fp_per_hour", 0.0)) + 1e-9
    result: dict[str, object] = {
        "f1_gain": f1_gain,
        "recall_gain": recall_gain,
        "fp_per_hour_not_worse": fp_not_worse,
        "target_rule": "f1_gain >= max(0.05, 2*paired_bootstrap_se) and paired_ci95_lower > 0 and keyword_free_fp_per_hour <= baseline",
    }
    if baseline_rows is not None and new_rows is not None:
        paired = paired_f1_gain(baseline_rows, new_rows, n_boot=n_boot, seed=seed)
        paired_recall = paired_bootstrap_gain(baseline_rows, new_rows, n_boot=n_boot, seed=seed)
        threshold = max(0.05, 2.0 * float(paired["se"]))
        result.update({
            "paired_f1": paired,
            "paired_recall": paired_recall,
            "required_margin": round(threshold, 6),
            "meets_rule": bool(
                f1_gain >= threshold - 1e-12
                and float(paired["lower_bound"]) > 0.0
                and fp_not_worse
            ),
        })
    return result


_OUTCOME_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_OUTCOME_FORMAT = "one char per clip in manifest order: (expected_mask<<3)|detected_mask over TARGETS"


def encode_outcomes(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    chars: list[str] = []
    index_of = {target: i for i, target in enumerate(TARGETS)}
    for row in rows:
        expected = {str(x) for x in (row.get("expected") or [])}
        detected = {str(x) for x in (row.get("detected") or [])}
        exp_mask = sum(1 << index_of[target] for target in expected if target in index_of)
        det_mask = sum(1 << index_of[target] for target in detected if target in index_of)
        chars.append(_OUTCOME_ALPHABET[(exp_mask << 3) | det_mask])
    return {
        "format": _OUTCOME_FORMAT,
        "encoding": "".join(chars),
        "clips": len(chars),
    }


def decode_outcomes(block: Mapping[str, object]) -> list[dict[str, object]]:
    compact = block.get("outcomes_compact")
    if not isinstance(compact, Mapping):
        rows = block.get("outcomes")
        if isinstance(rows, list) and rows:
            compact = encode_outcomes(rows)
        else:
            return []
    encoding = str(compact.get("encoding") or "")
    decoded: list[dict[str, object]] = []
    for index, char in enumerate(encoding):
        value = _OUTCOME_ALPHABET.find(char)
        if value < 0:
            continue
        exp_mask = (value >> 3) & 7
        det_mask = value & 7
        expected = [TARGETS[i] for i in range(len(TARGETS)) if exp_mask & (1 << i)]
        detected = [TARGETS[i] for i in range(len(TARGETS)) if det_mask & (1 << i)]
        decoded.append({
            "id": f"row_{index}",
            "expected": expected,
            "detected": detected,
            "duration_s": 0.0,
        })
    return decoded


def _compact_outcomes_in_block(block: dict[str, object]) -> None:
    rows = block.get("outcomes")
    if isinstance(rows, list):
        block["outcomes_compact"] = encode_outcomes(rows)
        block.pop("outcomes", None)
    for key in ("leakage_check",):
        if isinstance(block.get(key), dict):
            block[key] = dict(block[key])


def _merge_output(out_path: Path, version: str, payload: dict[str, object], split_names: Sequence[str]) -> dict[str, object]:
    existing: dict[str, object] = {}
    if out_path.is_file():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"corrupt Mission F results JSON at {out_path}: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                f"corrupt Mission F results JSON at {out_path}: "
                f"expected top-level object, got {type(loaded).__name__}"
            )
        existing = loaded
    key = "baseline" if version == "lkg" else "final"
    section = existing.get(key) if isinstance(existing.get(key), dict) else {}
    for split_name in split_names:
        if split_name in payload:
            section[split_name] = payload[split_name]
    existing[key] = section
    existing.setdefault("meta", {})
    existing["meta"].update({
        "mission": "mission_f",
        "base_lkg": BASE_LKG_SHA,
        "eval_harness": "eval/mission_f/run_eval.py",
        "lkg_matcher_sha256": LKG_MATCHER_SHA256,
        "lkg_matcher_source_sha256": LKG_MATCHER_SOURCE_SHA256,
        "lkg_matcher": "eval/mission_f/lkg_matcher.py",
        "seed": DEFAULT_SEED,
        "noise_conditions": {
            "snrs_db": [10.0, 5.0, 0.0, -5.0],
            "noises": ["babble", "keyboard", "room"],
            "overlap": True,
            "sir_db": 3.0,
            "codec": "ffmpeg libopus 16 kbit/s + 3% 20 ms packet loss + AGC",
        },
        "leakage_check": payload.get("leakage_check"),
    })
    existing["leakage_check"] = payload.get("leakage_check")
    baseline = existing.get("baseline") if isinstance(existing.get("baseline"), dict) else {}
    new = existing.get("final") if isinstance(existing.get("final"), dict) else {}
    if isinstance(baseline.get("heldout"), dict) and isinstance(new.get("heldout"), dict):
        comparisons = {}
        for split_name in ("heldout", "dev"):
            base_block = baseline.get(split_name)
            new_block = new.get(split_name)
            if isinstance(base_block, dict) and isinstance(new_block, dict):
                comparisons[split_name] = compute_comparison(
                    base_block,
                    new_block,
                    baseline_rows=decode_outcomes(base_block),
                    new_rows=decode_outcomes(new_block),
                    n_boot=1000,
                    seed=DEFAULT_SEED,
                )
            else:
                comparisons[split_name] = None
        existing["comparison"] = comparisons
    for section in (baseline, new):
        for split_name in ("dev", "heldout"):
            block = section.get(split_name)
            if isinstance(block, dict):
                _compact_outcomes_in_block(block)
    return existing


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission F eval harness")
    parser.add_argument("--version", choices=("lkg", "new"), required=True)
    parser.add_argument("--split", choices=("dev", "heldout", "both"), default="both")
    parser.add_argument("--out", default=str(SCRIPT_DIR / "results" / "baseline_and_final.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--scratch", default=os.environ.get("AGENTOS_SCRATCH") or "/tmp")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--new-model", default="small", choices=tuple(MODEL_REPO_DIRS))
    parser.add_argument("--new-model-path", default=None)
    hotword_group = parser.add_mutually_exclusive_group()
    hotword_group.add_argument("--new-hotwords", dest="new_hotwords", action="store_true", default=True)
    hotword_group.add_argument("--no-new-hotwords", dest="new_hotwords", action="store_false")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--new-initial-prompt", dest="new_initial_prompt", action="store_true", default=True
    )
    prompt_group.add_argument(
        "--no-new-initial-prompt", dest="new_initial_prompt", action="store_false"
    )
    parser.add_argument("--split-manifest", default=str(mf_split.DEFAULT_MANIFEST))
    parser.add_argument("--mock-asr", action="store_true", help="tests only: deterministic empty transcripts, no model load")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    scratch = Path(args.scratch)
    dataset = Path(args.dataset) if args.dataset else scratch / "mission_f_dataset"
    split_names = ["dev", "heldout"] if args.split == "both" else [args.split]

    if args.mock_asr:
        class _Mock:
            model_label = "MOCK ASR (NOT MEASURED)"
            model_path = ""
            hotwords = ""
            initial_prompt = ""

            def transcribe_sample(self, sample, samples, mode="baseline"):
                return "", 0.0

        backend = _Mock()
    elif args.version == "lkg":
        backend = MissionFASRBackend(
            model_name="tiny", version="lkg", scratch=scratch,
        )
    else:
        hotwords = ", ".join(TARGETS) if args.new_hotwords else ""
        initial_prompt = (
            "Các từ khóa cần chú ý: " + ", ".join(TARGETS) + "."
            if args.new_initial_prompt
            else ""
        )
        backend = MissionFASRBackend(
            model_path=args.new_model_path,
            model_name=args.new_model,
            version="new",
            hotwords=hotwords,
            initial_prompt=initial_prompt,
            scratch=scratch,
        )
    payload = evaluate_version(
        version=args.version,
        dataset_dir=dataset,
        split_names=split_names,
        backend=backend,
        seed=args.seed,
        runs=args.runs,
        bootstrap=args.bootstrap,
        threshold=args.threshold,
        scratch=scratch,
        split_manifest_path=args.split_manifest,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged = _merge_output(out_path, args.version, payload, split_names)
    out_path.write_text(
        json.dumps(merged, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    printable = {
        split: {
            k: payload[split][k]
            for k in ("clips", "expected_total", "tp", "fp", "fn", "precision", "recall", "f1", "fp_per_hour", "keyword_free_hours")
        }
        for split in split_names if split in payload
    }
    printable["leakage_check"] = payload.get("leakage_check")
    print(json.dumps(printable, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
