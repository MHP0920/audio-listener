#!/usr/bin/env python3
"""Mission F seeded evaluation-set builder (audio in scratch only).

Builds dev and held-out manifests using the committed ``split_manifest.json``
speaker/TTS/carrier/noise-seed split.  Every clip goes through a Zoom-like
chain: synthetic RIR, background noise (babble/keyboard/room) at SNR
10/5/0/-5 dB, optional overlapping speech at a stated SIR, FFmpeg libopus
16 kbit/s codec round-trip, ~3% 20 ms packet loss and AGC.  A keyword-free
negative set (>= 30 minutes per split by default) is built for FP/hour.

Reuse policy: imports Mission E helpers from ``eval/mission_e`` without editing
them; writes audio and manifests ONLY under ``--out`` (scratch / never git).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
MISSION_E_DIR = PROJECT_ROOT / "eval" / "mission_e"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import split as mf_split  # noqa: E402


def _load_mission_e_generate_dataset():
    path = MISSION_E_DIR / "generate_dataset.py"
    spec = importlib.util.spec_from_file_location("mission_f_mission_e_generate_dataset", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


meg = _load_mission_e_generate_dataset()

DEFAULT_OUT = Path(os.environ.get("AGENTOS_SCRATCH") or "/tmp") / "mission_f_dataset"
TARGETS = ("Cao Minh", "Thảo Vy", "cô gái")
SNRS = (10.0, 5.0, 0.0, -5.0)
NOISES = ("babble", "keyboard", "room")
OVERLAPS = (False, True)
DEFAULT_REPS = 5
SIR_DB = 3.0
DEFAULT_NEG_CLIPS_PER_SPLIT = 90
DEFAULT_NEG_DURATION_S = 20.0
CODEC_BITRATE = "16k"
PACKET_LOSS = 0.03

HARD_NEGATIVE_TEXTS = (
    "Trong ngăn kéo không có gì cả.",
    "Phòng họp tối qua có gì cả đâu.",
    "Con gái họ vừa thi đậu đại học.",
    "Hai con gái anh đều học trường này.",
    "Cô con gái nhỏ đang chơi ngoài sân.",
    "Chả có gì hết trong tủ lạnh.",
    "Hay subscribe cho kênh để xem video mới.",
    "Đừng quên subscribe kênh này nhé.",
)


def _engine_tuple(raw: Sequence[object]) -> tuple:
    name = str(raw[0])
    param = raw[1]
    if name == "espeak" and isinstance(param, (list, tuple)):
        return (name, (str(param[0]), int(param[1])))
    return (name, float(param))


def _norm_has_target(text: str, targets: Sequence[str] = TARGETS) -> bool:
    folded = " " + meg.norm_text(text) + " "
    return any(" " + meg.norm_text(target) + " " in folded for target in targets)


def _pad_or_trim(samples: np.ndarray, seconds: float) -> np.ndarray:
    want = int(round(float(seconds) * meg.SAMPLE_RATE))
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size >= want:
        return data[:want]
    return np.concatenate([data, np.zeros(want - data.size, dtype=np.float32)])


def _tile_audio(pieces: Sequence[np.ndarray], seconds: float, rng: random.Random) -> np.ndarray:
    want = int(round(float(seconds) * meg.SAMPLE_RATE))
    gap = np.zeros(int(0.12 * meg.SAMPLE_RATE), dtype=np.float32)
    chunks: list[np.ndarray] = []
    total = 0
    guard = 0
    while total < want and guard < 500:
        guard += 1
        piece = pieces[rng.randrange(len(pieces))] if len(pieces) > 1 else pieces[0]
        if piece.size == 0:
            continue
        chunks.append(piece)
        chunks.append(gap)
        total += piece.size + gap.size
    if not chunks:
        return np.zeros(want, dtype=np.float32)
    out = np.concatenate(chunks)
    return _pad_or_trim(out, seconds)


def _zoom_codec(samples: np.ndarray, out_dir: Path, rng: random.Random) -> np.ndarray:
    """FFmpeg libopus 16k bit/s + 3% 20 ms packet loss + AGC."""
    work = out_dir / "audio"
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "_tmp_codec_mf.wav"
    meg.write_wav(tmp, samples)
    try:
        data = meg.ffmpeg_codec(tmp, out_dir, bitrate=CODEC_BITRATE)
    finally:
        tmp.unlink(missing_ok=True)
    if data.size != samples.size:
        fixed = np.zeros_like(samples)
        take = min(data.size, fixed.size)
        fixed[:take] = data[:take]
        data = fixed
    data = meg.packet_loss(data, PACKET_LOSS, rng)
    return meg.agc(data)


def _load_split_vivos(vivos_dir: Path | None, speakers: Sequence[str]) -> list[dict[str, object]]:
    """Keyword-free VIVOS utterances belonging exclusively to split speakers."""
    if not vivos_dir or not vivos_dir.is_dir():
        return []
    items: list[dict[str, object]] = []
    speaker_set = set(speakers)
    seen: set[str] = set()
    for source_split in ("train", "test"):
        index = meg.load_vivos_split(vivos_dir, source_split)
        for uid, meta in index.items():
            if uid in seen:
                continue
            speaker = uid.split("_", 1)[0]
            if speaker not in speaker_set:
                continue
            if _norm_has_target(str(meta.get("text") or "")):
                continue
            seen.add(uid)
            items.append({
                "utterance_id": uid,
                "speaker": speaker,
                "text": meta.get("text", ""),
                "wav": meta.get("wav"),
            })
    items.sort(key=lambda row: str(row["utterance_id"]))
    return items


def build_dataset(
    out_dir: str | os.PathLike[str] | None = None,
    *,
    seed: int = mf_split.DEFAULT_SEED,
    vivos_dir: str | os.PathLike[str] = "/opt/mission_e_cache/vivos",
    reps: int = DEFAULT_REPS,
    negative_clips_per_split: int = DEFAULT_NEG_CLIPS_PER_SPLIT,
    negative_duration_s: float = DEFAULT_NEG_DURATION_S,
    with_audio: bool = True,
    manifest_path: str | os.PathLike[str] | None = None,
) -> dict[str, object]:
    out = Path(out_dir or DEFAULT_OUT)
    out.mkdir(parents=True, exist_ok=True)
    vivos = Path(vivos_dir)
    vivos_arg = vivos if vivos.is_dir() else None
    split_manifest_path = Path(manifest_path) if manifest_path else mf_split.DEFAULT_MANIFEST
    if split_manifest_path.is_file():
        split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        mf_split.check_no_leakage(split_manifest)
    else:
        split_manifest = mf_split.build_manifest(seed=seed, vivos_dir=vivos_arg)

    tts_cache = out / "tts_cache"
    tts_cache.mkdir(parents=True, exist_ok=True)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    manifests: dict[str, dict[str, object]] = {}
    all_records: list[dict[str, object]] = []
    tts_audio_cache: dict[str, np.ndarray] = {}

    for split_name in ("dev", "heldout"):
        speakers = list(split_manifest[f"speakers_{split_name}"])
        engines = [_engine_tuple(e) for e in split_manifest[f"tts_engines_{split_name}"]]
        carriers = {t: list(v) for t, v in split_manifest[f"carrier_templates_{split_name}"].items()}
        vivos_items = _load_split_vivos(vivos_arg, speakers)
        vivos_wavs: list[tuple[dict[str, object], np.ndarray]] = []
        for item in vivos_items[:120]:
            try:
                vivos_wavs.append((item, meg.load_wav(str(item["wav"]))))
            except Exception:
                continue
        babble_pool = [wav for _item, wav in vivos_wavs[:40]]
        if not babble_pool:
            rng0 = random.Random(seed + (0 if split_name == "dev" else 1))
            babble_pool = [meg.keyboard_noise(2.0, rng0) + meg.room_noise(2.0, rng0) for _ in range(4)]

        def _tts(text: str, engine: tuple) -> np.ndarray:
            key = f"{engine}|{meg.norm_text(text)}"
            if key in tts_audio_cache:
                return tts_audio_cache[key]
            data = meg.synth_tts(text, engine, tts_cache)
            tts_audio_cache[key] = data
            return data

        samples: list[dict[str, object]] = []
        cond_index = 0
        for target in TARGETS:
            target_carriers = carriers[target]
            for snr in SNRS:
                for noise_kind in NOISES:
                    for overlap in OVERLAPS:
                        for rep in range(int(reps)):
                            noise_seed = mf_split.assign_noise_seeds(split_name, cond_index * 100 + rep)
                            rng = random.Random(noise_seed)
                            carrier = target_carriers[rep % len(target_carriers)]
                            engine = engines[(cond_index + rep) % len(engines)]
                            clean = _tts(carrier, engine)
                            duration = max(3.5, min(12.0, float(clean.size) / meg.SAMPLE_RATE + 0.4))
                            speech = _pad_or_trim(clean, duration)
                            speech = meg.fftconvolve(speech, meg.synth_rir(rng=rng))
                            sir_db = None
                            if overlap:
                                sir_db = float(SIR_DB)
                                if vivos_wavs:
                                    _it, inter = vivos_wavs[rng.randrange(len(vivos_wavs))]
                                else:
                                    inter = _tile_audio(babble_pool, duration, rng)
                                inter = _pad_or_trim(inter, duration)
                                target_pow = float(np.mean(speech ** 2)) or 1e-9
                                inter_pow = float(np.mean(inter ** 2)) or 1e-9
                                inter = inter * float(np.sqrt(target_pow / (inter_pow * (10 ** (sir_db / 10.0)))))
                                speech = speech + inter
                            noise = meg.make_noise_bed(noise_kind, duration, rng, babble_pool)
                            mixed = meg.mix_speech_noise(speech, noise, float(snr), rng)
                            mixed = _zoom_codec(mixed, out, rng)
                            clip_id = (
                                f"mf_{split_name}_pos_t{TARGETS.index(target)}"
                                f"_s{int(snr)}_{noise_kind}_{'ov' if overlap else 'no'}_{rep:02d}"
                            )
                            record = {
                                "id": clip_id,
                                "split": split_name,
                                "target": target,
                                "keywords": [target],
                                "targets": [target],
                                "reference": carrier,
                                "text": carrier,
                                "snr_db": float(snr),
                                "noise": noise_kind,
                                "overlap": bool(overlap),
                                "sir_db": sir_db,
                                "condition": "zoom_codec",
                                "channel": "codec",
                                "codec": True,
                                "codec_bitrate": CODEC_BITRATE,
                                "packet_loss_rate": PACKET_LOSS,
                                "source": "tts",
                                "source_type": "tts",
                                "source_id": (
                                    "tts_"
                                    + hashlib.sha256(
                                        f"{split_name}|{engine}|{meg.norm_text(carrier)}|{noise_seed}".encode("utf-8")
                                    ).hexdigest()[:16]
                                ),
                                "tts_engine": [engine[0], list(engine[1]) if isinstance(engine[1], tuple) else engine[1]],
                                "noise_seed": int(noise_seed),
                                "carrier": carrier,
                                "real_speech": False,
                                "tts_fallback": True,
                                "negative_type": "",
                            }
                            if with_audio:
                                wav_path = audio_dir / f"{clip_id}.wav"
                                payload = meg.write_wav(wav_path, mixed)
                                record["sha256"] = hashlib.sha256(payload).hexdigest()
                                record["audio_path"] = str(wav_path)
                            else:
                                record["sha256"] = hashlib.sha256(clip_id.encode("utf-8")).hexdigest()
                                record["audio_path"] = ""
                            record["duration_s"] = round(mixed.size / meg.SAMPLE_RATE, 3)
                            record["wav"] = record["audio_path"]
                            samples.append(record)
                        cond_index += 1

        real_pos_added = 0
        for item, clean in vivos_wavs:
            if real_pos_added >= 8:
                break
            if not _norm_has_target(str(item.get("text") or ""), ("cô gái",)):
                continue
            noise_seed = mf_split.assign_noise_seeds(split_name, 900000 + real_pos_added)
            rng = random.Random(noise_seed)
            snr = SNRS[real_pos_added % len(SNRS)]
            noise_kind = NOISES[real_pos_added % len(NOISES)]
            overlap = bool(real_pos_added % 2)
            speech = meg.fftconvolve(clean.astype(np.float32), meg.synth_rir(rng=rng))
            duration = max(3.5, min(12.0, float(speech.size) / meg.SAMPLE_RATE + 0.4))
            speech = _pad_or_trim(speech, duration)
            sir_db = None
            if overlap and vivos_wavs:
                sir_db = float(SIR_DB)
                inter = _pad_or_trim(vivos_wavs[rng.randrange(len(vivos_wavs))][1], duration)
                tp = float(np.mean(speech ** 2)) or 1e-9
                ip = float(np.mean(inter ** 2)) or 1e-9
                speech = speech + inter * float(np.sqrt(tp / (ip * (10 ** (sir_db / 10.0)))))
            noise = meg.make_noise_bed(noise_kind, duration, rng, babble_pool)
            mixed = _zoom_codec(meg.mix_speech_noise(speech, noise, float(snr), rng), out, rng)
            clip_id = f"mf_{split_name}_realpos_{real_pos_added:02d}"
            record = {
                "id": clip_id,
                "split": split_name,
                "target": "cô gái",
                "keywords": ["cô gái"],
                "targets": ["cô gái"],
                "reference": str(item.get("text") or ""),
                "text": str(item.get("text") or ""),
                "snr_db": float(snr),
                "noise": noise_kind,
                "overlap": overlap,
                "sir_db": sir_db,
                "condition": "zoom_codec",
                "channel": "codec",
                "codec": True,
                "source": "vivos",
                "source_type": "vivos",
                "source_id": str(item["utterance_id"]),
                "utterance_id": str(item["utterance_id"]),
                "speaker": str(item["speaker"]),
                "tts_engine": None,
                "noise_seed": int(noise_seed),
                "real_speech": True,
                "tts_fallback": False,
                "negative_type": "",
            }
            if with_audio:
                wav_path = audio_dir / f"{clip_id}.wav"
                payload = meg.write_wav(wav_path, mixed)
                record["sha256"] = hashlib.sha256(payload).hexdigest()
                record["audio_path"] = str(wav_path)
            else:
                record["sha256"] = hashlib.sha256(clip_id.encode("utf-8")).hexdigest()
                record["audio_path"] = ""
            record["duration_s"] = round(mixed.size / meg.SAMPLE_RATE, 3)
            record["wav"] = record["audio_path"]
            samples.append(record)
            real_pos_added += 1

        hard_audio_cache: dict[tuple[str, tuple], np.ndarray] = {}
        for neg_idx in range(int(negative_clips_per_split)):
            noise_seed = mf_split.assign_noise_seeds(split_name, 500000 + neg_idx)
            rng = random.Random(noise_seed)
            role = neg_idx % 10
            if role < 5:
                negative_type = "hard_negative"
                phrase_index = (neg_idx // 10) * 5 + role
                text = HARD_NEGATIVE_TEXTS[phrase_index % len(HARD_NEGATIVE_TEXTS)]
                engine = engines[(neg_idx + role) % len(engines)]
                cache_key = (text, engine)
                if cache_key not in hard_audio_cache:
                    hard_audio_cache[cache_key] = _tts(text, engine)
                base = _tile_audio([hard_audio_cache[cache_key]], float(negative_duration_s), rng)
                base = meg.fftconvolve(base, meg.synth_rir(rng=rng))
                reference = text
                extra = {
                    "negative_type": negative_type,
                    "source": "tts",
                    "source_type": "tts",
                    "source_id": "ttsneg_" + hashlib.sha256(
                        f"{split_name}|{engine}|{meg.norm_text(text)}|{noise_seed}".encode("utf-8")
                    ).hexdigest()[:16],
                    "tts_engine": [engine[0], list(engine[1]) if isinstance(engine[1], tuple) else engine[1]],
                    "real_speech": False,
                    "tts_fallback": True,
                }
            elif role < 8:
                negative_type = "filler"
                if vivos_wavs:
                    chosen = [vivos_wavs[rng.randrange(len(vivos_wavs))] for _ in range(4)]
                    base = _tile_audio([wav for _item, wav in chosen], float(negative_duration_s), rng)
                    base = meg.fftconvolve(base, meg.synth_rir(rng=rng))
                    refs = " ".join(str(item.get("text") or "") for item, _wav in chosen)
                    speaker = str(chosen[0][0]["speaker"])
                    uid = str(chosen[0][0]["utterance_id"])
                    source_id = uid
                    source_type = "vivos"
                    tts_engine = None
                    real_speech = True
                    tts_fallback = False
                    extra_uid = uid
                else:
                    base = _tile_audio(babble_pool, float(negative_duration_s), rng)
                    base = meg.fftconvolve(base, meg.synth_rir(rng=rng))
                    refs = "(filler speech)"
                    speaker = None
                    source_id = "filler_" + hashlib.sha256(
                        f"{split_name}|{noise_seed}".encode("utf-8")
                    ).hexdigest()[:16]
                    source_type = "synthetic"
                    tts_engine = None
                    real_speech = False
                    tts_fallback = False
                    extra_uid = None
                extra = {
                    "negative_type": negative_type,
                    "source": source_type,
                    "source_type": source_type,
                    "source_id": source_id,
                    "tts_engine": tts_engine,
                    "real_speech": real_speech,
                    "tts_fallback": tts_fallback,
                }
                if speaker:
                    extra["speaker"] = speaker
                if extra_uid:
                    extra["utterance_id"] = extra_uid
                reference = refs
            else:
                special = "music" if role == 8 else "silence"
                negative_type = special
                duration = float(negative_duration_s)
                base = (
                    _pad_or_trim(meg.music_tone(duration, rng), duration)
                    if special == "music"
                    else np.zeros(int(round(duration * meg.SAMPLE_RATE)), dtype=np.float32)
                )
                reference = "(music tones)" if special == "music" else "(digital silence)"
                extra = {
                    "negative_type": negative_type,
                    "source": "synthetic",
                    "source_type": "synthetic",
                    "source_id": f"{split_name}_{special}_{neg_idx:04d}",
                    "tts_engine": None,
                    "real_speech": False,
                    "tts_fallback": False,
                }
            duration = float(negative_duration_s)
            snr = SNRS[neg_idx % len(SNRS)]
            noise_kind = NOISES[neg_idx % len(NOISES)]
            if negative_type == "silence":
                mixed = rng.gauss(0.0, 0.001) * np.ones(base.size, dtype=np.float32)
            else:
                noise = meg.make_noise_bed(noise_kind, duration, rng, babble_pool)
                mixed = meg.mix_speech_noise(base, noise, float(snr), rng)
            mixed = _zoom_codec(mixed, out, rng)
            clip_id = f"mf_{split_name}_neg_{neg_idx:04d}_{negative_type[:4]}"
            record = {
                "id": clip_id,
                "split": split_name,
                "target": "",
                "keywords": [],
                "targets": [],
                "reference": reference,
                "text": reference,
                "snr_db": float(snr),
                "noise": noise_kind,
                "overlap": negative_type == "filler",
                "sir_db": None,
                "condition": "zoom_codec",
                "channel": "codec",
                "codec": True,
                "source": extra["source"],
                "source_type": extra["source_type"],
                "source_id": extra["source_id"],
                "tts_engine": extra["tts_engine"],
                "noise_seed": int(noise_seed),
                "real_speech": extra["real_speech"],
                "tts_fallback": extra["tts_fallback"],
                "negative_type": extra["negative_type"],
            }
            if extra.get("speaker"):
                record["speaker"] = extra["speaker"]
            if extra.get("utterance_id"):
                record["utterance_id"] = extra["utterance_id"]
            if with_audio:
                wav_path = audio_dir / f"{clip_id}.wav"
                payload = meg.write_wav(wav_path, mixed)
                record["sha256"] = hashlib.sha256(payload).hexdigest()
                record["audio_path"] = str(wav_path)
            else:
                record["sha256"] = hashlib.sha256(clip_id.encode("utf-8")).hexdigest()
                record["audio_path"] = ""
            record["duration_s"] = round(mixed.size / meg.SAMPLE_RATE, 3)
            record["wav"] = record["audio_path"]
            samples.append(record)

        combined = dict(split_manifest)
        combined["records"] = samples
        mf_split.check_no_leakage(combined)
        all_records.extend(samples)

        pos = [s for s in samples if s["keywords"]]
        neg = [s for s in samples if not s["keywords"]]
        neg_hours = sum(float(s["duration_s"]) for s in neg) / 3600.0
        meta = {
            "split": split_name,
            "seed": int(seed),
            "counts": {
                "total_clips": len(samples),
                "positive_clips": len(pos),
                "negative_clips": len(neg),
                "positive_targets": sum(len(s["keywords"]) for s in pos),
                "negative_hours": round(neg_hours, 6),
                "by_snr": {str(int(snr)): sum(1 for s in samples if float(s["snr_db"]) == float(snr)) for snr in SNRS},
            },
            "conditions": {
                "targets": list(TARGETS),
                "snrs_db": [float(s) for s in SNRS],
                "noises": list(NOISES),
                "overlap": [False, True],
                "sir_db": SIR_DB,
                "codec": "ffmpeg libopus 16 kbit/s + 3% 20 ms packet loss + AGC",
                "reps": int(reps),
            },
            "real_speech": any(bool(s.get("real_speech")) for s in samples),
            "tts_fallback": any(bool(s.get("tts_fallback")) for s in samples),
            "sources": sorted({str(s.get("source")) for s in samples}),
        }
        manifests[split_name] = {"meta": meta, "samples": samples}

    combined_all = dict(split_manifest)
    combined_all["records"] = all_records
    mf_split.check_no_leakage(combined_all)

    for split_name, payload in manifests.items():
        path = out / f"{split_name}_manifest.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    return manifests


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mission F dataset builder")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=mf_split.DEFAULT_SEED)
    parser.add_argument("--vivos-dir", default="/opt/mission_e_cache/vivos")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--negative-clips", type=int, default=DEFAULT_NEG_CLIPS_PER_SPLIT)
    parser.add_argument("--negative-duration-s", type=float, default=DEFAULT_NEG_DURATION_S)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args(argv)
    manifests = build_dataset(
        args.out,
        seed=args.seed,
        vivos_dir=args.vivos_dir,
        reps=args.reps,
        negative_clips_per_split=args.negative_clips,
        negative_duration_s=args.negative_duration_s,
        with_audio=not args.no_audio,
    )
    summary = {
        split: {
            "clips": payload["meta"]["counts"]["total_clips"],
            "positive_clips": payload["meta"]["counts"]["positive_clips"],
            "positive_targets": payload["meta"]["counts"]["positive_targets"],
            "negative_clips": payload["meta"]["counts"]["negative_clips"],
            "negative_hours": payload["meta"]["counts"]["negative_hours"],
            "by_snr": payload["meta"]["counts"]["by_snr"],
        }
        for split, payload in manifests.items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
