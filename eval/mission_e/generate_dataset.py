"""Mission E evaluation-set generator (deterministic, seeded).

Design
------
* Real human speech: VIVOS (CC BY-NC-SA 4.0), loaded from a read-only local
  cache when present (``/opt/mission_e_cache/vivos`` or any ``vivos`` dir under
  ``/opt`` / ``/srv/agentos/jobs``).  VIVOS train prompts feed the TUNE split,
  VIVOS test prompts feed the HELD-OUT split, so prompt text and speakers never
  cross splits.  When VIVOS is absent the generator falls back to espeak-ng
  multi-voice TTS and records ``real_speech: false`` per clip; it never claims
  real speech for TTS material.
* Targets: Vietnamese proper names exist only as TTS (the cache has no
  name-bearing real utterances); the keyword "cô gái" also has real VIVOS
  utterances.  The per-clip ``source`` field records which is which.
* Noise: babble from *other* VIVOS clips, synthetic keyboard clicks, room
  noise, seeded synthetic RIR reverb, Zoom-like codec (ffmpeg libopus low
  bitrate + seeded frame loss + AGC).  SNR 10/5/0/-5 dB.
* Hard negatives: "có gì cả" / "con gái" vs the target "cô gái", music tones,
  digital silence and the hallucination bait "hay subscribe cho kênh".
* Audio is written under AGENTOS_SCRATCH only; manifests (JSON) live next to
  the audio, never in the tracked tree.

Licences: VIVOS CC BY-NC-SA 4.0; Whisper models MIT; ffmpeg (L)GPL depending
on build; espeak-ng GPL-3.0.  See eval/mission_e/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import unicodedata
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
SNR_LEVELS = [10, 5, 0, -5]
DEFAULT_SEED = 20261218

TARGET_NAMES = ["Quốc Thái", "Cao Minh", "Minh Châu", "Thảo Vy"]
TARGET_KEYWORDS = ["cô gái", "thiếu vắng bóng em"]
TARGETS = TARGET_NAMES + TARGET_KEYWORDS

HARD_NEGATIVES = ["có gì cả", "con gái", "hay subscribe cho kênh"]

TTS_VOICES = ("vi", "vi-vn-x-central", "vi-vn-x-south")
TTS_SPEEDS = (130, 155, 175)
# Primary TTS: piper vi_VN-vais1000-medium (intelligible to Whisper; espeak-ng
# Vietnamese is too robotic and Whisper mis-hears nearly every carrier).
PIPER_MODEL_DIR = "/srv/agentos/jobs/job_567a73d2468d-scratch/piper"
PIPER_LENGTH_SCALES = (0.9, 1.0, 1.2)
ENGINE_SPECS = [("piper", ls) for ls in PIPER_LENGTH_SCALES] + \
    [("espeak", (v, s)) for v in TTS_VOICES for s in TTS_SPEEDS]

NAME_CARRIERS = [
    "{name} vừa gọi điện cho tôi lúc trưa.",
    "Anh {name} sẽ đến phòng họp lúc bảy giờ.",
    "Có ai thấy {name} ở tầng hai không?",
    "Để tôi nhắc {name} gọi lại sau.",
    "Sáng nay {name} mang tài liệu đến rồi.",
]

KEYWORD_CARRIERS = {
    "cô gái": [
        "Cô gái đứng cạnh cửa sổ từ sáng.",
        "Hôm qua một cô gái hỏi đường vào trung tâm.",
        "Cô gái mang theo một chiếc balo xanh.",
    ],
    "thiếu vắng bóng em": [
        "Nhà này thiếu vắng bóng em lâu rồi.",
        "Chiều nay thiếu vắng bóng em thật sự.",
        "Năm qua thiếu vắng bóng em ở sân sau.",
    ],
    "có gì cả": [
        "Trong ngăn kéo không có gì cả.",
        "Phòng họp tối qua có gì cả đâu.",
    ],
    "con gái": [
        "Con gái họ vừa thi đậu đại học.",
        "Hai con gái anh đều học trường này.",
    ],
    "hay subscribe cho kênh": [
        "Hay subscribe cho kênh để xem video mới.",
    ],
}


def find_vivos_dir(explicit=None):
    """Locate a read-only VIVOS cache; None when only TTS is available."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("MISSION_E_VIVOS")
    if env:
        candidates.append(Path(env))
    candidates.append(Path("/opt/mission_e_cache/vivos"))
    for base in ("/opt", "/srv/agentos/jobs"):
        try:
            for child in Path(base).iterdir():
                if child.name.lower().startswith("vivos"):
                    candidates.append(child)
        except OSError:
            pass
    root = os.environ.get("AGENTOS_SCRATCH")
    if root:
        candidates.append(Path(root) / "vivos")
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "train" / "prompts.txt").is_file():
            return cand
    return None


def _strip_diacritics(text):
    folded = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", folded)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def norm_text(text):
    """Lowercase, accent-fold, collapse whitespace (mirrors matcher.normalize)."""
    folded = _strip_diacritics(str(text)).casefold()
    return " ".join(folded.split())


def load_vivos_split(vivos_dir, split):
    """{uid: {text, wav}} for one VIVOS split ('train' or 'test')."""
    index = {}
    prompts = vivos_dir / split / "prompts.txt"
    waves = vivos_dir / split / "waves"
    for line in prompts.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or " " not in line:
            continue
        uid, text = line.split(" ", 1)
        wav = sorted(waves.glob("*/%s.wav" % uid))
        if not wav:
            continue
        index[uid] = {"text": text, "wav": str(wav[0])}
    return index


def targets_in_text(text):
    folded = " " + norm_text(text) + " "
    found = []
    for target in TARGETS:
        if " " + norm_text(target) + " " in folded:
            found.append(target)
    return found


# --------------------------------------------------------------------- audio
def load_wav(path):
    """Read a PCM wav as float32 mono at its native rate (resampled to 16k)."""
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("unsupported sample width %s in %s" % (width, path))
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        count = int(len(data) * SAMPLE_RATE / rate)
        pos = np.linspace(0, len(data) - 1, count)
        data = np.interp(pos, np.arange(len(data)), data).astype(np.float32)
    return data


def write_wav(path, samples):
    """Write float samples as 16-bit mono PCM; returns the file bytes."""
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0.98:
        data = data * (0.98 / peak)
    pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    return path.read_bytes()


def fftconvolve(signal, kernel):
    n = len(signal) + len(kernel) - 1
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(signal, nfft) * np.fft.rfft(kernel, nfft)
    return np.fft.irfft(spec, nfft)[:len(signal)].astype(np.float32)


def synth_rir(duration=0.55, tau=0.13, rng=None):
    """Seeded synthetic room impulse response (exponential tail + early taps)."""
    rng = rng or random.Random()
    count = int(duration * SAMPLE_RATE)
    t = np.arange(count, dtype=np.float32) / SAMPLE_RATE
    tail = rng.gauss(0.0, 1.0) * np.exp(-t / tau)
    for _ in range(3):
        tap = int(rng.uniform(0.005, 0.05) * SAMPLE_RATE)
        if tap < count:
            tail[tap] += rng.uniform(-0.8, 0.8)
    peak = float(np.max(np.abs(tail))) or 1.0
    return (tail / peak).astype(np.float32)


def babble_noise(clips, duration, rng):
    pool = [c for c in clips if c.size]
    if not pool:
        return rng.gauss(0.0, 0.05) * np.ones(int(duration * SAMPLE_RATE), dtype=np.float32)
    out = np.zeros(int(duration * SAMPLE_RATE), dtype=np.float32)
    filled = 0
    while filled < out.size:
        clip = pool[rng.randrange(len(pool))]
        start = rng.randrange(0, max(1, clip.size // 2)) if clip.size > SAMPLE_RATE else 0
        take = min(clip.size - start, out.size - filled)
        out[filled:filled + take] += clip[start:start + take]
        filled += take
    return out


def keyboard_noise(duration, rng):
    out = np.zeros(int(duration * SAMPLE_RATE), dtype=np.float32)
    for _ in range(int(2.5 * duration) + 1):
        start = rng.randrange(0, out.size - 1)
        burst = min(rng.randrange(200, 600), out.size - start)
        env = np.exp(-np.arange(burst, dtype=np.float32) / (burst / 4.0))
        out[start:start + burst] += rng.gauss(0.0, 1.0) * env * rng.uniform(0.4, 1.0)
    return out


def room_noise(duration, rng):
    white = rng.gauss(0.0, 1.0) * np.ones(int(duration * SAMPLE_RATE), dtype=np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(white.size, 1.0 / SAMPLE_RATE)
    spec *= 1.0 / (1.0 + (freqs / 1200.0) ** 2)  # warm low-frequency room hum
    return np.fft.irfft(spec, white.size).astype(np.float32)


def music_tone(duration, rng):
    t = np.arange(int(duration * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    base = rng.choice([220.0, 261.6, 293.7, 349.2])
    out = np.zeros_like(t)
    for mul, amp in ((1.0, 0.5), (1.5, 0.25), (2.0, 0.2), (3.0, 0.1)):
        out += amp * np.sin(2 * np.pi * base * mul * t + rng.uniform(0, 6.28))
    out *= 0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * t)
    return out


def packet_loss(samples, loss_rate, rng, frame=320):
    """Seeded frame drop on the decoded stream (Zoom-like approximation)."""
    out = np.array(samples, dtype=np.float32, copy=True)
    if loss_rate <= 0:
        return out
    for start in range(0, out.size - 1, frame):
        if rng.random() < loss_rate:
            out[start:start + frame] = 0.0
    return out


def agc(samples, target_rms=0.05, max_gain=12.0):
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(data * data))) if data.size else 0.0
    if rms < 1e-6:
        return data
    gain = min(target_rms / rms, max_gain)
    out = data * gain
    peak = float(np.max(np.abs(out))) or 1.0
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def ffmpeg_codec(wav_path, scratch, bitrate="12k"):
    """Zoom-like low-bitrate Opus round-trip through ffmpeg libopus."""
    scratch.mkdir(parents=True, exist_ok=True)
    opus = scratch / "codec_roundtrip.opus"
    back = scratch / "codec_roundtrip.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
         "-c:a", "libopus", "-b:a", bitrate, "-ar", str(SAMPLE_RATE), "-ac", "1",
         str(opus)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(opus),
         "-ar", str(SAMPLE_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(back)],
        check=True, capture_output=True,
    )
    return load_wav(back)


def piper_tts(text, length_scale, cache_dir):
    """piper Vietnamese TTS (primary engine), cached per text+speed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(("piper|%s|%s" % (length_scale, norm_text(text))).encode()).hexdigest()[:24]
    cached = cache_dir / (key + ".wav")
    if cached.is_file():
        return load_wav(cached)
    try:
        from piper import PiperVoice
        from piper_tts.config import SynthesisConfig
    except Exception as exc:
        raise RuntimeError(
            "piper-tts is unavailable; install it in the eval venv or pass "
            "--engine espeak (espeak-ng Vietnamese is much harder to hear)") from exc
    model = os.environ.get("MISSION_E_PIPER", PIPER_MODEL_DIR)
    onnx = Path(model) / "vi_VN-vais1000-medium.onnx"
    voice = PiperVoice.load(str(onnx))
    chunks = list(voice.synthesize(text, syn_config=SynthesisConfig(length_scale=float(length_scale))))
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = chunks[0].sample_rate
    if sr != SAMPLE_RATE:
        pos = np.linspace(0, len(audio) - 1, int(len(audio) * SAMPLE_RATE / sr))
        audio = np.interp(pos, np.arange(len(audio)), audio).astype(np.float32)
    write_wav(cached, audio)
    return audio


def espeak_tts(text, voice, speed, cache_dir):
    """espeak-ng Vietnamese TTS (fallback engine), cached per text+voice+speed."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(("espeak|%s|%s|%s" % (voice, speed, norm_text(text))).encode()).hexdigest()[:24]
    cached = cache_dir / (key + ".wav")
    if cached.is_file():
        return load_wav(cached)
    raw = cache_dir / (key + "_raw.wav")
    subprocess.run(
        ["espeak-ng", "-v", voice, "-s", str(speed), "-a", "190", "-w", str(raw), text],
        check=True, capture_output=True,
    )
    samples = load_wav(raw)
    if samples.size > SAMPLE_RATE:  # espeak appends a short tone burst
        samples = samples[: int(samples.size * 0.97)]
    write_wav(cached, samples)
    raw.unlink(missing_ok=True)
    return samples


def synth_tts(text, engine, cache_dir):
    """Dispatch a ('piper', length_scale) or ('espeak', (voice, speed)) spec."""
    engine_name, param = engine
    if engine_name == "piper":
        return piper_tts(text, param, cache_dir)
    return espeak_tts(text, param[0], param[1], cache_dir)


def mix_speech_noise(speech, noise, snr_db, rng):
    length = max(speech.size, noise.size)
    out_speech = np.zeros(length, dtype=np.float32)
    out_speech[:speech.size] = speech
    out_noise = np.zeros(length, dtype=np.float32)
    out_noise[:noise.size] = noise
    sig_power = float(np.mean(out_speech ** 2)) or 1e-9
    noise_power = float(np.mean(out_noise ** 2))
    if noise_power < 1e-12:
        out_noise = rng.gauss(0.0, 1e-3) * np.ones(length, dtype=np.float32)
        noise_power = float(np.mean(out_noise ** 2))
    scale = float(np.sqrt(sig_power / (noise_power * (10 ** (snr_db / 10.0)))))
    out_noise *= scale
    return out_speech + out_noise


def _pad_to(samples, seconds):
    want = int(seconds * SAMPLE_RATE)
    if samples.size >= want:
        return samples[:want]
    return np.concatenate([samples, np.zeros(want - samples.size, dtype=np.float32)])


def make_noise_bed(kind, duration, rng, babble_pool):
    if kind == "keyboard":
        return keyboard_noise(duration, rng)
    if kind == "room":
        return room_noise(duration, rng)
    if kind == "keyboard_room":
        return keyboard_noise(duration, rng) * 0.6 + room_noise(duration, rng)
    return babble_noise(babble_pool, duration, rng)


def ffmpeg_codec_pathless(samples, scratch, rng):
    tmp = Path(scratch) / "audio" / "_tmp_codec.wav"
    write_wav(tmp, samples)
    try:
        data = ffmpeg_codec(tmp, scratch)
    finally:
        tmp.unlink(missing_ok=True)
    if data.size != samples.size:  # opus round-trip may shift length slightly
        fixed = np.zeros_like(samples)
        take = min(data.size, fixed.size)
        fixed[:take] = data[:take]
        return fixed
    return data


# ------------------------------------------------------------ record builders
def _real_target_clips(vivos_index, split_label, targets_wanted, count, rng):
    """Real VIVOS utterances whose prompt contains one of the wanted targets."""
    matches = []
    for uid, meta in vivos_index.items():
        for target in targets_wanted:
            if target in targets_in_text(meta["text"]):
                matches.append((uid, meta))
                break
    rng.shuffle(matches)
    records = []
    for uid, meta in matches[:count]:
        records.append({
            "id": "%s_real_%s" % (split_label, uid.lower()),
            "split": split_label,
            "text": meta["text"],
            "targets": sorted(set(targets_in_text(meta["text"]))),
            "source": "vivos",
            "source_id": uid,
            "source_wav": meta["wav"],
            "real_speech": True,
            "tts_fallback": False,
        })
    return records


def _tts_clip(split_label, idx, target, text, engine, cache_dir, scratch, codec):
    uid = hashlib.sha256(("%s|%s|%s" % (split_label, idx, norm_text(text))).encode()).hexdigest()[:12]
    out_wav = Path(scratch) / "tts" / (uid + ".wav")
    if not out_wav.is_file():
        samples = synth_tts(text, engine, cache_dir)
        write_wav(out_wav, samples)
    record = {
        "id": "%s_tts_%s" % (split_label, uid),
        "split": split_label,
        "text": text,
        "targets": [target] if target else [],
        "source": "espeak_tts",
        "source_id": "%s" % (engine,),
        "source_wav": str(out_wav),
        "real_speech": False,
        "tts_fallback": True,
        "codec": codec,
    }
    if not target:
        record["negatives"] = ["synthetic_negative"]
    return record


def _filler_clip(split_label, uid, meta, codec):
    return {
        "id": "%s_filler_%s" % (split_label, uid.lower()),
        "split": split_label,
        "text": meta["text"],
        "targets": [],
        "negatives": ["no_target_speech"],
        "source": "vivos",
        "source_id": uid,
        "source_wav": meta["wav"],
        "real_speech": True,
        "tts_fallback": False,
        "codec": codec,
    }


def build_manifests(out_dir=None, *, seed=DEFAULT_SEED, vivos_dir=None,
                    n_positive=12, n_negative=6, with_audio=True):
    """Build TUNE and HELD-OUT manifests; audio goes under AGENTOS_SCRATCH."""
    rng = random.Random(seed)
    base_out = Path(out_dir or (os.environ.get("AGENTOS_SCRATCH") or "/tmp/opencode") or "/tmp")
    scratch = base_out / "mission_e_dataset" if base_out.name != "mission_e_dataset" else base_out
    (scratch / "audio").mkdir(parents=True, exist_ok=True)
    (scratch / "tts").mkdir(parents=True, exist_ok=True)
    cache_dir = scratch / "tts_cache"

    vivos = find_vivos_dir(vivos_dir)
    train_index = load_vivos_split(vivos, "train") if vivos else {}
    test_index = load_vivos_split(vivos, "test") if vivos else {}
    babble_train = [load_wav(m["wav"]) for m in list(train_index.values())[:60]]
    babble_test = [load_wav(m["wav"]) for m in list(test_index.values())[:60]]

    manifests = {"tune": [], "heldout": []}
    filler_pool = {}
    for label, index in (("tune", train_index), ("heldout", test_index)):
        filler_pool[label] = [(uid, meta) for uid, meta in index.items()
                              if not targets_in_text(meta["text"])]

    split_specs = [
        ("tune", train_index, babble_train),
        ("heldout", test_index, babble_test),
    ]
    for label, index, babble_pool in split_specs:
        for snr in SNR_LEVELS:
            wanted = TARGET_KEYWORDS if vivos else []
            records = _real_target_clips(index, label, wanted,
                                         max(2, n_positive // 2), rng)
            position = 0
            while len(records) < n_positive:
                position += 1
                if position % 2 == 1 and TARGET_NAMES:
                    name = TARGET_NAMES[position % len(TARGET_NAMES)]
                    carrier = NAME_CARRIERS[position % len(NAME_CARRIERS)].format(name=name)
                    engine = ENGINE_SPECS[position % len(ENGINE_SPECS)]
                    record = _tts_clip(label, position, name, carrier, engine,
                                       cache_dir, scratch, codec=position % 2 == 0)
                else:
                    keyword = TARGET_KEYWORDS[position % len(TARGET_KEYWORDS)]
                    carrier = KEYWORD_CARRIERS[keyword][position % len(KEYWORD_CARRIERS[keyword])]
                    engine = ENGINE_SPECS[(position + 1) % len(ENGINE_SPECS)]
                    record = _tts_clip(label, position + 500, keyword, carrier, engine,
                                       cache_dir, scratch, codec=position % 2 == 1)
                record["negatives"] = []
                records.append(record)

            negatives = []
            for neg_idx, text in enumerate(HARD_NEGATIVES):
                carrier = KEYWORD_CARRIERS[text][0]
                record = _tts_clip(label, 1000 + neg_idx, "", carrier,
                                   ENGINE_SPECS[neg_idx % len(ENGINE_SPECS)],
                                   cache_dir, scratch, codec=neg_idx % 2 == 0)
                record["targets"] = []
                record["negatives"] = [text]
                negatives.append(record)
            for special in ("music", "silence"):
                negatives.append({
                    "id": "%s_neg_%s_s%s" % (label, special, snr),
                    "split": label,
                    "text": "(music tones)" if special == "music" else "(digital silence)",
                    "targets": [],
                    "negatives": [special],
                    "source": "synthetic",
                    "source_id": "synthetic",
                    "source_wav": "",
                    "real_speech": False,
                    "tts_fallback": False,
                    "codec": False,
                })
            pool = filler_pool[label]
            if pool:
                uid, meta = pool[rng.randrange(len(pool))]
                negatives.append(_filler_clip(label, uid, meta, codec=True))
            while len(negatives) < n_negative:
                uid, meta = pool[rng.randrange(len(pool))]
                negatives.append(_filler_clip(label, uid, meta, codec=False))
            negatives = negatives[:n_negative]

            noise_cycle = ["babble", "keyboard", "room", "keyboard_room"]
            for pos, record in enumerate(records + negatives):
                record["snr_db"] = snr
                record.setdefault("codec", pos % 2 == 0)
                record.setdefault("negatives", [])
                if record.get("special") == "music":
                    speech = _pad_to(music_tone(6.0, rng), 6.0)
                elif record.get("special") == "silence":
                    speech = np.zeros(6 * SAMPLE_RATE, dtype=np.float32)
                elif record.get("source_wav"):
                    speech = load_wav(record["source_wav"])
                else:
                    speech = _pad_to(music_tone(4.0, rng), 4.0)
                duration = max(5.0, float(speech.size) / SAMPLE_RATE + 0.5)
                speech = _pad_to(speech, duration)
                speech = fftconvolve(speech, synth_rir(rng=rng))
                noise = make_noise_bed(noise_cycle[pos % len(noise_cycle)], duration, rng, babble_pool)
                mixed = mix_speech_noise(speech, noise, snr, rng)
                record["condition"] = "mic"
                if record.get("codec"):
                    mixed = ffmpeg_codec_pathless(mixed, scratch, rng)
                    mixed = packet_loss(mixed, 0.08, rng)
                    mixed = agc(mixed)
                    record["condition"] = "codec"
                wav_path = scratch / "audio" / ("%s_s%d.wav" % (record["id"], snr))
                if with_audio:
                    payload = write_wav(wav_path, mixed)
                else:
                    payload = json.dumps({k: str(v) for k, v in sorted(record.items())},
                                         sort_keys=True).encode()
                record["sha256"] = hashlib.sha256(payload).hexdigest()
                record["audio_path"] = str(wav_path)
                record["duration_s"] = round(mixed.size / SAMPLE_RATE, 3)
                record["noise"] = noise_cycle[pos % len(noise_cycle)]
                manifests[label].append(record)

    for label, records in manifests.items():
        (scratch / (label + "_manifest.json")).write_text(
            json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mission E dataset generator")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--vivos-dir", default=None)
    parser.add_argument("--positive-per-snr", type=int, default=12)
    parser.add_argument("--negative-per-snr", type=int, default=6)
    args = parser.parse_args(argv)
    manifests = build_manifests(
        args.out, seed=args.seed, vivos_dir=args.vivos_dir,
        n_positive=args.positive_per_snr, n_negative=args.negative_per_snr)
    for label, records in manifests.items():
        real = sum(1 for r in records if r["real_speech"])
        print("%s: %d clips (%d real speech, %d TTS)"
              % (label, len(records), real, len(records) - real))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
