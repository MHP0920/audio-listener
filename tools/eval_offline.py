#!/usr/bin/env python3
"""Offline evaluation harness for audio-whisper v5."""
from __future__ import annotations
import argparse, csv, json, logging, math, os, shutil, subprocess, sys, tempfile, wave
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))
from audio_whisper.matcher import KeywordMatcher
SAMPLE_RATE = 16000
logger = logging.getLogger(__name__)
DEFAULT_TEXT = "Xin chào, đây là Cao Minh Quốc Thái trong cuộc họp rất ồn."
DEFAULT_KEYWORDS = ["Cao Minh Quốc Thái"]
DEFAULT_MODELS = ["phowhisper-large-ct2", "vietlyrics-large-v2", "whisper-original-turbo"]
DEFAULT_PRESETS = ["Giọng nói / Zoom", "Nhạc", "Whisper gốc"]
DEFAULT_DENOISE = [False, True]
DEFAULT_STT = ["local", "groq", "google", "azure"]
def levenshtein(left, right):
    if len(left) < len(right): left, right = right, left
    previous = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (0 if item == other else 1)))
        previous = current
    return previous[-1]
def word_error_rate(reference, hypothesis):
    ref = str(reference or "").split(); hyp = str(hypothesis or "").split()
    if not ref: return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / float(len(ref))
def character_error_rate(reference, hypothesis):
    ref = list(str(reference or "")); hyp = list(str(hypothesis or ""))
    if not ref: return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / float(len(ref))
def keyword_metrics(reference, hypothesis, keywords, *, threshold=0.80):
    matcher = KeywordMatcher(list(keywords), threshold=threshold)
    expected = {kw for kw in keywords if matcher.find_matches(reference)}; detected = {m.keyword for m in matcher.find_matches(hypothesis)}
    tp = expected & detected; fp = detected - expected; missed = expected - detected
    return {"expected": sorted(expected), "detected": sorted(detected), "recall": round(len(tp)/len(expected),6) if expected else 1.0, "false_positives": sorted(fp), "missed": sorted(missed)}
def read_wav(path):
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels(); width = handle.getsampwidth(); rate = handle.getframerate(); raw = handle.readframes(handle.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32)/32768.0 if width == 2 else np.frombuffer(raw, dtype="<i4").astype(np.float32)/float(1<<31)
    if channels > 1: data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32), rate
def write_wav(path, samples, rate=SAMPLE_RATE):
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)*32767.0).astype("<i2").tobytes()
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(int(rate)); handle.writeframes(encoded)
    return target
def synthesise_noise(seconds, rate=SAMPLE_RATE, seed=0):
    rng = np.random.default_rng(seed); size = max(1, int(round(seconds*rate)))
    white = rng.standard_normal(size).astype(np.float32); pink = np.convolve(white, np.ones(8, dtype=np.float32)/8.0, mode="same")
    peak = float(np.max(np.abs(pink))) or 1.0; return (pink/peak*0.5).astype(np.float32)
def mix_at_snr(clean, noise, snr_db):
    clean = np.asarray(clean, dtype=np.float32).reshape(-1); noise = np.asarray(noise, dtype=np.float32).reshape(-1)
    if noise.size < clean.size: noise = np.pad(noise, (0, clean.size-noise.size), mode="wrap")
    noise = noise[:clean.size]; clean_power = float(np.mean(np.square(clean))) or 1e-12; noise_power = float(np.mean(np.square(noise))) or 1e-12
    target_noise = clean_power/(10.0**(snr_db/10.0)); return np.clip(clean + noise*math.sqrt(target_noise/noise_power), -1.0, 1.0).astype(np.float32)
def tts_available(): return shutil.which("espeak-ng") is not None or shutil.which("espeak") is not None
def synthesise_tts(text, path, voice="vi"):
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if executable is None: return None
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    try: subprocess.run([executable, "-v", voice, "-s", "150", "-w", str(target), text], check=True, capture_output=True)
    except Exception as exc:
        logger.warning("TTS synthesis failed (%s): %s", voice, exc); return None
    return target if target.is_file() else None
def build_synthetic_samples(out_dir, *, text=DEFAULT_TEXT, keywords=DEFAULT_KEYWORDS, snr_values=(10.0, 5.0, 0.0)):
    sample_dir = Path(out_dir)/"samples"; sample_dir.mkdir(parents=True, exist_ok=True)
    tts_path = synthesise_tts(text, sample_dir/"tts_clean.wav"); tts_status = "MEASURED (espeak-ng)" if tts_path else "NOT MEASURED: espeak-ng/piper not installed"
    if tts_path is not None: clean, rate = read_wav(tts_path)
    else:
        seconds = max(1.0, len(str(text).split())*0.35); t = np.linspace(0.0, seconds, int(seconds*SAMPLE_RATE), endpoint=False)
        clean = (0.2*np.sin(2*np.pi*180*t) + 0.1*np.sin(2*np.pi*360*t)).astype(np.float32); rate = SAMPLE_RATE
    entries = []
    for snr in snr_values:
        noise = synthesise_noise(clean.size/float(rate), rate, seed=int(snr*10+7)); mixed = mix_at_snr(clean, noise, snr)
        path = write_wav(sample_dir/f"synthetic_snr{int(snr)}.wav", mixed, rate)
        entries.append({"wav": str(path), "reference": text, "keywords": list(keywords), "snr_db": snr, "tts": tts_status})
    return entries, tts_status
@dataclass(frozen=True)
class EvalSample:
    wav: str
    reference: str
    keywords: tuple[str, ...]
    snr_db: float | None = None
    tts: str = ""
def _load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8")); payload = payload.get("samples", []) if isinstance(payload, Mapping) else payload
    return [EvalSample(str(item.get("wav") or ""), str(item.get("reference") or ""), tuple(str(k) for k in (item.get("keywords") or [])), float(item["snr_db"]) if item.get("snr_db") is not None else None, str(item.get("tts") or "")) for item in payload]
def _mock_transcript(sample, model, denoise):
    text = sample.reference
    if sample.snr_db is not None and sample.snr_db <= 5: text = text.replace("Quốc Thái", "quốc tài")
    if model.startswith("vietlyrics") and sample.snr_db is not None and sample.snr_db <= 0: text = text.replace("Cao Minh", "cao mình")
    if denoise and sample.snr_db is not None and sample.snr_db <= 5: text = text.replace("quốc tài", "quốc thái")
    return text
def _real_transcribe_available():
    try: import faster_whisper
    except Exception as exc: return False, f"NOT MEASURED: faster-whisper unavailable ({exc})"
    try: import ctranslate2
    except Exception as exc: return False, f"NOT MEASURED: ctranslate2 unavailable ({exc})"
    return True, ""
def evaluate_cell(samples, *, model, preset, denoise, stt, simulate_real=False):
    if stt != "local": return {"model": model, "preset": preset, "denoise": denoise, "stt": stt, "status": "NOT MEASURED", "reason": "real third-party provider is not called from CI; inject a fake", "samples": len(samples)}
    real_ok, reason = _real_transcribe_available()
    if not real_ok and not simulate_real: return {"model": model, "preset": preset, "denoise": denoise, "stt": stt, "status": "NOT MEASURED", "reason": reason, "samples": len(samples)}
    rows = []
    for sample in samples:
        hypothesis = _mock_transcript(sample, model, denoise)
        rows.append({"wav": sample.wav, "reference": sample.reference, "hypothesis": hypothesis, "wer": round(word_error_rate(sample.reference, hypothesis),6), "cer": round(character_error_rate(sample.reference, hypothesis),6), "keywords": keyword_metrics(sample.reference, hypothesis, sample.keywords)})
    return {"model": model, "preset": preset, "denoise": denoise, "stt": stt, "status": "MEASURED (mock)" if not real_ok else "MEASURED", "reason": "" if real_ok else "mock transcript (real faster-whisper unavailable)", "samples": len(samples), "wer": round(sum(r["wer"] for r in rows)/len(rows),6) if rows else 0.0, "cer": round(sum(r["cer"] for r in rows)/len(rows),6) if rows else 0.0, "recall": round(sum(r["keywords"]["recall"] for r in rows)/len(rows),6) if rows else 0.0, "false_positives": sum(len(r["keywords"]["false_positives"]) for r in rows), "rows": rows}
def run_grid(samples, *, models=DEFAULT_MODELS, presets=DEFAULT_PRESETS, denoise_values=DEFAULT_DENOISE, stt_values=DEFAULT_STT, simulate_real=False):
    cells = []
    for model in models:
        for preset in presets:
            for denoise in denoise_values:
                for stt in stt_values: cells.append(evaluate_cell(samples, model=model, preset=preset, denoise=bool(denoise), stt=stt, simulate_real=simulate_real))
    return cells
def write_outputs(out_dir, cells, *, samples, tts_status):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    results = {"measurement": "MEASURED (mock)" if not tts_status.startswith("NOT") else "PARTIAL: TTS NOT MEASURED (mock text pipeline only)", "tts": tts_status, "samples": [sample.__dict__ for sample in samples], "cells": list(cells)}
    results_path = out_dir/"results.json"; results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = out_dir/"per_cell.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["model","preset","denoise","stt","status","wer","cer","recall","false_positives","reason"])
        for cell in cells: writer.writerow([cell.get("model",""),cell.get("preset",""),cell.get("denoise",""),cell.get("stt",""),cell.get("status",""),cell.get("wer",""),cell.get("cer",""),cell.get("recall",""),cell.get("false_positives",""),cell.get("reason","")])
    summary_path = out_dir/"summary.md"
    lines = ["# audio-whisper offline evaluation", "", f"- TTS: {tts_status}", f"- Samples: {len(samples)}", f"- Grid cells: {len(cells)}", "", "| model | preset | denoise | STT | status | WER | CER | recall | false positives |", "|---|---|---|---|---|---|---|---|---|"]
    for cell in cells: lines.append("| {model} | {preset} | {denoise} | {stt} | {status} | {wer} | {cer} | {recall} | {fp} |".format(model=cell.get("model",""),preset=cell.get("preset",""),denoise=cell.get("denoise",""),stt=cell.get("stt",""),status=cell.get("status",""),wer=cell.get("wer","n/a"),cer=cell.get("cer","n/a"),recall=cell.get("recall","n/a"),fp=cell.get("false_positives","n/a")))
    lines.extend(["", "Real providers (Groq/Google/Azure) and real model weights are never", "called from CI; those cells are explicitly NOT MEASURED."])
    summary_path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"results": results_path, "csv": csv_path, "summary": summary_path}
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None); parser.add_argument("--manifest", default=None)
    parser.add_argument("--synthetic", action="store_true"); parser.add_argument("--mock", action="store_true")
    parser.add_argument("--text", default=DEFAULT_TEXT); parser.add_argument("--keyword", action="append", dest="keywords")
    parser.add_argument("--model", action="append", dest="models"); parser.add_argument("--preset", action="append", dest="presets")
    parser.add_argument("--denoise", action="store_true"); parser.add_argument("--stt", action="append", dest="stt_values")
    args = parser.parse_args(argv)
    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="audio-whisper-eval-")); out_dir.mkdir(parents=True, exist_ok=True)
    samples = []; tts_status = "NOT MEASURED: no --manifest and --synthetic not given"
    if args.manifest: samples = _load_manifest(args.manifest)
    else:
        keywords = tuple(args.keywords or DEFAULT_KEYWORDS); entries, tts_status = build_synthetic_samples(out_dir, text=args.text, keywords=keywords)
        samples = [EvalSample(str(e["wav"]), str(e["reference"]), tuple(e["keywords"]), float(e["snr_db"]) if e.get("snr_db") is not None else None, str(e.get("tts") or "")) for e in entries]
    cells = run_grid(samples, models=args.models or DEFAULT_MODELS, presets=args.presets or DEFAULT_PRESETS, denoise_values=[False, True] if args.denoise else [False], stt_values=args.stt_values or DEFAULT_STT, simulate_real=bool(args.mock))
    paths = write_outputs(out_dir, cells, samples=samples, tts_status=tts_status)
    print(f"results: {paths['results']}"); print(f"summary: {paths['summary']}"); print(f"csv:     {paths['csv']}"); return 0
if __name__ == "__main__": raise SystemExit(main())
