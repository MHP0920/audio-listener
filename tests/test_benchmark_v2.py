"""Benchmark script tests: --help without deps, RTF/WER math, no network."""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import types
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "benchmark.py"


def load_benchmark():
    spec = importlib.util.spec_from_file_location("audio_whisper_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_wav(path: Path, seconds: float = 0.5, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(seconds * rate))


def test_benchmark_help_without_optional_dependencies():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert result.returncode == 0
    assert "RTF" in result.stdout
    assert "FLEURS" in result.stdout
    assert "--audio-dir" in result.stdout


def test_rtf_wer_cer_math():
    benchmark = load_benchmark()
    assert benchmark.compute_rtf(2.5, 5.0) == 0.5
    assert math.isinf(benchmark.compute_rtf(1.0, 0.0))
    assert benchmark.word_error_rate("xin chào các bạn", "xin chào các bạn") == 0.0
    assert benchmark.word_error_rate("xin chào", "xin") == 0.5
    assert benchmark.character_error_rate("abc", "abd") == 1 / 3
    assert benchmark.word_error_rate("Xin chào!", "xin chào") == 0.0
    assert benchmark.character_error_rate("abc!", "ABC") == 0.0


def test_discover_clips_pairs_references(tmp_path):
    benchmark = load_benchmark()
    write_wav(tmp_path / "a.wav")
    (tmp_path / "a.txt").write_text("xin chào", encoding="utf-8")
    write_wav(tmp_path / "b.wav")
    clips = benchmark.discover_clips(tmp_path)
    assert len(clips) == 2
    assert clips[0][0].name == "a.wav"
    assert clips[0][1] is not None
    assert clips[1][1] is None


def test_main_without_audio_returns_error(capsys):
    benchmark = load_benchmark()
    assert benchmark.main(["--models", "small"]) == 2
    assert "No audio clips" in capsys.readouterr().err


def test_benchmark_model_aggregates_with_fake_engine(tmp_path, monkeypatch):
    benchmark = load_benchmark()
    write_wav(tmp_path / "clip.wav", seconds=1.0)
    (tmp_path / "clip.txt").write_text("xin chào các bạn", encoding="utf-8")
    created = {}

    class FakeEngine:
        def __init__(self, model_name, **kwargs):
            created["model"] = model_name
            created.update(kwargs)

        def load(self):
            pass

        def transcribe(self, path):
            return types.SimpleNamespace(text="xin chào các bạn", rtf=0.25)

    monkeypatch.setattr("audio_whisper.engines.LocalEngine", FakeEngine)
    clips = benchmark.discover_clips(tmp_path)
    result = benchmark.benchmark_model(
        "small",
        clips,
        device="cpu",
        compute_type="int8",
        language="vi",
        models_dir=str(tmp_path),
        allow_download=False,
        beam_size=2,
        vad_filter=True,
    )
    assert created["model"] == "small"
    assert created["allow_download"] is False
    assert result.audio_seconds == 1.0
    assert result.rtf >= 0
    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.clips[0].text == "xin chào các bạn"


def test_benchmark_missing_model_fails_cleanly_without_download(tmp_path):
    write_wav(tmp_path / "clip.wav", seconds=0.1)
    env = dict(os.environ)
    env["AUDIO_WHISPER_MODELS"] = str(tmp_path / "empty-models")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--audio-dir",
            str(tmp_path),
            "--models",
            "small",
        ],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=120,
        env=env,
    )
    assert result.returncode == 1
    assert "not installed locally" in result.stderr
    assert "Downloading" not in result.stderr
