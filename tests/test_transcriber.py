"""Transcriber selection, WAV loading and real CPU transcription tests."""

from __future__ import annotations

import math
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_whisper.transcriber import (
    DEFAULT_MODEL,
    Transcriber,
    TranscriberError,
    compute_type_for,
    load_wav,
    resolve_model,
)

SAMPLE_WAV = Path(__file__).resolve().parent / "assets" / "sample_en.wav"


def _write_tone(path: Path, seconds: float = 1.0, rate: int = 8000) -> None:
    frames = int(seconds * rate)
    payload = bytearray()
    for index in range(frames):
        value = int(0.25 * 32767 * math.sin(2 * math.pi * 440 * index / rate))
        payload.extend(int(value).to_bytes(2, "little", signed=True))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(payload))


def test_default_model_and_aliases():
    assert DEFAULT_MODEL == "deepdml/faster-whisper-large-v3-turbo-ct2"
    assert resolve_model("turbo") == DEFAULT_MODEL
    assert resolve_model("large-v3-turbo") == DEFAULT_MODEL
    assert resolve_model("tiny") == "tiny"
    assert resolve_model("large-v3") == "large-v3"
    assert resolve_model("") == DEFAULT_MODEL
    assert resolve_model("base") == "base"


def test_local_model_directory_is_accepted(tmp_path: Path):
    local = tmp_path / "my-ct2-model"
    local.mkdir()
    assert resolve_model(str(local)) == str(local)


def test_compute_type_cpu_and_cuda():
    assert compute_type_for("cpu") == "int8"
    assert compute_type_for("cuda") == "float16"
    assert Transcriber(device="cpu").compute_type == "int8"
    assert Transcriber(device="cuda").compute_type == "float16"


def test_wav_loader_resamples_and_converts_to_mono(tmp_path: Path):
    path = tmp_path / "tone.wav"
    _write_tone(path, seconds=1.0, rate=8000)
    samples = load_wav(path)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size == 16000
    assert np.max(np.abs(samples)) > 0.1


def test_transcriber_passes_model_device_and_language(monkeypatch):
    created: dict[str, object] = {}
    called: dict[str, object] = {}

    class FakeModel:
        def __init__(self, model_name, **kwargs):
            created["model_name"] = model_name
            created.update(kwargs)

        def transcribe(self, audio, language=None, vad_filter=True, beam_size=5):
            called.update(
                {"language": language, "vad_filter": vad_filter, "beam_size": beam_size}
            )
            called["audio_size"] = len(audio)
            segment = types.SimpleNamespace(start=0.0, end=1.0, text=" Xin chào ")
            segments = [segment, types.SimpleNamespace(start=1.0, end=2.0, text="  ")]
            return iter(segments), types.SimpleNamespace(language="vi")

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    transcriber = Transcriber(model_name="turbo", device="cuda", language="vi")
    segments = transcriber.transcribe(np.zeros(16000, dtype=np.float32))

    assert created["model_name"] == DEFAULT_MODEL
    assert created["device"] == "cuda"
    assert created["compute_type"] == "float16"
    assert called["language"] == "vi"
    assert called["vad_filter"] is True
    assert [segment.text for segment in segments] == ["Xin chào"]
    assert transcriber.loaded is True


def test_cpu_compute_type_used_for_cpu(monkeypatch):
    created: dict[str, object] = {}

    class FakeModel:
        def __init__(self, model_name, **kwargs):
            created.update(kwargs)

        def transcribe(self, audio, language=None, vad_filter=True, beam_size=5):
            segments = [types.SimpleNamespace(start=0, end=1, text="hello")]
            return iter(segments), types.SimpleNamespace(language="vi")

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    Transcriber(model_name="tiny", device="cpu").transcribe(np.zeros(1600, dtype=np.float32))
    assert created["compute_type"] == "int8"
    assert created["device"] == "cpu"


def test_cuda_load_failure_has_clear_message(monkeypatch):
    class FailingModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("CUDA driver not found")

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FailingModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    transcriber = Transcriber(model_name="large-v3-turbo", device="cuda")
    with pytest.raises(TranscriberError) as error:
        transcriber.transcribe(np.zeros(1600, dtype=np.float32))
    message = str(error.value)
    assert "CUDA" in message
    assert "CPU" in message


def test_empty_audio_returns_no_segments():
    assert Transcriber(model_name="tiny").transcribe(np.zeros(0, dtype=np.float32)) == []


def test_real_tiny_model_transcribes_sample_audio():
    """Real CPU transcription of the bundled sample (language English)."""
    if not SAMPLE_WAV.is_file():
        pytest.skip(f"sample audio missing: {SAMPLE_WAV}")
    transcriber = Transcriber(model_name="tiny", device="cpu", language="en")
    try:
        text = transcriber.transcribe_text(SAMPLE_WAV)
    except TranscriberError as exc:
        pytest.skip(f"faster-whisper model could not be downloaded/loaded: {exc}")
    assert text.strip(), "expected a non-empty transcript"
    lowered = text.casefold()
    assert "hello" in lowered or "test" in lowered or "world" in lowered
