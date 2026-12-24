"""Audio capture abstraction, fake source and chunking tests."""

from __future__ import annotations

import numpy as np
import pytest

from audio_whisper.audio_capture import (
    DEFAULT_DEVICE_LABEL,
    AudioChunker,
    FakeCapture,
    TARGET_SAMPLE_RATE,
    list_devices,
    resample_audio,
)


def test_import_is_cross_platform_safe():
    # Importing the module must not require PulseAudio or WASAPI libraries.
    import audio_whisper.audio_capture as module

    assert module.TARGET_SAMPLE_RATE == 16000


def test_device_list_starts_with_system_default_loopback():
    devices = list_devices(include_microphones=False)
    assert devices
    assert devices[0].id is None
    assert devices[0].label == DEFAULT_DEVICE_LABEL
    assert devices[0].is_default is True
    assert all(device.kind == "loopback" for device in devices)


def test_fake_capture_reads_and_closes():
    fake = FakeCapture([np.ones(1600, dtype=np.float32), np.zeros(1600, dtype=np.float32)])
    first = fake.read()
    second = fake.read()
    assert first.shape == (1600,)
    assert second.shape == (1600,)
    assert np.allclose(first, 1.0)
    fake.close()
    with pytest.raises(RuntimeError):
        fake.read()


def test_audio_chunker_emits_fixed_windows():
    chunker = AudioChunker(
        sample_rate=TARGET_SAMPLE_RATE, chunk_seconds=1.0, min_flush_seconds=0.2
    )
    assert chunker.push(np.zeros(8000, dtype=np.float32)) == []
    completed = chunker.push(np.zeros(12000, dtype=np.float32))
    assert len(completed) == 1
    assert completed[0].size == 16000
    assert chunker.buffered_samples == 4000
    flushed = chunker.flush()
    assert len(flushed) == 1
    assert flushed[0].size == 4000
    assert chunker.buffered_samples == 0


def test_audio_chunker_discards_tiny_tail():
    chunker = AudioChunker(sample_rate=16000, chunk_seconds=1.0)
    chunker.push(np.zeros(16000 + 100, dtype=np.float32))
    assert chunker.flush() == []


def test_resample_audio_changes_length():
    source = np.zeros(8000, dtype=np.float32)
    result = resample_audio(source, 8000, 16000)
    assert result.size == 16000
    same = resample_audio(source, 8000, 8000)
    assert same.size == 8000
