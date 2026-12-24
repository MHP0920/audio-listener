"""D2: DeepFilterNet is optional; absence disables the control and is reported once."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from audio_whisper import gui
from audio_whisper.capture_pipeline import AudioChunk


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class SilentAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


def _block_df(monkeypatch):
    from audio_whisper import denoise

    monkeypatch.setitem(sys.modules, "df", None)
    if hasattr(denoise, "reset_availability_cache"):
        monkeypatch.setattr(denoise, "_DF_AVAILABLE", None)
    elif hasattr(denoise, "_denoise_available"):
        monkeypatch.setattr(denoise, "_denoise_available", None)
    return denoise


def _make_window(qapp, monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "quota.json")
    return gui.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )


def test_denoise_available_probe_sees_blocked_df(monkeypatch):
    from audio_whisper import denoise

    assert hasattr(denoise, "denoise_available"), "denoise.denoise_available helper missing"
    _block_df(monkeypatch)
    assert denoise.denoise_available() is False
    # A fake df module (with no torch) is all the probe needs at startup.
    import types

    fake = types.ModuleType("df")
    fake.enhance = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "df", fake)
    monkeypatch.setattr(denoise, "_DF_AVAILABLE", None)
    assert denoise.denoise_available() is True


def test_gui_disables_denoise_checkbox_with_install_hint_when_df_missing(
    qapp, monkeypatch, tmp_path
):
    from audio_whisper import denoise

    _block_df(monkeypatch)
    assert hasattr(denoise, "denoise_available")
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        assert window.denoise_checkbox.isEnabled() is False
        assert window.denoise_checkbox.isChecked() is False
        text = (
            window.denoise_checkbox.toolTip()
            + "\n"
            + window.denoise_status_label.text()
        ).lower()
        assert "pip install deepfilternet" in text
        assert "torch" in text
        assert "not bundled" in text or "optional" in text
    finally:
        window.close()
        qapp.processEvents()


def test_apply_denoise_skips_without_df(monkeypatch):
    from audio_whisper import denoise

    _block_df(monkeypatch)
    calls: list[str] = []

    class BoomDenoiser:
        def __init__(self, *args, **kwargs):
            calls.append("constructed")
            raise AssertionError("denoiser must not be constructed without df")

    monkeypatch.setattr(denoise, "DeepFilterNetDenoiser", BoomDenoiser)
    data = np.ones(1600, dtype=np.float32)
    out = denoise.apply_denoise(data, enabled=True)
    assert np.array_equal(out, data)
    assert calls == []


def test_worker_never_sends_chunk_to_denoiser_without_df(monkeypatch):
    from audio_whisper import denoise

    _block_df(monkeypatch)
    calls: list[str] = []

    def fail_load(*args, **kwargs):
        calls.append("load")
        raise AssertionError("load_denoiser must not be called without df")

    def fail_apply(*args, **kwargs):
        calls.append("apply")
        raise AssertionError("apply_denoise must not be called without df")

    monkeypatch.setattr(denoise, "load_denoiser", fail_load)
    monkeypatch.setattr(denoise, "apply_denoise", fail_apply)

    class RecordingTranscriber:
        def __init__(self):
            self.samples: list[np.ndarray] = []

        def transcribe(self, samples, params=None):
            self.samples.append(np.asarray(samples, dtype=np.float32).copy())
            return []

    transcriber = RecordingTranscriber()
    worker = gui.ListeningWorker(transcriber, lambda: None)
    worker.denoise_enabled = True
    samples = np.full(1600, 0.25, dtype=np.float32)
    chunk = AudioChunk(0, 0, samples.size, samples, 16000)
    errors: list[str] = []
    worker.error.connect(errors.append)
    assert worker._infer_chunk(chunk) == []
    assert calls == [], "no denoiser call is allowed when df is missing"
    assert errors == []
    assert len(transcriber.samples) == 1
    assert np.allclose(transcriber.samples[0], samples)


def test_saved_denoise_on_is_auto_disabled_and_reported_once(
    qapp, monkeypatch, tmp_path
):
    from audio_whisper import denoise

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"denoise": True}), encoding="utf-8")
    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(config))
    _block_df(monkeypatch)
    assert hasattr(denoise, "denoise_available")
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        assert window.denoise_checkbox.isChecked() is False
        assert window.denoise_checkbox.isEnabled() is False
        status_text = window.statusBar().currentMessage().lower()
        label_text = (
            window.denoise_status_label.text() + " " + window.denoise_checkbox.toolTip()
        ).lower()
        assert "denoise" in label_text and "pip install deepfilternet" in label_text
        assert "denoise" in status_text and (
            "not installed" in status_text or "unavailable" in status_text
        )
        # Re-applying the saved setting is idempotent and reports only once.
        shown: list[str] = []
        window.statusBar().showMessage = lambda message, *a: shown.append(str(message))
        assert hasattr(window, "_apply_saved_config")
        window._apply_saved_config({"denoise": True})
        window._apply_saved_config({"denoise": True})
        reports = [
            message
            for message in shown
            if "denoise" in message.lower()
            and ("not installed" in message.lower() or "unavailable" in message.lower())
        ]
        assert len(reports) <= 1
    finally:
        window.close()
        qapp.processEvents()
