"""Auto-select must apply the per-device recommendation to the combos.

Faked devices only: a faked CPU resolves to small/base with ``int8`` and a
faked CUDA GPU resolves to large-v3-turbo with ``int8_float16``.  The combo
values must equal the recommendation from :func:`audio_whisper.models.recommend`.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from audio_whisper import gui, models


class FakeAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


class FakeTranscriber:
    def transcribe(
        self, samples, params=None, *, language=None, prompt=None, merge_previous=False
    ):
        return []


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def _make_window(app, monkeypatch, tmp_path, device: models.DeviceInfo):
    monkeypatch.setattr(models, "detect_device", lambda: device)
    monkeypatch.setenv("AUDIO_WHISPER_MODELS", str(tmp_path / "models"))
    window = gui.MainWindow(
        alerter=FakeAlerter(),
        transcriber_factory=lambda model, device_, language: FakeTranscriber(),
    )
    window.show()
    app.processEvents()
    return window


def _toggle_auto_select(window, app) -> None:
    """Re-tick the checkbox so the toggled handler applies the default."""
    window.auto_select_checkbox.setChecked(False)
    window.auto_select_checkbox.setChecked(True)
    app.processEvents()


def test_auto_select_applies_cpu_recommendation_at_startup(
    app, monkeypatch, tmp_path
):
    cpu = models.DeviceInfo(
        device="cpu", name="CPU", cpu_cores=8, ram_mb=16000, cuda_available=False
    )
    window = _make_window(app, monkeypatch, tmp_path, cpu)
    try:
        selection = models.select_default_model(cpu)
        assert selection.model in ("small", "base")
        assert selection.compute_type == "int8"
        assert selection.device == "cpu"
        assert window.auto_select_checkbox.isChecked()

        # Auto-select is on by default, so the visible combos already show the
        # CPU recommendation immediately after construction.
        assert models.get_spec(window.current_model()).name == selection.model
        assert window.compute_combo.currentData() == selection.device
        assert selection.model in window.recommendation_label.text()

        # Ticking must apply it again without duplicating combo entries.
        before = window.model_combo.count()
        _toggle_auto_select(window, app)
        assert window.model_combo.count() == before
        assert models.get_spec(window.current_model()).name == selection.model
        assert window.compute_combo.currentData() == selection.device
    finally:
        window.close()
        app.processEvents()


def test_auto_select_ticked_applies_cuda_recommendation(app, monkeypatch, tmp_path):
    gpu = models.DeviceInfo(
        device="cuda",
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_mb=4096,
        cpu_cores=8,
        ram_mb=16000,
        cuda_available=True,
    )
    window = _make_window(app, monkeypatch, tmp_path, gpu)
    try:
        selection = models.select_default_model(gpu)
        assert selection.model == "large-v3-turbo"
        assert selection.compute_type == "int8_float16"
        assert selection.device == "cuda"
        assert window.auto_select_checkbox.isChecked()

        # Startup already shows the CUDA recommendation.
        assert models.get_spec(window.current_model()).name == "large-v3-turbo"
        assert window.compute_combo.currentData() == "cuda"

        _toggle_auto_select(window, app)

        assert models.get_spec(window.current_model()).name == "large-v3-turbo"
        assert window.compute_combo.currentData() == "cuda"
    finally:
        window.close()
        app.processEvents()


def test_auto_select_untick_keeps_manual_choice(app, monkeypatch, tmp_path):
    cpu = models.DeviceInfo(
        device="cpu", name="CPU", cpu_cores=8, ram_mb=16000, cuda_available=False
    )
    window = _make_window(app, monkeypatch, tmp_path, cpu)
    try:
        _toggle_auto_select(window, app)  # apply recommendation first
        before_model = window.model_combo.currentData()
        assert before_model is not None
        window.auto_select_checkbox.setChecked(False)
        app.processEvents()
        assert window.auto_select_checkbox.isChecked() is False
        # Unticking must not silently change the visible selection.
        assert window.model_combo.currentData() == before_model

        # Once unchecked the manual choice is respected.
        index = window.model_combo.findData(models.DEFAULT_MODEL)
        assert index >= 0
        window.model_combo.setCurrentIndex(index)
        app.processEvents()
        assert window.model_combo.currentData() == models.DEFAULT_MODEL
    finally:
        window.close()
        app.processEvents()


def test_compute_choice_is_reapplied_while_auto_select_is_on(
    app, monkeypatch, tmp_path
):
    cpu = models.DeviceInfo(
        device="cpu", name="CPU", cpu_cores=8, ram_mb=16000, cuda_available=False
    )
    window = _make_window(app, monkeypatch, tmp_path, cpu)
    try:
        selection = models.select_default_model(cpu)
        assert window.compute_combo.currentData() == selection.device
        cuda_index = window.compute_combo.findData("cuda")
        assert cuda_index >= 0
        window.compute_combo.setCurrentIndex(cuda_index)
        app.processEvents()
        # Auto-select wins: the visible combo snaps back to the detected device.
        assert window.compute_combo.currentData() == selection.device
        assert models.get_spec(window.current_model()).name == selection.model
    finally:
        window.close()
        app.processEvents()
