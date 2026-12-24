"""v2 GUI/state-machine tests (offscreen, fakes only)."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from audio_whisper import gui, models
from audio_whisper.audio_capture import CaptureStream, FakeCapture
from audio_whisper.state import ListeningState, ListeningStateMachine
from audio_whisper.virtual_audio import VirtualAudioStatus, VirtualCard


class FakeAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(
        self, samples, params=None, *, language=None, prompt=None, merge_previous=False
    ):
        self.calls += 1
        return []


class EmptyThenChunkCapture(CaptureStream):
    """Delivers two empty timeouts, then one chunk, then fails."""

    def __init__(self) -> None:
        self.reads = 0

    def read(self, frames=1600, timeout=2.0):
        self.reads += 1
        if self.reads <= 2:
            return np.zeros(0, dtype=np.float32)
        if self.reads == 3:
            return np.zeros(1600, dtype=np.float32)
        raise RuntimeError("end of test capture")

    def close(self) -> None:
        pass


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def window(app, monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIO_WHISPER_MODELS", str(tmp_path / "models"))
    win = gui.MainWindow(
        alerter=FakeAlerter(),
        transcriber_factory=lambda model, device, language: FakeTranscriber(),
    )
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def test_state_machine_requires_model_device_and_chunk():
    machine = ListeningStateMachine()
    assert machine.state is ListeningState.IDLE
    update = machine.begin_download("small")
    assert update.message == "Downloading model small"
    update = machine.update_progress(50, 100)
    assert update.percent == 50
    assert not machine.can_listen
    update = machine.downloading_finished()
    assert update.message == "Loading model small"
    assert not machine.can_listen
    machine.device_opened()
    assert machine.state is ListeningState.OPENING_DEVICE
    assert not machine.can_listen
    machine.first_chunk()
    assert machine.can_listen
    assert machine.message() == "Listening..."


def test_state_machine_errors_return_to_idle():
    machine = ListeningStateMachine()
    machine.begin_loading("small")
    update = machine.fail("CUDA out of memory")
    assert update.state is ListeningState.IDLE
    assert machine.state is ListeningState.IDLE
    assert "CUDA out of memory" in machine.last_error
    # An error must never leave the UI in LISTENING.
    assert not machine.can_listen


def test_gui_defaults_keep_v11_shape_and_add_v2_widgets(window):
    # v1.1 contract: two top-level tabs; v2 auto-select shows the detected
    # per-device recommendation immediately instead of a stale turbo/cpu default.
    selection = models.select_default_model()
    assert window.tabs.count() == 2
    assert models.get_spec(window.current_model()).name == selection.model
    assert window.compute_combo.currentData() == selection.device
    assert window.settings_tabs.count() == 2
    assert window.settings_tabs.tabText(0) == "Settings"
    assert window.settings_tabs.tabText(1) == "Virtual sound card"
    assert window.engine_mode_combo.currentData() == "local"
    assert window.api_provider_combo.count() >= 2
    assert window.groq_keys_input.echoMode().name == "Password"
    assert window.openai_key_input.echoMode().name == "Password"
    assert window.passthrough_checkbox.isChecked() is False
    assert window.progress_bar.isVisible() is False
    assert window.cancel_button.isVisible() is False
    assert "RTF" in window.rtf_label.text()
    assert window.auto_select_checkbox.isChecked() is True


def test_engine_mode_switches_enabled_control_groups(window, app):
    """Local mode disables API fields; API mode disables local model controls."""
    window.engine_mode_combo.setCurrentIndex(0)  # Local
    app.processEvents()
    assert window.groq_keys_input.isEnabled() is False
    assert window.groq_model_combo.isEnabled() is False
    assert window.openai_base_input.isEnabled() is False
    assert window.openai_key_input.isEnabled() is False
    assert window.openai_model_input.isEnabled() is False
    assert window.model_combo.isEnabled() is True
    assert window.compute_combo.isEnabled() is True
    assert window.auto_select_checkbox.isEnabled() is True
    assert window.install_model_button.isEnabled() is True

    window.engine_mode_combo.setCurrentIndex(1)  # API
    window.api_provider_combo.setCurrentIndex(0)  # Groq
    app.processEvents()
    assert window.groq_keys_input.isEnabled() is True
    assert window.groq_model_combo.isEnabled() is True
    assert window.openai_base_input.isEnabled() is False
    assert window.openai_key_input.isEnabled() is False
    assert window.openai_model_input.isEnabled() is False
    assert window.model_combo.isEnabled() is False
    assert window.compute_combo.isEnabled() is False
    assert window.auto_select_checkbox.isEnabled() is False
    assert window.install_model_button.isEnabled() is False

    window.api_provider_combo.setCurrentIndex(1)  # OpenAI-compatible
    app.processEvents()
    assert window.groq_keys_input.isEnabled() is False
    assert window.groq_model_combo.isEnabled() is False
    assert window.openai_base_input.isEnabled() is True
    assert window.openai_key_input.isEnabled() is True
    assert window.openai_model_input.isEnabled() is True
    assert window.model_combo.isEnabled() is False

    window.engine_mode_combo.setCurrentIndex(0)  # back to Local
    app.processEvents()
    assert window.model_combo.isEnabled() is True
    assert window.compute_combo.isEnabled() is True
    assert window.install_model_button.isEnabled() is True


def test_download_progress_label_and_cancel_visibility(window, app):
    window.state_machine.begin_download("small")
    window.state_machine.update_progress(120, 1000)
    app.processEvents()
    assert "Downloading model small" in window.progress_label.text()
    assert "120" in window.progress_label.text()
    assert window.progress_bar.isVisible() is True
    assert window.progress_bar.maximum() == 1000
    assert window.progress_bar.value() == 120
    assert window.cancel_button.isVisible() is True
    assert not window.start_button.isEnabled()

    window._on_install_finished("/tmp/fake-small")
    app.processEvents()
    assert window.state_machine.state is ListeningState.IDLE
    assert window.progress_bar.isVisible() is False
    assert window.cancel_button.isVisible() is False
    assert window.start_button.isEnabled()


def test_loading_state_label_then_listening_hides_progress(window, app):
    class DummyWorker:
        def stop(self):
            pass

        def wait(self, *args):
            return True

    window.worker = DummyWorker()
    window.state_machine.begin_loading("small")
    app.processEvents()
    assert window.progress_label.text() == "Loading model small"
    assert window.progress_bar.isVisible() is True
    window._on_worker_state("OPENING_DEVICE")
    app.processEvents()
    window._on_worker_state("LISTENING")
    app.processEvents()
    assert window.state_machine.state is ListeningState.LISTENING
    assert window.progress_label.isVisible() is False
    assert window.stop_button.isEnabled() is True


def test_errors_are_visible_and_return_to_idle(window, app):
    window.state_machine.begin_loading("small")
    window._on_error("No space left on device")
    app.processEvents()
    assert window.state_machine.state is ListeningState.IDLE
    assert "No space left" in window.statusBar().currentMessage()
    assert "[ERROR] No space left" in window.transcript_view.toPlainText()
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.progress_bar.isVisible() is False


def test_local_start_without_installed_model_does_not_download(window, app, monkeypatch):
    monkeypatch.setenv("AUDIO_WHISPER_MODELS", str(os.environ["AUDIO_WHISPER_MODELS"]))
    window.keyword_input.setPlainText("xin chào")
    window.engine_mode_combo.setCurrentIndex(0)  # Local
    window._using_custom_factory = False  # exercise the real local-model guard
    window.start_listening()
    app.processEvents()
    assert window.worker is None
    message = window.statusBar().currentMessage()
    assert "not installed" in message
    assert "Install model" in message
    assert window.state_machine.state is ListeningState.IDLE


def test_worker_only_says_listening_after_first_chunk():
    capture = EmptyThenChunkCapture()
    states: list[str] = []
    statuses: list[str] = []
    errors: list[str] = []
    worker = gui.ListeningWorker(FakeTranscriber(), lambda: capture)
    worker.state_changed.connect(states.append)
    worker.status_changed.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.run()  # direct: deterministic
    assert "Listening…" not in statuses[:1]
    assert states[0] == ListeningState.OPENING_DEVICE.value
    assert ListeningState.LISTENING.value in states
    assert states.index(ListeningState.LISTENING.value) > states.index(
        ListeningState.OPENING_DEVICE.value
    )
    assert errors and "end of test capture" in errors[0]
    # Audit repair B: a capture read failure is reported and the session is
    # restarted instead of silently ending the worker.
    assert worker.restarts >= 1
    assert any("restart" in status.casefold() for status in statuses)
    assert capture.reads >= 4


def test_worker_listening_transcript_and_rtf(window, app):
    window.keyword_input.setPlainText("xin chào")
    window.mute_button.setChecked(True)
    window._on_rtf(0.5)
    assert "2.0× real-time" in window.rtf_label.text()
    window._on_rtf(1.4)
    assert "behind real-time" in window.rtf_label.text()


def test_api_engine_settings_build_without_network(window):
    window.engine_mode_combo.setCurrentIndex(1)
    window.api_provider_combo.setCurrentIndex(0)
    window.groq_keys_input.setText("gsk_a, gsk_b")
    window.groq_model_combo.setCurrentText("whisper-large-v3")
    engine, model = window._build_api_engine("vi", ["xin chào"])
    assert isinstance(engine, gui.GroqEngine)
    assert len(engine.key_pool) == 2
    assert model == "whisper-large-v3"

    window.api_provider_combo.setCurrentIndex(1)
    window.openai_base_input.setText("http://localhost:8000")
    window.openai_key_input.setText("sk-local")
    window.openai_model_input.setText("whisper-1")
    engine, model = window._build_api_engine("vi", ["a"])
    assert isinstance(engine, gui.OpenAICompatEngine)
    assert engine.url == "http://localhost:8000/v1/audio/transcriptions"
    assert model == "whisper-1"


def test_api_start_without_keys_stays_idle(window, app):
    window.engine_mode_combo.setCurrentIndex(1)
    window.api_provider_combo.setCurrentIndex(0)
    window.groq_keys_input.clear()
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    app.processEvents()
    assert window.worker is None
    assert "Groq API key" in window.statusBar().currentMessage()
    assert window.start_button.isEnabled()


def test_virtual_card_panel_uses_manager(window, app):
    class FakeManager:
        def __init__(self):
            self.created = False
            self.passthrough = False

        def status(self):
            return VirtualAudioStatus(
                supported=True,
                backend="pipewire-pulse",
                created=self.created,
                sink_name="AudioWhisper_Virtual",
                monitor_source="AudioWhisper_Virtual.monitor",
                message="ready",
                guidance="silent capture is the default",
                passthrough=self.passthrough,
            )

        def create(self):
            self.created = True
            return VirtualCard(created=True)

        def remove(self):
            self.created = False
            return True

        def set_passthrough(self, enabled):
            self.passthrough = enabled
            return VirtualCard(passthrough=enabled)

    fake = FakeManager()
    window.virtual_manager = fake
    window._refresh_virtual_status()
    app.processEvents()
    assert window.create_virtual_button.isEnabled()
    assert window.passthrough_checkbox.isChecked() is False
    window._create_virtual_card()
    app.processEvents()
    assert fake.created is True
    assert window.remove_virtual_button.isEnabled()
    window.passthrough_checkbox.setChecked(True)
    app.processEvents()
    assert fake.passthrough is True
    window._remove_virtual_card()
    app.processEvents()
    assert window.create_virtual_button.isEnabled()


def test_groq_usage_is_masked_and_shows_cooldown(window):
    from audio_whisper.engines import GroqEngine, KeyPool

    class EmptyTransport:
        def request(self, *args, **kwargs):
            raise AssertionError("no HTTP in this test")

    engine = GroqEngine(
        ["gsk_secret_aaaa1111", "gsk_secret_bbbb2222"],
        transport=EmptyTransport(),
    )
    engine.key_pool.acquire()
    engine.key_pool.record_rate_limit("gsk_secret_bbbb2222", 42.0)
    window._refresh_groq_usage(engine)
    text = window.groq_usage_label.text()
    assert "gsk_…1111" in text and "gsk_…2222" in text
    assert "gsk_secret_aaaa1111" not in text
    assert "cooldown" in text.casefold()
    assert "uses 1" in text


def test_app_worker_announces_listening_after_empty_timeouts():
    from audio_whisper import app as app_module

    class WorkerTranscriber:
        def transcribe(
            self, samples, params=None, *, language=None, prompt=None, merge_previous=False
        ):
            return []

    statuses: list[str] = []
    errors: list[str] = []
    capture = EmptyThenChunkCapture()
    worker = app_module.ListeningWorker(WorkerTranscriber(), lambda: capture)
    worker.status_changed.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.run()
    assert "Listening…" in statuses, "a later chunk must still enable Listening"
    assert errors and "end of test capture" in errors[0]
    # Audit repair B: the read failure restarts the capture session.
    assert worker.restarts >= 1


def test_apply_recommendation_does_not_duplicate_combo_items(window, app):
    before = window.model_combo.count()
    window._apply_recommendation()
    app.processEvents()
    assert window.model_combo.count() == before
    assert window.model_combo.currentData() is not None


# ------------------------------------------------------------ offline status
def test_model_status_reports_not_installed_with_install_button(window):
    """Empty per-test model dir: the selected model is not offline-ready."""
    text = window.model_status_label.text()
    assert "Not installed" in text
    assert window.install_model_button.isEnabled()


def test_model_status_shows_installed_offline_ready_on_model_change(
    window, app, tmp_path
):
    """Installing the model flips the label; the label refreshes on change."""
    root = Path(os.environ["AUDIO_WHISPER_MODELS"])
    small = root / "small"
    small.mkdir(parents=True)
    (small / "model.bin").write_bytes(b"fake-weights")

    index = window.model_combo.findData("small")
    assert index >= 0
    # Move away first so selecting small emits a real change (startup already
    # shows small when auto-select is on).
    window.model_combo.setCurrentIndex(0)
    app.processEvents()
    window.model_combo.setCurrentIndex(index)
    app.processEvents()
    assert "small:" in window.model_status_label.text()
    assert "Installed (offline-ready)" in window.model_status_label.text()

    # Refreshing on model change: back to the (not installed) default model.
    window.model_combo.setCurrentIndex(0)
    app.processEvents()
    assert window.current_model() in window.model_status_label.text()
    assert "Not installed" in window.model_status_label.text()
    assert "Installed (offline-ready)" not in window.model_status_label.text()


def test_model_status_tracks_typed_local_model_path(window, app, tmp_path):
    custom = tmp_path / "my-ct2-model"
    custom.mkdir()
    (custom / "model.bin").write_bytes(b"fake-weights")
    window.model_combo.setEditText(str(custom))
    app.processEvents()
    assert window.current_model() == str(custom)
    assert str(custom) in window.model_status_label.text()
    assert "Installed (offline-ready)" in window.model_status_label.text()


def _wait_until(app, condition, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_install_button_starts_download_progress_flow(window, app, monkeypatch):
    """The Install button runs the real progress flow (mocked download)."""
    window.model_combo.setCurrentIndex(window.model_combo.findData("small"))
    app.processEvents()
    assert "Not installed" in window.model_status_label.text()

    gate = threading.Event()
    calls: list[str] = []

    def fake_install(name, *, root=None, progress=None, cancel=None, **kwargs):
        calls.append(name)
        if progress is not None:
            progress(0, 1000)
        gate.wait(5)
        if progress is not None:
            progress(1000, 1000)
        return str((Path(root) if root else Path(models.models_root())) / name)

    monkeypatch.setattr(models, "install_model", fake_install)

    window._install_model()
    app.processEvents()
    assert calls == ["small"]
    assert window.state_machine.state is ListeningState.DOWNLOADING
    assert "Downloading model small" in window.progress_label.text()
    assert window.progress_bar.isVisible()
    assert window.cancel_button.isVisible()
    # No second download can start while the first is running.
    assert window.install_model_button.isEnabled() is False
    assert window.install_model_button.text() == "Downloading…"

    gate.set()
    assert _wait_until(
        app,
        lambda: window.model_install_worker is None
        and window.state_machine.state is ListeningState.IDLE,
    )
    assert window.progress_bar.isVisible() is False
    assert "Model installed for offline use" in window.statusBar().currentMessage()
    # The button is usable again after the worker exits.
    assert window.install_model_button.isEnabled() is True


def test_install_button_reenabled_after_cancel_and_error(window, app):
    window.model_combo.setCurrentIndex(window.model_combo.findData("small"))
    app.processEvents()

    window.state_machine.begin_download("small")
    window._refresh_model_status()
    assert window.install_model_button.isEnabled() is False

    window._on_install_cancelled()
    app.processEvents()
    assert window.state_machine.state is ListeningState.IDLE
    assert window.install_model_button.isEnabled() is True

    window.state_machine.begin_download("small")
    window._refresh_model_status()
    assert window.install_model_button.isEnabled() is False
    window._on_install_failed("No space left on device")
    app.processEvents()
    assert window.state_machine.state is ListeningState.IDLE
    assert window.install_model_button.isEnabled() is True
    assert "No space left" in window.statusBar().currentMessage()
