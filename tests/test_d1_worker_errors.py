"""D1: permanent vs transient chunk errors, honest Start/Stop state, no dialog spam."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from audio_whisper import app as app_module
from audio_whisper import gui
from audio_whisper.capture_pipeline import AudioChunk
from audio_whisper.state import ListeningState

os_offscreen = __import__("os")
os_offscreen.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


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


class FakeMessageBox:
    warnings: list[str] = []
    questions: list[str] = []
    answer = None

    @classmethod
    def reset(cls) -> None:
        cls.warnings = []
        cls.questions = []

    @classmethod
    def warning(cls, parent, title, text):
        cls.warnings.append(str(text))

    @classmethod
    def question(cls, parent, title, text, *args, **kwargs):
        cls.questions.append(str(text))
        if cls.answer is not None:
            return cls.answer
        from PyQt6.QtWidgets import QMessageBox

        return QMessageBox.StandardButton.No


FakeMessageBox.answer = __import__("PyQt6.QtWidgets", fromlist=["QMessageBox"]).QMessageBox.StandardButton.No


def _chunk(index: int = 0) -> AudioChunk:
    samples = np.zeros(1600, dtype=np.float32)
    return AudioChunk(index, 0, samples.size, samples, 16000)


class FakeActiveWorker:
    """A worker that is really running until the test (or stop) ends it."""

    def __init__(self) -> None:
        self.running = True
        self.stop_calls = 0
        self.wait_calls = 0

    def isRunning(self) -> bool:  # noqa: N802 - Qt API
        return self.running

    def stop(self) -> None:
        self.stop_calls += 1

    def wait(self, timeout: int | None = None) -> bool:
        self.wait_calls += 1
        self.running = False
        return True

    def disconnect(self) -> None:
        pass


def _make_window(qapp, monkeypatch, tmp_path, *, window_cls=gui.MainWindow):
    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "quota.json")
    return window_cls(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )


def _set_listening(window, qapp):
    window.state_machine.begin_loading("small")
    window.state_machine.device_opened()
    window.state_machine.first_chunk()
    qapp.processEvents()


def wait_until(predicate, timeout: float = 5.0, qapp=None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if qapp is not None:
            qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    if qapp is not None:
        qapp.processEvents()
    return predicate()


class RaisingTranscriber:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def transcribe(self, samples, params=None):
        self.calls += 1
        raise self.exc


@pytest.mark.parametrize(
    "exc",
    [
        ModuleNotFoundError("No module named 'missing_lib'"),
        ImportError("cannot import name 'x'"),
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"),
        RuntimeError("Could not load model 'small' on cuda"),
        RuntimeError("DeepFilterNet is not installed. Install 'deepfilternet'."),
    ],
)
def test_permanent_chunk_error_stops_worker_and_reports_once(exc):
    transcriber = RaisingTranscriber(exc)
    worker = gui.ListeningWorker(transcriber, lambda: None)
    errors: list[str] = []
    worker.error.connect(errors.append)
    assert worker._infer_chunk(_chunk(1)) is None
    assert worker._stop is True, f"permanent error must stop the worker: {exc!r}"
    assert len(errors) == 1
    # A second chunk after a permanent error must not run or re-report.
    assert worker._infer_chunk(_chunk(2)) is None
    assert len(errors) == 1
    assert transcriber.calls == 1


def test_transient_chunk_error_keeps_worker_running():
    transcriber = RaisingTranscriber(RuntimeError("temporary network timeout"))
    worker = gui.ListeningWorker(transcriber, lambda: None)
    errors: list[str] = []
    worker.error.connect(errors.append)
    assert worker._infer_chunk(_chunk(1)) is None
    assert worker._stop is False
    assert len(errors) == 1 and "temporary network timeout" in errors[0]
    assert worker._infer_chunk(_chunk(2)) is None
    assert len(errors) == 2
    assert transcriber.calls == 2


def test_permanent_chunk_error_stops_worker_once_and_keeps_start_locked_until_finished(
    qapp, monkeypatch, tmp_path
):
    FakeMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", FakeMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        message = "Chunk 7 failed: ModuleNotFoundError: No module named 'missing_lib'"
        window._on_error(message)
        qapp.processEvents()
        assert fake.stop_calls >= 1, "permanent error must call worker.stop()"
        assert window.state_machine.state is ListeningState.IDLE
        assert len(FakeMessageBox.warnings) == 1, "permanent error must dialog exactly once"
        assert not window.start_button.isEnabled(), (
            "Start must stay disabled while the old worker is still running"
        )
        # Repeating the same error is deduplicated: no second dialog.
        window._on_error(message)
        qapp.processEvents()
        assert len(FakeMessageBox.warnings) == 1
        # Once the real worker has finished, Start becomes available again.
        fake.running = False
        window._on_worker_finished()
        qapp.processEvents()
        assert window.worker is None
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        # Stale state_changed from the finishing worker must not re-enable Stop.
        window._on_worker_state("LISTENING")
        qapp.processEvents()
        assert not window.stop_button.isEnabled()
        assert window.start_button.isEnabled()
    finally:
        window.close()
        qapp.processEvents()


def test_transient_chunk_error_keeps_ui_listening_and_non_blocking(
    qapp, monkeypatch, tmp_path
):
    FakeMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", FakeMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        message = "Chunk 3 failed: temporary network timeout"
        window._on_error(message)
        qapp.processEvents()
        assert window.state_machine.state is ListeningState.LISTENING
        assert not window.start_button.isEnabled()
        assert window.stop_button.isEnabled()
        assert message in window.statusBar().currentMessage()
        text = window.transcript_view.toPlainText()
        assert text.count(f"[ERROR] {message}") == 1
        assert FakeMessageBox.warnings == [], "transient chunk error must not open a dialog"
        # The same transient message repeated must never open a dialog either.
        for _ in range(4):
            window._on_error(message)
            qapp.processEvents()
        assert FakeMessageBox.warnings == []
        assert window.state_machine.state is ListeningState.LISTENING
        assert window.stop_button.isEnabled()
        assert not window.start_button.isEnabled()
        assert fake.stop_calls == 0, "transient errors must not stop the worker"
    finally:
        window.close()
        qapp.processEvents()


def test_start_stop_track_real_worker_and_h1_race(qapp, monkeypatch, tmp_path):
    FakeMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", FakeMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    _set_listening(window, qapp)
    window._set_running("Listening…")
    window.keyword_input.setPlainText("xin chào")
    try:
        # Asking to start while the old worker runs must not create a second session.
        window.start_listening()
        qapp.processEvents()
        assert window.worker is fake
        assert not window.start_button.isEnabled()
        # H1 race: a transient chunk error must never light Start while the worker runs.
        window._on_error("Chunk 1 failed: temporary timeout")
        qapp.processEvents()
        assert fake.isRunning() is True
        assert not window.start_button.isEnabled()
        assert window.stop_button.isEnabled()
        # Stale LISTENING after the worker finished must not re-enable Stop.
        fake.running = False
        window._on_worker_finished()
        qapp.processEvents()
        window._on_worker_state("LISTENING")
        qapp.processEvents()
        assert not window.stop_button.isEnabled()
        assert window.start_button.isEnabled()
    finally:
        window.close()
        qapp.processEvents()


class ContinuousErrorWorker(gui.QThread):
    transcript_ready = gui.pyqtSignal(str)
    chunk_ready = gui.pyqtSignal(object)
    tentative_ready = gui.pyqtSignal(str)
    timing_ready = gui.pyqtSignal(object)
    raw_entry = gui.pyqtSignal(object)
    raw_chunk = gui.pyqtSignal(object)
    behind_changed = gui.pyqtSignal(float, int)
    error = gui.pyqtSignal(str)
    status_changed = gui.pyqtSignal(str)
    state_changed = gui.pyqtSignal(str)
    progress = gui.pyqtSignal(int, int)
    rtf_changed = gui.pyqtSignal(float)

    def __init__(self, engine, capture_factory, chunk_seconds=4.0, parent=None, **kwargs):
        super().__init__(parent)
        self._stop_flag = False
        self.stop_calls = 0
        self.emitted = 0

    def stop(self) -> None:
        self.stop_calls += 1
        self._stop_flag = True

    def run(self) -> None:
        while not self._stop_flag:
            self.error.emit(f"Chunk {self.emitted} failed: temporary timeout")
            self.emitted += 1
            time.sleep(0.01)


def test_continuous_failing_chunks_show_at_most_one_dialog_and_stop_works(
    qapp, monkeypatch, tmp_path
):
    FakeMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", FakeMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    window.worker_class = ContinuousErrorWorker
    window.keyword_input.setPlainText("xin chào")
    try:
        window.start_listening()
        assert wait_until(
            lambda: window.worker is not None
            and window.worker.isRunning()
            and "[ERROR]" in window.transcript_view.toPlainText(),
            qapp=qapp,
        )
        qapp.processEvents()
        assert len(FakeMessageBox.warnings) <= 1
        assert window.stop_button.isEnabled(), "Stop must stay usable after chunk errors"
        assert not window.start_button.isEnabled()
        worker = window.worker
        assert worker is not None
        window.stop_button.click()
        assert wait_until(
            lambda: window.worker is None
            and window.start_button.isEnabled()
            and not window.stop_button.isEnabled(),
            qapp=qapp,
        )
        assert worker.stop_calls >= 1
        assert wait_until(lambda: worker.isFinished(), qapp=qapp)
        assert len(FakeMessageBox.warnings) <= 1
    finally:
        if window.worker is not None:
            window.stop_listening()
        window.close()
        qapp.processEvents()
