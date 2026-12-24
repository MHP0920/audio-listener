"""v11 regression tests for the real-world Linux bugs (headless, fakes only).

Covers:

* backend selection strictly by ``sys.platform`` (Linux never imports/opens
  the WASAPI ``soundcard`` module; Windows never uses the Pulse backend);
* ``WasapiLoopbackCapture`` enters the soundcard recorder so the internal
  ``_pending_chunk`` exists before the first ``record()`` (no
  ``AttributeError: '_Recorder' object has no attribute '_pending_chunk'``);
* unknown/stale saved device ids fall back to the system default with a
  logged warning instead of failing;
* the GUI state machine always returns to idle (Start enabled, Stop
  disabled) after an error, after Stop, and after Stop with a blocked
  capture thread (join timeout, never hangs).

No real audio hardware is used; everything runs with ``QT_QPA_PLATFORM=
offscreen`` (set in ``tests/conftest.py``).  Tests never write tracked files.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import types

import numpy as np
import pytest

from audio_whisper import app as app_module
from audio_whisper import audio
from audio_whisper import audio_capture
from audio_whisper.audio_capture import AudioDevice, FakeCapture


# --------------------------------------------------------------------- fakes
class FakeAlerter:
    """No audio hardware, no notifications."""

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
    ) -> list:
        return []


class FakeParec(FakeCapture):
    """Stands in for ParecCapture; records the requested source."""

    instances: list["FakeParec"] = []

    def __init__(self, device=None, mic=False, sample_rate=16000, **kwargs):
        super().__init__([])
        self.device = device
        FakeParec.instances.append(self)


class FakeSoundDevice(FakeCapture):
    def __init__(self, device=None, mic=False, sample_rate=16000, **kwargs):
        super().__init__([])
        self.device = device


class FakeWasapi(FakeCapture):
    instances: list["FakeWasapi"] = []

    def __init__(self, device=None, mic=False, sample_rate=16000, frames=1600, **kwargs):
        super().__init__([])
        self.device = device
        FakeWasapi.instances.append(self)


class BlockingCapture(FakeCapture):
    """Capture whose read() blocks until released (stop-hang scenario)."""

    def __init__(self):
        super().__init__([])
        self.gate = threading.Event()
        self.read_calls = 0

    def read(self, frames=1600, timeout=2.0):
        self.read_calls += 1
        self.gate.wait(timeout=30)
        return np.zeros(max(1, int(frames)), dtype=np.float32)


class FailingCapture(FakeCapture):
    """Capture whose read() raises immediately."""

    def read(self, frames=1600, timeout=2.0):
        raise RuntimeError("Capture stream is closed")


class FakeSoundcardRecorder:
    """Mimics soundcard's _Recorder: ``_pending_chunk`` only set in __enter__."""

    def __init__(self):
        self._pending_chunk = None
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        self._pending_chunk = object()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        self._pending_chunk = None

    def record(self, numframes=1000):
        if self._pending_chunk is None:
            raise AttributeError(
                "'_Recorder' object has no attribute '_pending_chunk'"
            )
        return np.zeros((numframes, 1), dtype=np.float32)


def make_fake_soundcard(requested: list) -> types.SimpleNamespace:
    """A fake ``soundcard`` module recording get_microphone calls."""
    shared: dict = {"recorder": None}

    def recorder(**kwargs):
        shared["recorder"] = FakeSoundcardRecorder()
        return shared["recorder"]

    def get_microphone(name, include_loopback=True):
        requested.append(name)
        return types.SimpleNamespace(recorder=recorder)

    return types.SimpleNamespace(
        get_microphone=get_microphone,
        default_speaker=lambda: types.SimpleNamespace(name="Speakers (Realtek)"),
        default_microphone=lambda: types.SimpleNamespace(recorder=recorder),
    )


class ImportBlocker:
    """sys.meta_path finder that fails imports of the given module names."""

    def __init__(self, blocked: list[str], log: list[str]) -> None:
        self.blocked = set(blocked)
        self.log = log

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.blocked:
            self.log.append(fullname)
            raise ImportError(f"import of {fullname!r} is forbidden in this test")


@pytest.fixture()
def qapp():
    from PyQt6.QtWidgets import QApplication

    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def window(qapp, monkeypatch):
    """A MainWindow from the fixed app module with a patched error dialog."""
    dialogs: list[str] = []

    class FakeBox:
        @staticmethod
        def warning(parent, title, text):
            dialogs.append(str(text))

    monkeypatch.setattr(app_module, "QMessageBox", FakeBox)
    win = app_module.MainWindow(
        alerter=FakeAlerter(),
        transcriber_factory=lambda model, device, language: FakeTranscriber(),
    )
    win.show()
    qapp.processEvents()
    win.dialogs = dialogs  # type: ignore[attr-defined]
    yield win
    try:
        win.close()
    except Exception:
        pass
    qapp.processEvents()


def wait_until(predicate, timeout: float = 5.0, qapp=None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if qapp is not None:
            qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
        if qapp is not None:
            qapp.processEvents()
    return predicate()


# ------------------------------------------------------- backend by platform
def test_active_backend_selected_only_by_sys_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert audio.active_backend() == "pulse"
    monkeypatch.setattr(sys, "platform", "win32")
    assert audio.active_backend() == "wasapi"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert audio.active_backend() == "portaudio"


def test_linux_never_imports_soundcard(monkeypatch):
    blocked: list[str] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        sys, "meta_path", [ImportBlocker(["soundcard"], blocked)] + sys.meta_path
    )
    monkeypatch.setattr(
        audio.shutil, "which", lambda cmd: "/usr/bin/parec" if cmd == "parec" else None
    )
    FakeParec.instances.clear()
    monkeypatch.setattr(audio, "ParecCapture", FakeParec)
    monkeypatch.setattr(audio, "SoundDeviceCapture", FakeSoundDevice)
    monkeypatch.setattr(
        audio, "WasapiLoopbackCapture",
        lambda **kwargs: pytest.fail("WASAPI capture must not be used on linux"),
    )
    monkeypatch.setattr(audio, "list_devices", lambda include_microphones=False: [])
    capture = audio.create_capture(device=None)
    assert isinstance(capture, FakeParec)
    assert blocked == [], "soundcard must never be imported on linux"


def test_win32_never_uses_pulse_backend(monkeypatch):
    blocked: list[str] = []
    which_calls: list[str] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        sys, "meta_path", [ImportBlocker(["sounddevice"], blocked)] + sys.meta_path
    )
    monkeypatch.setattr(audio.shutil, "which", which_calls.append)
    monkeypatch.setattr(audio, "ParecCapture", FakeParec)
    monkeypatch.setattr(audio, "SoundDeviceCapture", FakeSoundDevice)
    FakeWasapi.instances.clear()
    monkeypatch.setattr(audio, "WasapiLoopbackCapture", FakeWasapi)
    monkeypatch.setattr(audio, "list_devices", lambda include_microphones=False: [])
    capture = audio.create_capture(device=None)
    assert isinstance(capture, FakeWasapi)
    assert blocked == [], "sounddevice must never be imported on win32"
    assert "parec" not in which_calls, "Pulse backend must not be probed on win32"


def test_device_dropdown_lists_only_active_backend_devices(monkeypatch):
    linux_devices = [
        AudioDevice(id="alsa_output.monitor", name="Monitor of Built-in", kind="loopback")
    ]
    windows_devices = [
        AudioDevice(id="Speakers (Realtek)", name="Speakers", kind="loopback")
    ]
    monkeypatch.setattr(audio_capture, "_linux_devices", lambda include_microphones: linux_devices)
    monkeypatch.setattr(audio_capture, "_windows_devices", lambda include_microphones: windows_devices)

    monkeypatch.setattr(sys, "platform", "linux")
    ids = [d.id for d in audio.list_devices(include_microphones=False)]
    assert "alsa_output.monitor" in ids
    assert "Speakers (Realtek)" not in ids

    monkeypatch.setattr(sys, "platform", "win32")
    ids = [d.id for d in audio.list_devices(include_microphones=False)]
    assert "Speakers (Realtek)" in ids
    assert "alsa_output.monitor" not in ids


# -------------------------------------------------------- recorder _init bug
def test_wasapi_capture_enters_recorder_no_pending_chunk_error(monkeypatch):
    requested: list = []
    fake_sc = make_fake_soundcard(requested)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)
    capture = audio.WasapiLoopbackCapture()
    data = capture.read(160)
    assert data.size == 160
    assert capture._recorder is not None
    assert capture._recorder.entered, "recorder must be __enter__-ed after creation"
    capture.close()
    assert capture._recorder is None
    assert capture._closed


def test_wasapi_capture_closes_recorder_and_survives_double_close(monkeypatch):
    requested: list = []
    fake_sc = make_fake_soundcard(requested)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)
    capture = audio.WasapiLoopbackCapture()
    recorder = capture._recorder
    capture.close()
    capture.close()
    assert recorder.exited
    with pytest.raises(RuntimeError):
        capture.read()


def test_wasapi_read_wraps_error_when_recorder_unentered(monkeypatch):
    # If __enter__ was never called (the pre-fix behaviour), soundcard raises
    # the user-reported AttributeError; our wrapper must surface a
    # RuntimeError naming WASAPI instead.
    requested: list = []
    fake_sc = make_fake_soundcard(requested)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)
    capture = audio.WasapiLoopbackCapture()
    capture._recorder._pending_chunk = None  # force the broken state
    with pytest.raises(RuntimeError, match="WASAPI read failed"):
        capture.read()


# --------------------------------------------------- unknown device fallback
def test_resolve_device_unknown_id_falls_back_to_default(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        audio, "list_devices",
        lambda include_microphones=False: [
            AudioDevice(id=None, name="System default loopback", is_default=True),
            AudioDevice(id="alsa_output.monitor", name="Monitor", kind="loopback"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="audio_whisper.audio"):
        resolved = audio.resolve_device("Headphones (SOUNDPEATS Air5 Pro)")
    assert resolved is None
    assert any(
        "Headphones (SOUNDPEATS Air5 Pro)" in record.getMessage()
        and "system default" in record.getMessage()
        for record in caplog.records
    )
    assert audio.resolve_device("alsa_output.monitor") == "alsa_output.monitor"
    assert audio.resolve_device(None) is None


def test_create_capture_unknown_linux_device_opens_default(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        audio.shutil, "which", lambda cmd: "/usr/bin/parec" if cmd == "parec" else None
    )
    monkeypatch.setattr(audio, "ParecCapture", FakeParec)
    FakeParec.instances.clear()
    monkeypatch.setattr(
        audio, "list_devices",
        lambda include_microphones=False: [
            AudioDevice(id=None, name="System default loopback", is_default=True),
            AudioDevice(id="alsa_output.monitor", name="Monitor", kind="loopback"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="audio_whisper.audio"):
        capture = audio.create_capture(
            device="Headphones (SOUNDPEATS Air5 Pro)"
        )
    assert isinstance(capture, FakeParec)
    assert FakeParec.instances[-1].device is None, (
        "stale id must fall back to the system default, not fail"
    )
    assert any("Headphones" in r.getMessage() for r in caplog.records)


def test_create_capture_win32_stale_device_uses_default_speaker(monkeypatch, caplog):
    requested: list = []
    fake_sc = make_fake_soundcard(requested)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        audio, "list_devices",
        lambda include_microphones=False: [
            AudioDevice(id=None, name="System default loopback", is_default=True),
            AudioDevice(id="Speakers (Realtek)", name="Speakers", kind="loopback"),
        ],
    )
    with caplog.at_level(logging.WARNING, logger="audio_whisper.audio"):
        capture = audio.create_capture(
            device="Headphones (SOUNDPEATS Air5 Pro)"
        )
    assert isinstance(capture, audio.WasapiLoopbackCapture)
    assert requested == ["Speakers (Realtek)"], (
        "the stale id must never be passed to soundcard"
    )
    assert any("Headphones" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------- worker error signal
def test_worker_emits_error_on_open_failure():
    statuses: list[str] = []
    errors: list[str] = []

    def boom():
        raise RuntimeError("Could not open PulseAudio/PipeWire capture")

    worker = app_module.ListeningWorker(FakeTranscriber(), boom)
    worker.status_changed.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.run()  # direct call: deterministic, no threading races
    assert errors == ["Could not open PulseAudio/PipeWire capture"]
    assert "Listening…" not in statuses, "must never claim listening when open failed"
    assert statuses == ["Starting capture…"], "no Stopped status after an error"


def test_worker_emits_error_even_when_stop_requested():
    statuses: list[str] = []
    errors: list[str] = []
    worker = app_module.ListeningWorker(
        FakeTranscriber(), lambda: (_ for _ in ()).throw(RuntimeError("device gone"))
    )
    worker.stop()  # Stop pressed before/while the capture fails
    worker.status_changed.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == ["device gone"], "errors must not be swallowed after Stop"
    assert statuses == ["Starting capture…"]


def test_worker_shows_listening_after_open():
    statuses: list[str] = []
    errors: list[str] = []
    capture = FakeCapture([])
    worker = app_module.ListeningWorker(FakeTranscriber(), lambda: capture)
    worker.stop()  # the device opened fine; end the loop immediately
    worker.status_changed.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.run()
    assert errors == []
    assert "Listening…" in statuses
    assert statuses[-1] == "Stopped"


# ----------------------------------------------------- GUI state machine
def test_start_error_returns_ui_to_idle(qapp, window, monkeypatch):
    def boom(**kwargs):
        raise RuntimeError(
            "Could not open PulseAudio/PipeWire capture: no such device"
        )

    monkeypatch.setattr(audio, "create_capture", boom)
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    assert wait_until(
        lambda: window.worker is None
        and window.start_button.isEnabled()
        and not window.stop_button.isEnabled(),
        qapp=qapp,
    )
    status = window.statusBar().currentMessage()
    assert "Could not open" in status
    assert "[ERROR] Could not open" in window.transcript_view.toPlainText()
    assert window.dialogs and "Could not open" in window.dialogs[-1]
    assert window._last_error and "Could not open" in window._last_error


def test_start_without_keywords_leaves_idle(qapp, window):
    assert window.start_button.isEnabled()
    window.start_listening()
    qapp.processEvents()
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()


def test_start_then_stop_returns_ui_to_idle(qapp, window, monkeypatch):
    monkeypatch.setattr(
        audio, "create_capture", lambda **kwargs: FakeCapture([])
    )
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    assert wait_until(
        lambda: window.worker is not None
        and window.worker.isRunning()
        and not window.start_button.isEnabled()
        and window.stop_button.isEnabled(),
        qapp=qapp,
    )
    assert window.statusBar().currentMessage() in {"Starting capture…", "Listening…"}
    window.stop_listening()
    assert wait_until(
        lambda: window.worker is None
        and window.start_button.isEnabled()
        and not window.stop_button.isEnabled(),
        qapp=qapp,
    )
    assert window.statusBar().currentMessage() == "Stopped"
    # Restarting must be possible after a stop.
    window.start_listening()
    qapp.processEvents()
    assert not window.start_button.isEnabled() and window.stop_button.isEnabled()
    window.stop_listening()
    assert wait_until(lambda: window.worker is None, qapp=qapp)


def test_stop_with_blocked_capture_thread_never_hangs(qapp, window, monkeypatch):
    blocking = BlockingCapture()
    monkeypatch.setattr(audio, "create_capture", lambda **kwargs: blocking)
    window.stop_join_timeout_ms = 250  # keep the test fast; same code path
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    assert wait_until(lambda: blocking.read_calls >= 1, qapp=qapp)
    worker = window.worker
    assert worker is not None

    started = time.monotonic()
    window.stop_listening()  # join timeout must bound this call
    elapsed = time.monotonic() - started
    assert elapsed < 5.0, "Stop must not hang on a blocked capture thread"
    assert window.worker is None
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.statusBar().currentMessage() == "Stopped"

    # Release the blocked thread; the disconnected worker must leave the UI
    # idle and stable.
    blocking.gate.set()
    assert wait_until(lambda: worker.isFinished(), qapp=qapp)
    qapp.processEvents()
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.worker is None


def test_stop_with_failing_capture_thread_returns_to_idle(qapp, window, monkeypatch):
    monkeypatch.setattr(audio, "create_capture", lambda **kwargs: FailingCapture())
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    assert wait_until(
        lambda: window.worker is None
        and window.start_button.isEnabled()
        and not window.stop_button.isEnabled(),
        qapp=qapp,
    )
    assert "[ERROR]" in window.transcript_view.toPlainText()
    assert window.dialogs, "error dialog must have been shown"


def test_gui_device_combo_lists_active_backend_devices(qapp, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        audio_capture,
        "_windows_devices",
        lambda include_microphones: [
            AudioDevice(id="Speakers (Realtek)", name="Speakers", kind="loopback")
        ],
    )
    win = app_module.MainWindow(
        alerter=FakeAlerter(),
        transcriber_factory=lambda model, device, language: FakeTranscriber(),
    )
    try:
        ids = [win.device_combo.itemData(i) for i in range(win.device_combo.count())]
        assert "Speakers (Realtek)" in ids
        assert set(ids) <= {None, "Speakers (Realtek)"}
        assert win.device_combo.currentData() is None  # default selected
    finally:
        win.close()
        qapp.processEvents()


def test_gui_start_with_stale_saved_device_does_not_fail(qapp, window, monkeypatch):
    """A stale combo id resolves to the default; Start shows Listening…."""
    capture = FakeCapture([np.zeros(1600, dtype=np.float32)])
    requested: dict = {}

    def fake_create(**kwargs):
        requested.update(kwargs)
        return capture

    monkeypatch.setattr(audio, "create_capture", fake_create)
    # Simulate a stale Windows id surviving in the combo data.
    window.device_combo.addItem(
        "Loopback: Headphones (SOUNDPEATS Air5 Pro)",
        "Headphones (SOUNDPEATS Air5 Pro)",
    )
    window.device_combo.setCurrentIndex(window.device_combo.count() - 1)
    monkeypatch.setattr(audio, "list_devices", lambda include_microphones=False: [])
    window.keyword_input.setPlainText("xin chào")
    window.start_listening()
    assert wait_until(
        lambda: window.worker is not None and window.worker.isRunning(),
        qapp=qapp,
    )
    assert requested.get("device") is None, "stale id must resolve to the default"
    assert window.statusBar().currentMessage() in {"Starting capture…", "Listening…"}
    window.stop_listening()
    assert wait_until(lambda: window.worker is None, qapp=qapp)
    assert window.start_button.isEnabled() and not window.stop_button.isEnabled()
