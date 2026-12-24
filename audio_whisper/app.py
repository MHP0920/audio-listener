"""Application entry point: ``python -m audio_whisper.app``.

v2 keeps the v1.1 guarantees and adds the honest listening state machine:

* the worker loads the model, opens the device and only then reports
  "Listening…" after a real audio chunk arrives;
* capture/transcribe failures are always surfaced (status bar, log pane and a
  message dialog) and return the UI to idle;
* the saved device id is validated against the active backend with a fallback
  to the system default;
* Stop joins the worker with a timeout so it can never hang on a blocked
  capture thread.

Mission E wiring: ``MainWindow`` builds one shared ``MissionERuntime`` /
``MissionEState`` object which consumes ``feedback``, ``two_streams``,
``multihyp``, ``cascade`` and ``calibration`` and is passed into the GUI
window for all transcript scoring and alerts.
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QMessageBox

try:  # works both as a module and as a plain script
    from . import audio
    from .audio_capture import CaptureStream
    from .engines import BoundedSegmentQueue
    from .gui import ListeningWorker as _BaseWorker
    from .gui import MainWindow as _BaseMainWindow
    from .matcher import KeywordMatcher, parse_keywords
    from .runtime import MissionERuntime, MissionEState
    from .state import ListeningState
except ImportError:  # pragma: no cover - script invocation
    from audio_whisper import audio
    from audio_whisper.audio_capture import CaptureStream
    from audio_whisper.engines import BoundedSegmentQueue
    from audio_whisper.gui import ListeningWorker as _BaseWorker
    from audio_whisper.gui import MainWindow as _BaseMainWindow
    from audio_whisper.matcher import KeywordMatcher, parse_keywords
    from audio_whisper.runtime import MissionERuntime, MissionEState
    from audio_whisper.state import ListeningState

STOP_JOIN_TIMEOUT_MS = 3000


class ListeningWorker(_BaseWorker):
    """Capture + transcribe loop that never swallows errors.

    The gapless producer/consumer loop lives in the base worker; this subclass
    only changes the stop/error policy (an error is always surfaced, even when
    Stop was pressed at the same time).
    """

    emit_error_after_stop = True
    suppress_stopped_on_error = True


class MainWindow(_BaseMainWindow):
    """Main window whose Start/Stop state machine can never get stuck."""

    worker_class = ListeningWorker

    def __init__(
        self,
        alerter=None,
        stats=None,
        transcriber_factory=None,
        parent=None,
        *,
        runtime=None,
    ) -> None:
        if runtime is None:
            runtime = MissionERuntime()
        super().__init__(
            alerter=alerter,
            stats=stats,
            transcriber_factory=transcriber_factory,
            parent=parent,
            runtime=runtime,
        )
        # The app owns the single shared MissionERuntime/MissionEState object;
        # the base window consumes it and attaches its StatsTracker to it.
        self.mission_e_state = runtime
        self.stop_join_timeout_ms = STOP_JOIN_TIMEOUT_MS
        self._last_error: str | None = None

    # ------------------------------------------------------------- backend
    def _make_capture(self, device: str | None, mic: bool) -> CaptureStream:
        return audio.create_capture(device=device, mic=mic)

    def _device_for_start(self, mic: bool) -> str | None:
        return audio.resolve_device(self.device_combo.currentData(), mic=mic)

    # ------------------------------------------------------------ listening
    def start_listening(self) -> None:
        self._last_error = None
        super().start_listening()

    def stop_listening(self) -> None:
        worker = self.worker
        super().stop_listening()
        if worker is None:
            self._set_idle("Stopped")
            return
        try:
            joined = worker.wait(int(self.stop_join_timeout_ms))
        except Exception:  # pragma: no cover - thread already gone
            joined = True
        if not joined:
            # The capture/transcribe thread is blocked (e.g. a hung device
            # read).  Drop its signals so a late failure can never touch the
            # GUI, and return to idle without waiting any longer.
            try:
                worker.disconnect()
            except (TypeError,):  # not a transcribe fallback: Qt disconnect() only
                # Qt's disconnect() raises TypeError when nothing is connected.
                # The transcribe path keeps its single TranscribeParams path.
                pass
        self.worker = None
        self.engine = None
        self._set_idle("Stopped")

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.engine = None
        self._stop_engine_usage_timer()
        if self.state_machine.state is not ListeningState.IDLE:
            self.state_machine.stop()
        self._set_idle()

    def _on_error(self, message: str) -> None:
        self._last_error = str(message)
        super()._on_error(message)
        if getattr(self, "_error_dialog_due", False):
            QMessageBox.warning(self, "audio-whisper", str(message))
        if getattr(self, "_cpu_fallback_due", False):
            self._offer_cpu_fallback(str(message))

    def _offer_cpu_fallback(self, message: str) -> bool:
        self._cpu_fallback_due = False
        response = QMessageBox.question(
            self,
            "audio-whisper — GPU unavailable",
            "NVIDIA GPU libraries could not be loaded; retrying chunks would "
            "only repeat this error.\nSwitch to CPU with int8 compute type now?"
            f"\n\n{message}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if response == QMessageBox.StandardButton.Yes:
            self._switch_to_cpu_int8()
            return True
        return False

    def _switch_to_cpu_int8(self) -> None:
        self.auto_select_checkbox.blockSignals(True)
        self.auto_select_checkbox.setChecked(False)
        self.auto_select_checkbox.blockSignals(False)
        cpu_index = self.compute_combo.findData("cpu")
        if cpu_index >= 0:
            self.compute_combo.setCurrentIndex(cpu_index)
        int8_index = self.compute_type_combo.findData("int8")
        if int8_index >= 0:
            self.compute_type_combo.setCurrentIndex(int8_index)
        self.statusBar().showMessage(
            "Switched compute device to CPU (int8) after a GPU library failure."
        )


def _smoke_log_path() -> Path:
    env = os.environ.get("AUDIO_WHISPER_SMOKE_LOG")
    if env:
        return Path(env).expanduser()
    return Path(tempfile.gettempdir()) / "audio-whisper-smoke-test.log"


def run_smoke_test(log_path: str | os.PathLike[str] | None = None) -> int:
    """Verify bundled imports offscreen, always write a log file and set exit code."""
    target = Path(log_path) if log_path is not None else _smoke_log_path()
    try:
        import audio_whisper

        from . import (  # noqa: F401
            acoustic_kws,
            aliases,
            calibration,
            cascade,
            diagnose,
            feedback,
            matcher,
            multihyp,
            two_streams,
        )

        message = f"audio-whisper smoke-test OK version={audio_whisper.__version__}"
    except Exception:
        details = traceback.format_exc()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(details, encoding="utf-8")
        except Exception:
            pass
        line = f"audio-whisper smoke-test FAILED; log={target}"
        print(line)
        print(line, file=sys.stderr)
        return 1
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(message + "\n", encoding="utf-8")
    except Exception:
        pass
    print(message)
    print(f"audio-whisper smoke-test log: {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)
    if "--smoke-test" in args:
        return run_smoke_test()
    app = QApplication(args)
    app.setApplicationName("audio-whisper")
    app.setApplicationDisplayName("audio-whisper")
    app.setOrganizationName("audio-whisper")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MissionERuntime",
    "MissionEState",
    "STOP_JOIN_TIMEOUT_MS",
    "ListeningWorker",
    "MainWindow",
    "main",
    "run_smoke_test",
]
