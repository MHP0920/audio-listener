"""Regenerate ``docs/screenshots/main_v11.png`` offscreen (no display needed).

Renders the fixed v11 GUI in its post-error state:

* the capture error is visible in the status bar and the log pane
  (``[ERROR] …``), with a message dialog suppressed for headless runs;
* the state machine has returned to idle: **Start listening** enabled,
  **Stop listening** disabled — the exact state that used to get stuck.

Usage (headless safe, ``QT_QPA_PLATFORM`` defaults to ``offscreen``):

    QT_QPA_PLATFORM=offscreen python scripts/capture_screenshot_v11.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from audio_whisper import app as app_module  # noqa: E402

TARGET = PROJECT_ROOT / "docs" / "screenshots" / "main_v11.png"

ERROR_MESSAGE = (
    "Could not open PulseAudio/PipeWire capture: saved device id "
    "'Headphones (SOUNDPEATS Air5 Pro)' is not available for backend 'pulse' "
    "— falling back to the system default"
)


class _FakeTranscriber:
    def transcribe(self, samples):
        return []


class _SilentMessageBox:
    """Headless replacement for QMessageBox.warning (records the message)."""

    calls: list[str] = []

    @staticmethod
    def warning(parent, title, text) -> None:
        _SilentMessageBox.calls.append(str(text))


def main() -> int:
    qt_app = QApplication(sys.argv)
    app_module.QMessageBox = _SilentMessageBox  # headless: never block on a dialog

    window = app_module.MainWindow(
        transcriber_factory=lambda model, device, language: _FakeTranscriber()
    )
    window.keyword_input.setPlainText("xin chào, khẩn cấp\nđường phố")
    window.show()
    qt_app.processEvents()

    # Realistic Linux failure the user reported: a stale Windows WASAPI device
    # id is reported, falls back to the system default, and the UI returns to
    # idle with the error visible in the status bar and log pane.
    window._on_error(ERROR_MESSAGE)
    qt_app.processEvents()

    assert window.start_button.isEnabled(), "Start must be enabled again after an error"
    assert not window.stop_button.isEnabled(), "Stop must be disabled after an error"
    assert "[ERROR]" in window.transcript_view.toPlainText()

    window.resize(1220, 820)
    qt_app.processEvents()
    saved = window.save_screenshot(TARGET)
    print(f"saved {saved}")
    window.close()
    qt_app.processEvents()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
