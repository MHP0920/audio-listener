#!/usr/bin/env python3
"""Render the v2 reference screenshots offscreen (no display, no model).

    QT_QPA_PLATFORM=offscreen python3 scripts/capture_screenshot_v2.py \
        --output-dir docs/screenshots

Images: main_v2.png, progress_v2.png, settings_v2.png, virtual_card_v2.png.
The script only draws fake state; it does not start capture, download or call
any API.  The main shot carries sample data (labelled in the status bar); the
download/API/virtual-card shots reset transcript, matches and RTF so they
cannot imply a live session.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication

from audio_whisper import models
from audio_whisper.gui import MainWindow

# The reference images document the CPU recommendation on the user's class of
# laptop (small + int8).  Pin it so the same PNG is produced on a GPU build VM.
_SCREENSHOT_DEVICE = models.DeviceInfo(
    device="cpu",
    name="CPU",
    cpu_cores=8,
    ram_mb=16000,
    cuda_available=False,
    reason="documentation screenshot: CPU int8 recommendation",
)


class SilentAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


class NoopTranscriber:
    def transcribe(self, samples):
        return []


def save(window: MainWindow, destination: Path) -> Path:
    window.repaint()
    QApplication.processEvents()
    path = window.save_screenshot(destination)
    image = QImage(str(path))
    if image.isNull() or image.width() < 800 or image.height() < 600:
        raise SystemExit(f"bad screenshot: {path}")
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Directory for the PNG files (positional; default: docs/screenshots).",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir_option",
        default=None,
        help="Directory for the PNG files (option form; default: docs/screenshots).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    destination = (
        args.output_dir_option
        or args.output_dir
        or str(ROOT / "docs" / "screenshots")
    )
    output = Path(destination).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    models.detect_device = lambda: _SCREENSHOT_DEVICE
    window = MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda model, device, language: NoopTranscriber(),
    )
    window.resize(1240, 900)
    window.show()
    app.processEvents()

    # ---------------------------------------------------------- main window
    window.keyword_input.setPlainText("xin chào, khẩn cấp, đường phố")
    window.mute_button.setChecked(True)
    window.feed_transcript("Xin chào các bạn, đây là bản tin hôm nay.")
    window.feed_transcript("Tình huống khẩn cấp cần xử lý ngay.")
    window.feed_transcript("Đường phố trung tâm đông người qua lại.")
    window._on_rtf(0.42)
    window.model_status_label.setText(
        "small: Installed (offline-ready) — bundled: "
        "/usr/share/audio-whisper/models/small"
    )
    window.install_model_button.setText("Reinstall model")
    window.install_model_button.setEnabled(True)

    class DummyWorker:
        def stop(self):
            pass

        def wait(self, *args):
            return True

    # Make the reference image internally consistent: model loaded, device
    # opened, first chunk received, so "Listening..." is legitimate.
    window.worker = DummyWorker()
    window.state_machine.begin_loading(window.current_model())
    window.state_machine.device_opened()
    window.state_machine.first_chunk()
    window.statusBar().showMessage(
        "Sample data for documentation — Listening... — RTF 0.42"
    )
    window.tabs.setCurrentIndex(0)
    window.settings_tabs.setCurrentIndex(0)
    app.processEvents()
    paths = [save(window, output / "main_v2.png")]

    # ------------------------------------------------------ download progress
    window.worker = None
    window.state_machine.reset()
    # The download/API/virtual-card shots must not imply a live session:
    # reset the sample transcript, matches, statistics and RTF readout.
    window.clear_statistics()
    window.rtf_label.setText("RTF: — (start listening to measure)")
    window._refresh_model_status()
    window.state_machine.begin_download("small")
    # Mirror the real install flow: the button is disabled while downloading.
    window._refresh_model_status()
    window.state_machine.update_progress(256_901_120, 483_183_616)
    window.statusBar().showMessage("Downloading model small")
    app.processEvents()
    paths.append(save(window, output / "progress_v2.png"))

    # --------------------------------------------------------------- settings
    window.state_machine.reset()
    window.engine_mode_combo.setCurrentIndex(1)
    window.api_provider_combo.setCurrentIndex(0)
    window.groq_keys_input.setText("gsk_example_aaaaaaaa, gsk_example_bbbbbbbb")
    window.groq_model_combo.setCurrentText("whisper-large-v3-turbo")
    window.groq_usage_label.setText(
        "gsk_…aaaa: uses 12, ok 11, fail 1, ready | "
        "gsk_…bbbb: uses 8, ok 8, fail 0, cooldown 23s — HTTP 429"
    )
    window.settings_tabs.setCurrentIndex(0)
    window.statusBar().showMessage(
        "API mode — keys are masked and stored in the OS keyring or a 0600 file"
    )
    app.processEvents()
    paths.append(save(window, output / "settings_v2.png"))

    # ------------------------------------------------------- virtual card tab
    # The virtual card is independent of the engine: show it in Local mode so
    # the model/compute/offline rows render normally (the API shot above keeps
    # the API-only enabled state).
    window.engine_mode_combo.setCurrentIndex(0)
    window._refresh_model_status()
    window.model_status_label.setText(
        "small: Installed (offline-ready) — bundled: "
        "/usr/share/audio-whisper/models/small"
    )
    window.install_model_button.setText("Reinstall model")
    window.install_model_button.setEnabled(True)
    window.settings_tabs.setCurrentIndex(1)
    window.virtual_status_label.setText(
        "AudioWhisper_Virtual is ready. Select AudioWhisper_Virtual.monitor as "
        "the audio device and AudioWhisper_Virtual as Zoom/Meet's speaker."
    )
    window.virtual_guidance_label.setText(
        "Silent capture is the default: the virtual sink is not connected to "
        "your speakers, so meeting audio is transcribed without being played "
        "back. Monitor passthrough is optional and off by default."
    )
    window.create_virtual_button.setEnabled(False)
    window.remove_virtual_button.setEnabled(True)
    window.passthrough_checkbox.setEnabled(True)
    window.passthrough_checkbox.setChecked(False)
    window.statusBar().showMessage("Virtual sound card — silent capture")
    app.processEvents()
    paths.append(save(window, output / "virtual_card_v2.png"))

    for path in paths:
        image = QImage(str(path))
        print(
            f"{path} {image.width()}x{image.height()} "
            f"{path.stat().st_size} bytes"
        )
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
