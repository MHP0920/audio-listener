"""Offscreen GUI tests: defaults, fake detections, charts and PNG rendering."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication, QLabel

from audio_whisper.alerter import Alerter
from audio_whisper.audio_capture import DEFAULT_DEVICE_LABEL
from audio_whisper import gui, models
from audio_whisper.gui import MainWindow

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _screenshot_dir(tmp_path: Path) -> Path:
    """Return a writable directory for test screenshots.

    Tests must never modify tracked files. Set ``AUDIO_WHISPER_SCREENSHOT_DIR``
    to opt in to writing elsewhere (e.g. ``docs/screenshots`` to regenerate the
    committed images); otherwise a subdirectory of pytest's temporary directory
    is used.
    """
    override = os.environ.get("AUDIO_WHISPER_SCREENSHOT_DIR")
    return Path(override).expanduser() if override else tmp_path / "screenshots"


class FakePlayer:
    def __init__(self) -> None:
        self.plays: list[str] = []

    def play(self, path) -> None:
        self.plays.append(str(path))

    def stop(self) -> None:
        pass


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture()
def window(app):
    player = FakePlayer()
    notifications: list[tuple[str, str]] = []
    alerter = Alerter(
        player=player,
        notifier=lambda title, message: notifications.append((title, message)),
        ring_interval=0.0,
    )
    window = MainWindow(alerter=alerter)
    window.show()
    app.processEvents()
    window.fake_player = player  # type: ignore[attr-defined]
    window.notifications = notifications  # type: ignore[attr-defined]
    yield window
    window.close()
    app.processEvents()


def _assert_non_blank_png(path: Path) -> None:
    assert path.is_file()
    assert path.stat().st_size > 5000
    image = QImage(str(path))
    assert not image.isNull()
    assert image.width() > 800 and image.height() > 600
    colors = set()
    for x in range(0, image.width(), 13):
        for y in range(0, image.height(), 13):
            colors.add(image.pixel(x, y))
    assert len(colors) > 8, f"screenshot looks blank ({len(colors)} colors)"


def test_gui_defaults(window):
    assert window.keyword_input is not None
    assert window.device_combo.count() >= 1
    assert window.device_combo.itemText(0).startswith(DEFAULT_DEVICE_LABEL)
    assert window.device_combo.currentIndex() == 0

    assert window.mic_checkbox.isChecked() is False
    selection = models.select_default_model()
    assert models.get_spec(window.current_model()).name == selection.model
    assert window.compute_combo.currentData() == selection.device
    assert window.language_input.text() == "vi"
    assert window.threshold_spin.value() == 80
    assert window.threshold_slider.value() == 80
    assert window.tabs.count() == 2
    assert window.charts_canvas is not None
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.mute_button.isCheckable()


def test_microphone_toggle_refreshes_default_label(window):
    window.mic_checkbox.setChecked(True)
    assert window.device_combo.itemText(0).startswith("System default microphone")
    window.mic_checkbox.setChecked(False)
    assert window.device_combo.itemText(0).startswith(DEFAULT_DEVICE_LABEL)


def test_charts_tab_falls_back_without_matplotlib(app, monkeypatch):
    """matplotlib is optional; the GUI must still construct and explain it."""
    monkeypatch.setattr(gui, "_MATPLOTLIB_AVAILABLE", False)
    window = MainWindow()
    window.show()
    app.processEvents()
    try:
        assert window.figure is None
        assert isinstance(window.charts_canvas, QLabel)
        assert "matplotlib" in window.charts_canvas.text().casefold()
        window._refresh_charts()  # must be a no-op, not an exception
    finally:
        window.close()
        app.processEvents()


def test_feed_transcript_matches_stats_charts_and_screenshot(window, app, tmp_path):
    window.keyword_input.setPlainText("xin chào, khẩn cấp\nđường phố")
    # Mute through the GUI button so no real/async bell is started in tests.
    window.mute_button.setChecked(True)
    assert window.alerter.muted is True

    first = window.feed_transcript("Xin chào các bạn, đây là bản tin hôm nay.")
    assert len(first) == 1
    assert first[0].keyword == "xin chào"
    assert first[0].similarity == pytest.approx(1.0)

    second = window.feed_transcript("Tình huống khẩn cấpp cần xử lý ngay.")
    assert len(second) == 1
    assert second[0].keyword == "khẩn cấp"
    assert second[0].similarity > 0.80

    third = window.feed_transcript("Đường phố trung tâm đông người.")
    assert len(third) == 1
    assert third[0].keyword == "đường phố"

    app.processEvents()
    assert window.matches_table.rowCount() == 3
    assert len(window.stats) == 3
    assert window.stats.overall_counts() == {
        "xin chào": 1,
        "khẩn cấp": 1,
        "đường phố": 1,
    }
    assert "Xin chào các bạn" in window.transcript_view.toPlainText()
    assert "3 detections" in window.summary_label.text()
    assert window.fake_player.plays == []  # muted
    assert window.notifications == []  # muted

    # Export through the same method the button calls (path bypasses dialog).
    csv_path = window.export_csv(tmp_path / "gui-export.csv")
    assert csv_path is not None and csv_path.is_file()
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "timestamp,keyword,similarity,text,session"

    # Main tab screenshot (rendered to scratch, not the tracked docs copy).
    shots = _screenshot_dir(tmp_path)
    window.tabs.setCurrentIndex(0)
    window._refresh_charts()
    app.processEvents()
    main_png = window.save_screenshot(shots / "main.png")
    _assert_non_blank_png(main_png)

    # Charts tab screenshot.
    window.tabs.setCurrentIndex(1)
    window._refresh_charts()
    app.processEvents()
    charts_png = window.save_screenshot(shots / "charts.png")
    _assert_non_blank_png(charts_png)

    # Unmuting through the same button allows alerts again.
    window.mute_button.setChecked(False)
    assert window.alerter.muted is False


def test_empty_feed_does_nothing(window):
    assert window.feed_transcript("   ") == []
    assert window.matches_table.rowCount() == 0
    assert len(window.stats) == 0
