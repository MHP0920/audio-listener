"""Mission E docs/GUI UI regression tests (offscreen Qt, tmp_path writes only).

Covers the GUI/docs fix increment: the Keyword matches Feedback column never
clips its Correct/Incorrect buttons at 1366x768 or 1920x1080, the
AliasReviewDialog has the 4 required columns / subtitle / >=720x420 size with
working approve+reject on a tmp FeedbackStore, and
``scripts/capture_doc_screenshots.py`` reproduces the three 1366x768 docs
screenshots into a caller-supplied output directory.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class SilentAlerter:
    """Same interface as Alerter but never rings, notifies or spawns threads."""

    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


def _chunk(index: int, seconds: float = 10.0):
    from audio_whisper.capture_pipeline import AudioChunk

    samples = np.zeros(int(16000 * seconds), dtype=np.float32)
    return AudioChunk(
        index,
        index * samples.size,
        (index + 1) * samples.size,
        samples,
        16000,
        captured_at=time.monotonic(),
    )


def _window(tmp_path, *, keywords: str):
    from audio_whisper.capture_pipeline import EvidenceRecorder
    from audio_whisper.gui import MainWindow
    from audio_whisper.runtime import MissionERuntime
    from audio_whisper.stats import StatsTracker

    stats = StatsTracker()
    runtime = MissionERuntime(
        keywords=keywords,
        threshold=0.80,
        feedback_path=tmp_path / "feedback.sqlite3",
        calibration_path=tmp_path / "missing_calibration.json",
        stats=stats,
    )
    window = MainWindow(
        alerter=SilentAlerter(),
        stats=stats,
        runtime=runtime,
    )
    # Any evidence buffer stays under tmp_path as well.
    window._evidence_recorder = EvidenceRecorder(tmp_path / "evidence")
    return window


def _feed(window, rows) -> None:
    from audio_whisper.capture_pipeline import RawTranscriptEntry

    window.keyword_input.setPlainText(rows["keywords"])
    window.show()
    for index, (text, source) in enumerate(rows["texts"]):
        chunk = _chunk(index)
        window.append_raw_entry(
            RawTranscriptEntry(
                chunk_id=index,
                start=index * 10.0,
                end=(index + 1) * 10.0,
                text=text,
                avg_logprob=-0.21,
                no_speech_prob=0.02,
                compression_ratio=1.10,
                segment_count=1,
                rms=0.07,
                post_filter_count=1,
            )
        )
        window._append_transcript(text)
        window._match_context = ""
        window.feed_transcript(text, chunk=chunk, source=source)


# (1) The Feedback column fits its Correct/Incorrect buttons at both target
# resolutions and the matches box shows >=4 whole rows.
def test_feedback_column_fits_buttons_and_four_rows(qapp, tmp_path):
    from PyQt6.QtWidgets import QHeaderView, QPushButton

    window = _window(
        tmp_path,
        keywords="Cao Minh Quốc Thái\nđường phố",
    )
    try:
        _feed(
            window,
            {
                "keywords": "Cao Minh Quốc Thái\nđường phố",
                "texts": (
                    ("Xin chào, ta có Cao Minh Quốc Thái", "loopback"),
                    ("Cao Minh Quốc Thái trả lời", "mic"),
                    ("đường chố đông người", "loopback"),
                    ("bên kia đường chố vắng", "mic"),
                    ("lại nghe Cao Minh Quốc Thái nhé", "loopback"),
                ),
            },
        )
        qapp.processEvents()
        table = window.matches_table
        assert table.rowCount() >= 4
        header = table.horizontalHeader()
        assert header.sectionResizeMode(10) == QHeaderView.ResizeMode.ResizeToContents
        assert header.sectionResizeMode(3) == QHeaderView.ResizeMode.Stretch
        assert header.minimumSectionSize() >= 60

        container = table.cellWidget(0, 10)
        assert container is not None
        buttons = container.findChildren(QPushButton)
        assert {b.text() for b in buttons} == {"Correct", "Incorrect"}
        widest = max(button.sizeHint().width() for button in buttons)
        incorrect = next(b for b in buttons if b.text() == "Incorrect")
        assert incorrect.minimumWidth() >= incorrect.sizeHint().width()

        for width, height in ((1366, 768), (1920, 1080)):
            window.setFixedSize(width, height)
            qapp.processEvents()
            # The Feedback section is at least as wide as its widest button,
            # so "Incorrect" is never elided to "ncorrec".
            assert header.sectionSize(10) >= widest, (
                width,
                header.sectionSize(10),
                widest,
            )
            # >=4 whole rows are visible in the table itself.
            assert table.height() >= header.height() + 4 * table.rowHeight(0), (
                width,
                table.height(),
                header.height() + 4 * table.rowHeight(0),
            )
        # The matches box reserves enough height for those rows.
        assert window.matches_box.minimumHeight() >= 220
    finally:
        window.close()
        qapp.processEvents()


# (2) AliasReviewDialog: subtitle, 4 columns incl. Status, >=720x420, buttons
# inside the frame, approve/reject work against a tmp FeedbackStore.
def test_alias_review_dialog_columns_size_and_actions(qapp, tmp_path):
    from PyQt6.QtCore import QSize
    from PyQt6.QtWidgets import QPushButton

    from audio_whisper.gui import AliasReviewDialog

    window = _window(tmp_path, keywords="đường phố")
    runtime = window.runtime
    try:
        window.show()
        window.keyword_input.setPlainText("đường phố")
        window._match_context = ""
        matches = window.feed_transcript(
            "đường chố đông người", chunk=_chunk(0), source="loopback"
        )
        assert matches
        row = window.matches_table.rowCount() - 1
        container = window.matches_table.cellWidget(row, 10)
        correct = next(
            b for b in container.findChildren(QPushButton) if b.text() == "Correct"
        )
        correct.click()
        qapp.processEvents()
        pending = runtime.pending_aliases()
        assert pending and pending[0]["alias"] == "đường chố"
        # A second pending alias without backing feedback rows.
        runtime.propose_alias("Cao Minh Quốc Thái", "quốc tài")

        dialog = AliasReviewDialog(runtime, None)
        dialog.show()
        qapp.processEvents()
        try:
            assert dialog.subtitle_label.text() == "Đang chờ duyệt: 2"
            assert dialog.table.columnCount() == 4
            headers = [
                dialog.table.horizontalHeaderItem(i).text() for i in range(4)
            ]
            assert headers == ["Keyword", "Alias", "Status", "Evidence count"]
            assert dialog.table.item(0, 2).text() == "Chờ duyệt"
            assert dialog.table.item(0, 3).text() == "1"
            assert dialog.table.item(1, 2).text() == "Chờ duyệt"
            assert dialog.table.item(1, 3).text() == "0"
            # >=720x420 and the buttons stay inside the dialog frame.
            assert dialog.minimumSize() == QSize(720, 420)
            assert dialog.size().width() >= 720
            assert dialog.size().height() >= 420
            assert dialog.info_label.wordWrap()
            for name in ("approve_button", "reject_button", "refresh_button"):
                button = getattr(dialog, name)
                center = button.mapTo(dialog, button.rect().center())
                assert dialog.rect().contains(center), name

            assert dialog.approve_selected() is True
            assert runtime.approved_aliases("đường phố") == ["đường chố"]
            remaining = runtime.pending_aliases()
            assert [item["alias"] for item in remaining] == ["quốc tài"]
            assert dialog.table.rowCount() == len(remaining)

            runtime.propose_alias("Cao Minh Quốc Thái", "quốc tài")
            dialog.refresh()
            qapp.processEvents()
            assert dialog.table.rowCount() == 1
            assert dialog.reject_selected() is True
            assert runtime.approved_aliases("Cao Minh Quốc Thái") == []
            assert runtime.pending_aliases() == []
            assert dialog.table.rowCount() == 0
        finally:
            dialog.close()
            qapp.processEvents()
    finally:
        window.close()
        qapp.processEvents()


# (3) The capture script runs headless with --output-dir into tmp_path only.
def test_capture_doc_screenshots_reproducible(qapp, tmp_path):
    pytest.importorskip("PyQt6")
    from PyQt6.QtGui import QImage

    script = ROOT / "scripts" / "capture_doc_screenshots.py"
    output_dir = tmp_path / "shots"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    command = [
        sys.executable,
        str(script),
        "--output-dir",
        str(output_dir),
    ]
    proc = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
        timeout=600,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    names = ("main_window.png", "matches_feedback.png", "alias_review.png")
    for name in names:
        path = output_dir / name
        assert path.is_file(), path
        size = path.stat().st_size
        assert 20_000 < size <= 200_000, (name, size)
        image = QImage(str(path))
        assert not image.isNull(), name
        assert (image.width(), image.height()) == (1366, 768), name

    # Re-running the script into a second directory succeeds as well (the
    # screenshots are regenerated from the same real widgets, not hand-taken;
    # the visible wall-clock timestamps legitimately differ between runs).
    second = tmp_path / "shots2"
    proc2 = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(second)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
        timeout=600,
    )
    assert proc2.returncode == 0, f"{proc2.stdout}\n{proc2.stderr}"
    for name in names:
        assert (second / name).is_file()
    # Nothing outside --output-dir (no evidence/home writes).
    assert set(p.name for p in output_dir.iterdir()) == set(names) | {
        "evidence",
        "raw-audio",
        "feedback.sqlite3",
    }


# (4) The committed docs-site screenshots stay real 1366x768 PNGs <=200 KB.
def test_committed_docs_site_images_are_1366x768():
    pytest.importorskip("PyQt6")
    from PyQt6.QtGui import QImage

    for name in ("main_window.png", "matches_feedback.png", "alias_review.png"):
        path = ROOT / "docs" / "site" / "img" / name
        assert path.is_file(), path
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert path.stat().st_size <= 200_000, (name, path.stat().st_size)
        image = QImage(str(path))
        assert not image.isNull(), name
        assert (image.width(), image.height()) == (1366, 768), (
            name,
            image.width(),
            image.height(),
        )
