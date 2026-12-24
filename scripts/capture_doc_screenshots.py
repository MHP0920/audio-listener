#!/usr/bin/env python3
"""Capture the Vietnamese docs screenshots reproducibly, offscreen.

Usage::

    QT_QPA_PLATFORM=offscreen python3 scripts/capture_doc_screenshots.py \
        --output-dir /path/to/output

Builds the real ``MainWindow`` and the real ``AliasReviewDialog`` (no model
load, no network, no keys, no webhooks; silent alerter and stub transcriber),
feeds four real match rows through ``MainWindow.feed_transcript`` and writes:

- ``main_window.png``       — whole window at 1366x768
- ``matches_feedback.png``  — whole window with the matches pane expanded so
                              the Correct/Incorrect feedback column is visible
- ``alias_review.png``      — the alias review dialog composited on a
                              1366x768 canvas

The confirm-level ('xác nhận') rows shown are full-phrase matches or small
mishearings; no loose partial-span match is presented as a confirm example.
The script exits non-zero if any PNG is missing, blank, the wrong size or
larger than 200 KB, or if the invariants above do not hold. It writes only
under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from audio_whisper import gui  # noqa: E402
from audio_whisper.capture_pipeline import (  # noqa: E402
    AudioChunk,
    EvidenceRecorder,
    RawTranscriptEntry,
)
from audio_whisper.matcher import normalize  # noqa: E402
from audio_whisper.runtime import MissionERuntime  # noqa: E402
from audio_whisper.stats import StatsTracker  # noqa: E402

SIZE = (1366, 768)
MAX_PNG_BYTES = 200_000
SAMPLE_RATE = 16000
CHUNK_SECONDS = 10

KEYWORD_BOX = (
    "Cao Minh Quốc Thái | partial=0\n"
    "Nguyễn Văn An | partial=0\n"
    "thiếu vắng bóng em | partial=0\n"
    "đường phố"
)

# (transcript, source).  Confirm rows are the full name / small mishearings;
# 'đường chố' demonstrates a small mishearing whose Correct feedback proposes
# an alias for the review dialog.
ROWS = (
    ("Xin chào cả nhà, hôm nay chúng ta có Cao Minh Quốc Thái", "loopback"),
    ("Nghe rõ lắm: Nguyễn Wan An vừa phát biểu xong", "mic"),
    ("Nghe thấy thiêu văng bóng em nơi cửa phố", "mic"),
    ("Bên ngoài đường chố đông người qua lại", "loopback"),
)

PNG_NAMES = ("main_window.png", "matches_feedback.png", "alias_review.png")


class SilentAlerter:
    """No-op alerter so screenshots never play a bell or notify."""

    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


class StubTranscriber:
    """Never loads a model; only satisfies the MainWindow constructor."""

    def transcribe(
        self,
        samples,
        params=None,
        *,
        language=None,
        prompt=None,
        merge_previous=False,
    ):
        return []


def _chunk(index: int) -> AudioChunk:
    samples = np.zeros(SAMPLE_RATE * CHUNK_SECONDS, dtype=np.float32)
    return AudioChunk(
        index,
        index * SAMPLE_RATE * CHUNK_SECONDS,
        (index + 1) * SAMPLE_RATE * CHUNK_SECONDS,
        samples,
        SAMPLE_RATE,
        captured_at=time.monotonic(),
    )


def _raw_entry(index: int, text: str) -> RawTranscriptEntry:
    return RawTranscriptEntry(
        chunk_id=index,
        start=index * float(CHUNK_SECONDS),
        end=(index + 1) * float(CHUNK_SECONDS),
        text=text,
        avg_logprob=-0.21,
        no_speech_prob=0.02,
        compression_ratio=1.10,
        segment_count=1,
        rms=0.07,
        post_filter_count=1,
    )


# Keep the QApplication alive for the whole process: if it is only a local in
# _build_window, it is garbage-collected on return and takes the MainWindow
# (and other top-level widgets) with it.
_APP = None


def _build_window(output_dir: Path) -> gui.MainWindow:
    global _APP
    app = QApplication.instance() or QApplication([])
    _APP = app
    app.setApplicationName("audio-whisper")

    runtime = MissionERuntime(
        keywords=KEYWORD_BOX,
        threshold=0.80,
        feedback_path=output_dir / "feedback.sqlite3",
        calibration_path=output_dir / "missing_calibration.json",
        stats=StatsTracker(),
    )
    window = gui.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *args, **kwargs: StubTranscriber(),
        runtime=runtime,
    )
    # Write the evidence clips under --output-dir (never the user's home).
    window._evidence_recorder = EvidenceRecorder(output_dir / "evidence")
    window.set_raw_audio_directory(output_dir / "raw-audio")
    window.keyword_input.setPlainText(KEYWORD_BOX)
    return window


def _feed_rows(window: gui.MainWindow) -> None:
    window.setFixedSize(*SIZE)
    window.show()
    QApplication.processEvents()
    for index, (text, source) in enumerate(ROWS):
        chunk = _chunk(index)
        window._on_raw_chunk(chunk)
        window.append_raw_entry(_raw_entry(index, text))
        window._append_transcript(text)
        window._match_context = ""
        window.feed_transcript(text, chunk=chunk, source=source)
    QApplication.processEvents()


def _check_match_rows(window: gui.MainWindow) -> None:
    table = window.matches_table
    assert table.rowCount() >= 4, f"expected >=4 match rows, got {table.rowCount()}"
    seen_sources: set[str] = set()
    for row in range(table.rowCount()):
        evidence = table.item(row, 5)
        level = table.item(row, 7)
        sources = table.item(row, 8)
        source = table.item(row, 9)
        assert evidence is not None and evidence.text(), f"row {row}: empty Evidence"
        assert level is not None and level.text() in (
            "xác nhận",
            "có thể",
            "bỏ qua",
        ), f"row {row}: bad Level {level.text() if level else None!r}"
        assert sources is not None and sources.text(), f"row {row}: empty Sources"
        assert source is not None and source.text() in (
            "loopback",
            "mic",
        ), f"row {row}: bad Source {source.text() if source else None!r}"
        seen_sources.add(source.text())
        # Defect 3 guard: never present a loose partial-span match as a
        # confirm-level example.  A confirm row must cover the whole keyword
        # phrase (same syllable count), i.e. a full name or small mishearing.
        if level.text() == "xác nhận":
            matched = table.item(row, 4)
            keyword = table.item(row, 1)
            assert matched is not None and keyword is not None
            matched_words = normalize(matched.text()).split()
            keyword_words = normalize(keyword.text()).split()
            assert len(matched_words) == len(keyword_words), (
                f"row {row}: confirm-level matched span {matched.text()!r} is a "
                f"partial span of {keyword.text()!r}"
            )
    assert seen_sources == {"loopback", "mic"}, seen_sources
    # Transcript / raw transcript panes show the same texts as the rows.
    transcript = window.transcript_view.toPlainText()
    raw = window.raw_log_view.toPlainText()
    for text, _source in ROWS:
        assert text in transcript, f"transcript pane missing {text!r}"
        assert text in raw, f"raw pane missing {text!r}"


def _save_window_shot(window: gui.MainWindow, path: Path) -> None:
    window.save_screenshot(path)


def _save_dialog_shot(dialog, path: Path) -> None:
    dialog.show()
    dialog.resize(860, 560)
    QApplication.processEvents()
    pixmap = dialog.grab()
    canvas = QImage(SIZE[0], SIZE[1], QImage.Format.Format_RGB32)
    canvas.fill(QColor("white"))
    painter = QPainter(canvas)
    x = max(0, (SIZE[0] - pixmap.width()) // 2)
    y = max(0, (SIZE[1] - pixmap.height()) // 2)
    painter.drawPixmap(x, y, pixmap)
    painter.end()
    if not canvas.save(str(path), "PNG"):
        raise RuntimeError(f"Could not save screenshot to {path}")


def capture(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    window = _build_window(output_dir)
    produced: list[Path] = []
    try:
        _feed_rows(window)
        _check_match_rows(window)

        # Real Correct-feedback path on the small-mishearing rows: proposes
        # two candidate aliases for the review dialog screenshot.
        window._on_row_feedback(1, True)
        window._on_row_feedback(3, True)
        QApplication.processEvents()

        main_path = output_dir / "main_window.png"
        _save_window_shot(window, main_path)
        produced.append(main_path)

        # Expand the matches pane so the Feedback column is fully visible:
        # the three panes are height-pinned by their minimums inside the
        # splitter, so the raw transcript pane is hidden for this shot.
        window.raw_box.hide()
        window.live_splitter.setSizes([90, 340])
        QApplication.processEvents()
        matches_path = output_dir / "matches_feedback.png"
        _save_window_shot(window, matches_path)
        produced.append(matches_path)

        dialog = window._show_alias_review()
        assert isinstance(dialog, gui.AliasReviewDialog)
        pending = dialog.pending
        assert pending, "no pending alias for the alias review screenshot"
        assert dialog.subtitle_label.text() == f"Đang chờ duyệt: {len(pending)}"
        assert dialog.table.rowCount() == len(pending)
        alias_path = output_dir / "alias_review.png"
        try:
            _save_dialog_shot(dialog, alias_path)
        finally:
            dialog.close()
            QApplication.processEvents()
        produced.append(alias_path)
    finally:
        window.close()
        QApplication.processEvents()

    return produced


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        required=True,
        help="directory the three PNGs (and scratch evidence) are written to",
    )
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    try:
        produced = capture(output_dir)
    except AssertionError as exc:
        print(f"screenshot capture failed: {exc}", file=sys.stderr)
        return 1
    for path in produced:
        _assert_png(path)
        print(path)
    names = {path.name for path in produced}
    if names != set(PNG_NAMES):
        print(f"expected {PNG_NAMES}, produced {sorted(names)}", file=sys.stderr)
        return 1
    return 0


def _assert_png(path: Path) -> None:
    assert path.is_file(), f"missing screenshot {path}"
    assert path.stat().st_size <= MAX_PNG_BYTES, (
        f"{path.name} is {path.stat().st_size} bytes (> {MAX_PNG_BYTES})"
    )
    image = QImage(str(path))
    assert not image.isNull(), f"{path.name} is not a readable PNG"
    assert (image.width(), image.height()) == SIZE, (
        f"{path.name} is {image.width()}x{image.height()}, expected {SIZE[0]}x{SIZE[1]}"
    )
    colors = set()
    for x in range(0, image.width(), 13):
        for y in range(0, image.height(), 13):
            colors.add(image.pixel(x, y))
    assert len(colors) > 25, f"{path.name} looks blank"


if __name__ == "__main__":
    raise SystemExit(main())
