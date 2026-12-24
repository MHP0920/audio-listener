"""D5: keyword matches table shows match kind and matched/total syllables."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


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


def _make_window(qapp, monkeypatch, tmp_path):
    from audio_whisper import gui

    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "quota.json")
    return gui.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )


def _header_index(table, name: str) -> int:
    for column in range(table.columnCount()):
        item = table.horizontalHeaderItem(column)
        if item is not None and item.text().strip().casefold() == name.casefold():
            return column
    raise AssertionError(f"missing table column {name!r}")


def test_keyword_tooltip_explains_partial_n_syllables(qapp, monkeypatch, tmp_path):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        tooltip = window.keyword_input.toolTip()
        assert "partial=N" in tooltip
        lowered = tooltip.lower()
        assert "syllable" in lowered or "âm tiết" in lowered
        assert "n" in lowered
    finally:
        window.close()
        qapp.processEvents()


def test_partial_match_row_shows_partial_2_of_7_not_whole_100_percent(
    qapp, monkeypatch, tmp_path
):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        window._save_match_evidence = lambda *args, **kwargs: None
        keyword = "vậy là lần cuối đi bên nhau"
        assert len(keyword.split()) == 7
        window.keyword_input.setPlainText(keyword + " | partial=2")
        window._match_context = ""
        matches = window.feed_transcript("bên nhau")
        assert matches, "partial=2 must match the two-syllable run"
        assert window.matches_table.rowCount() == 1
        table = window.matches_table
        kind_col = _header_index(table, "Match kind")
        syllables_col = _header_index(table, "Matched syllables")
        kind_text = table.item(0, kind_col).text()
        syllables_text = table.item(0, syllables_col).text()
        assert kind_text == "partial 2/7"
        assert syllables_text == "2/7"
        similarity_text = table.item(0, 2).text()
        assert similarity_text != "100.0%"
        assert "100" not in similarity_text, (
            "a partial fragment must not be rendered as 100% of the whole keyword"
        )
        assert "2/7" in similarity_text or "partial" in similarity_text.lower()
    finally:
        window.close()
        qapp.processEvents()


def test_full_match_row_shows_full_and_total_syllables(qapp, monkeypatch, tmp_path):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        window._save_match_evidence = lambda *args, **kwargs: None
        window.keyword_input.setPlainText("đường phố")
        window._match_context = ""
        matches = window.feed_transcript("đường phố")
        assert matches
        table = window.matches_table
        kind_col = _header_index(table, "Match kind")
        syllables_col = _header_index(table, "Matched syllables")
        assert table.item(0, kind_col).text() == "full 2/2"
        assert table.item(0, syllables_col).text() == "2/2"
        assert table.item(0, 2).text() == "100.0%"
    finally:
        window.close()
        qapp.processEvents()
