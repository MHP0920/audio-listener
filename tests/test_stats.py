"""Statistics and CSV export tests."""

from __future__ import annotations

import csv
from pathlib import Path

from audio_whisper.stats import CSV_COLUMNS, StatsTracker


def test_overall_and_per_session_counts():
    stats = StatsTracker()
    stats.record("xin chào", 0.95, "Xin chào các bạn", timestamp="2026-01-01T10:00:00+07:00")
    stats.record("khẩn cấp", 0.88, "Tình huống khẩn cấp", timestamp="2026-01-01T10:00:05+07:00")
    stats.record("xin chào", 1.0, "xin chào mọi người", timestamp="2026-01-01T10:01:00+07:00")

    assert stats.overall_counts() == {"xin chào": 2, "khẩn cấp": 1}
    assert stats.session_counts() == {"xin chào": 2, "khẩn cấp": 1}
    assert stats.similarities("xin chào") == [0.95, 1.0]
    assert stats.similarities() == [0.95, 0.88, 1.0]
    assert len(stats) == 3


def test_sessions_are_tracked_separately():
    stats = StatsTracker()
    first = stats.session
    assert first == "Session 1"
    stats.record("xin chào", 0.9, "xin chào", timestamp="2026-01-01T10:00:00+07:00")

    second = stats.start_session()
    assert second == "Session 2"
    stats.record("khẩn cấp", 0.85, "khẩn cấp", timestamp="2026-01-01T11:00:00+07:00")
    stats.record("khẩn cấp", 0.91, "khẩn cấp lần hai", timestamp="2026-01-01T11:00:05+07:00")

    assert stats.session == "Session 2"
    assert stats.session_counts("Session 1") == {"xin chào": 1}
    assert stats.session_counts("Session 2") == {"khẩn cấp": 2}
    assert stats.session_counts() == {"khẩn cấp": 2}
    assert stats.counts_by_session() == {
        "Session 1": {"xin chào": 1},
        "Session 2": {"khẩn cấp": 2},
    }
    assert stats.sessions == ["Session 1", "Session 2"]


def test_start_session_without_detections_reuses_first_session():
    stats = StatsTracker()
    assert stats.start_session() == "Session 1"
    assert stats.start_session() == "Session 1"


def test_named_session():
    stats = StatsTracker()
    assert stats.start_session("Meeting 2026") == "Meeting 2026"
    stats.record("đường phố", 0.9, "đường phố", timestamp="2026-01-01T10:00:00+07:00")
    assert stats.session_counts("Meeting 2026") == {"đường phố": 1}


def test_similarity_by_keyword_and_summary():
    stats = StatsTracker()
    stats.record("xin chào", 0.9, "xin chào")
    stats.record("xin chào", 0.95, "xin chào")
    stats.record("khẩn cấp", 0.85, "khẩn cấp")
    assert stats.similarity_by_keyword() == {
        "xin chào": [0.9, 0.95],
        "khẩn cấp": [0.85],
    }
    summary = stats.summary()
    assert "3 detections" in summary
    assert "xin chào: 2" in summary


def test_csv_export_has_required_columns_and_rows(tmp_path: Path):
    stats = StatsTracker()
    stats.record(
        "khẩn cấp",
        0.91234,
        "Tình huống khẩn cấp, cần hỗ trợ",
        timestamp="2026-01-01T12:34:56+07:00",
        session="Session 7",
    )
    destination = stats.export_csv(tmp_path / "nested" / "detections.csv")
    assert destination.is_file()

    with destination.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == list(CSV_COLUMNS)
    assert len(rows) == 1
    row = rows[0]
    assert row["timestamp"] == "2026-01-01T12:34:56+07:00"
    assert row["keyword"] == "khẩn cấp"
    assert float(row["similarity"]) == 0.9123
    assert row["text"] == "Tình huống khẩn cấp, cần hỗ trợ"
    assert row["session"] == "Session 7"


def test_csv_export_empty_still_has_header(tmp_path: Path):
    stats = StatsTracker()
    destination = stats.export_csv(tmp_path / "empty.csv")
    lines = destination.read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(CSV_COLUMNS)]


def test_clear_resets_detections_but_keeps_session():
    stats = StatsTracker()
    stats.record("xin chào", 0.9, "xin chào")
    session = stats.session
    stats.clear()
    assert len(stats) == 0
    assert stats.overall_counts() == {}
    assert stats.session == session
