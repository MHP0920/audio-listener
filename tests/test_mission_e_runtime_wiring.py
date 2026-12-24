"""Real-class runtime wiring tests for Mission E feedback and two-stream de-dup.

Uses only real classes (MissionERuntime, FeedbackStore via SQLite under
tmp_path, KeywordMatcher, TwoStreamDeduplicator, StatsTracker): no fake
collaborators and no runtime patching helpers.  Each test drives the public
runtime pipeline and proves a differential effect: feedback aliases survive
into a new runtime, per-name thresholds flip a borderline detection, and the
two-stream deduper merges cross-stream duplicates while keeping non-mergeable
repeats.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from audio_whisper import calibration, feedback, two_streams
from audio_whisper.matcher import KeywordMatcher
from audio_whisper.runtime import MissionERuntime
from audio_whisper.stats import StatsTracker

KEYWORD = "Cao Minh Quốc Thái"
ALIAS = "anh Tèo"


def _runtime(tmp_path: Path, *, keywords=None, **kwargs) -> MissionERuntime:
    """Build a real MissionERuntime backed by SQLite and calibration paths in tmp_path."""
    defaults = {
        "keywords": [KEYWORD] if keywords is None else keywords,
        "threshold": 0.80,
        "feedback_path": tmp_path / "feedback.sqlite3",
        "calibration_path": tmp_path / "missing_calibration.json",
        "stats": StatsTracker(),
    }
    defaults.update(kwargs)
    return MissionERuntime(**defaults)


def test_feedback_alias_approval_wires_into_new_runtime_pipeline(tmp_path):
    """An approved SQLite alias makes an unmatched transcript match in a new runtime."""
    feedback_path = tmp_path / "feedback.sqlite3"
    writer = _runtime(tmp_path, feedback_path=feedback_path)
    try:
        assert writer.score_transcript(ALIAS, "loopback", timestamp=1.0) == []
        assert isinstance(writer.feedback, feedback.FeedbackStore)
        assert writer.propose_alias(KEYWORD, ALIAS, evidence="wiring test") == "pending"

        pending_runtime = _runtime(tmp_path, feedback_path=feedback_path)
        try:
            assert pending_runtime.score_transcript(
                ALIAS, "loopback", timestamp=2.0
            ) == []
        finally:
            pending_runtime.close()

        assert writer.approve_alias(KEYWORD, ALIAS) is True
    finally:
        writer.close()

    reader = _runtime(tmp_path, feedback_path=feedback_path)
    try:
        spec = next(s for s in reader.matcher.specs if s.text == KEYWORD)
        assert ALIAS in spec.aliases
        assert isinstance(reader.matcher, KeywordMatcher)
        detected = reader.score_transcript(ALIAS, "loopback", timestamp=3.0)
        assert detected and detected[0].keyword == KEYWORD
        assert detected[0].counted is True
        assert detected[0].matched_alias == ALIAS
        assert len(reader.stats) == 1
    finally:
        reader.close()


def test_feedback_thresholds_flip_borderline_pipeline_detection(tmp_path):
    """Incorrect then correct feedback moves the threshold so a borderline score flips."""
    keyword = "thiếu vắng bóng em"
    transcript = "thieu vang bong em"
    runtime = _runtime(
        tmp_path,
        keywords=[keyword + " | partial=0"],
        threshold=0.80,
    )
    try:
        runtime.configure([keyword + " | partial=0"], threshold=0.80)
        baseline = runtime.score_transcript(transcript, "loopback", timestamp=10.0)
        assert baseline and baseline[0].counted is True
        assert baseline[0].level == calibration.VERDICT_CONFIRMED
        score = baseline[0].similarity
        assert 0.80 < score < 0.98

        base_threshold = runtime.threshold_for(keyword)
        for _ in range(6):
            runtime.record_incorrect(
                keyword,
                level="xác nhận",
                score=score,
                matched_text=transcript,
                source="loopback",
            )
        raised = runtime.threshold_for(keyword)
        assert raised > score
        assert raised > base_threshold
        raised_spec = next(
            s for s in runtime.matcher.specs if s.text == keyword
        )
        assert raised_spec.threshold == pytest.approx(raised)
        rejected = runtime.score_transcript(transcript, "loopback", timestamp=20.0)
        assert rejected
        assert all(item.counted is False for item in rejected)
        assert all(item.level == calibration.VERDICT_IGNORED for item in rejected)
        assert len(runtime.stats) == 1

        for _ in range(6):
            runtime.record_correct(
                keyword,
                level="xác nhận",
                score=score,
                matched_text=transcript,
                source="loopback",
            )
        lowered = runtime.threshold_for(keyword)
        assert lowered < score
        assert lowered < raised
        lowered_spec = next(
            s for s in runtime.matcher.specs if s.text == keyword
        )
        assert lowered_spec.threshold == pytest.approx(lowered)
        accepted_again = runtime.score_transcript(
            transcript, "loopback", timestamp=30.0
        )
        assert accepted_again and accepted_again[0].counted is True
        assert accepted_again[0].level == calibration.VERDICT_CONFIRMED
        assert len(runtime.stats) == 2
    finally:
        runtime.close()


def test_runtime_two_stream_dedup_merges_mic_and_loopback_into_one_detection(tmp_path):
    """Same utterance on mic and loopback through runtime yields one merged detection."""
    runtime = _runtime(
        tmp_path,
        keywords=["đường phố"],
        threshold=0.80,
        dedupe_window_s=2.0,
    )
    try:
        first = runtime.score_transcript(
            "đường phố", two_streams.SOURCE_MIC, timestamp=10.0
        )
        assert len(first) == 1
        assert first[0].is_new is True and first[0].counted is True
        assert first[0].source == "mic"
        assert first[0].sources == ("mic",)
        assert runtime.deduper.duplicates == 0
        assert len(runtime.stats) == 1

        merged = runtime.score_transcript(
            "đường phố", two_streams.SOURCE_LOOPBACK, timestamp=10.4
        )
        assert len(merged) == 1
        assert merged[0].is_new is False and merged[0].counted is False
        assert merged[0].sources == (
            two_streams.SOURCE_MIC,
            two_streams.SOURCE_LOOPBACK,
        )
        assert merged[0].source == "mic+loopback"
        assert len(runtime.deduper.detections) == 1
        assert runtime.deduper.duplicates == 1
        assert len(runtime.stats) == 1
        assert runtime.stats.detections[0].source == "mic+loopback"
        assert runtime.stats.overall_counts() == {"đường phố": 1}
    finally:
        runtime.close()


def test_runtime_two_stream_dedup_keeps_outside_window_and_same_source(tmp_path):
    """Outside-window cross-stream and same-source repeats stay separate detections."""
    far_runtime = _runtime(
        tmp_path / "far",
        keywords=["đường phố"],
        threshold=0.80,
        dedupe_window_s=2.0,
    )
    try:
        first = far_runtime.score_transcript(
            "đường phố", two_streams.SOURCE_MIC, timestamp=10.0
        )
        second = far_runtime.score_transcript(
            "đường phố", two_streams.SOURCE_LOOPBACK, timestamp=20.0
        )
        assert first and first[0].is_new and first[0].counted
        assert second and second[0].is_new and second[0].counted
        assert first[0].sources == ("mic",)
        assert second[0].sources == ("loopback",)
        assert len(far_runtime.deduper.detections) == 2
        assert far_runtime.deduper.duplicates == 0
        assert len(far_runtime.stats) == 2
        assert far_runtime.stats.overall_counts() == {"đường phố": 2}
    finally:
        far_runtime.close()

    same_runtime = _runtime(
        tmp_path / "same",
        keywords=["đường phố"],
        threshold=0.80,
        dedupe_window_s=2.0,
    )
    try:
        first = same_runtime.score_transcript(
            "đường phố", two_streams.SOURCE_MIC, timestamp=5.0
        )
        repeat = same_runtime.score_transcript(
            "đường phố", two_streams.SOURCE_MIC, timestamp=5.4
        )
        assert first and repeat and first[0].is_new and repeat[0].is_new
        assert first[0].counted and repeat[0].counted
        assert first[0].sources == ("mic",)
        assert repeat[0].sources == ("mic",)
        assert len(same_runtime.deduper.detections) == 2
        assert same_runtime.deduper.duplicates == 0
        assert len(same_runtime.stats) == 2
    finally:
        same_runtime.close()
