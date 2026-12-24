"""Unit tests for Vietnamese-aware fuzzy keyword matching."""

from __future__ import annotations

import pytest

from audio_whisper.matcher import (
    DEFAULT_THRESHOLD,
    KeywordMatcher,
    normalize,
    parse_keywords,
    strip_accents,
    window_similarity,
)


def test_default_threshold_is_eighty_percent():
    assert DEFAULT_THRESHOLD == pytest.approx(0.80)
    assert KeywordMatcher(["xin chào"]).threshold == pytest.approx(0.80)


def test_strip_accents_and_normalize_vietnamese():
    assert strip_accents("Xin Chào Đường Phố") == "Xin Chao Duong Pho"
    assert normalize("XIN CHÀO, ĐƯỜNG PHỐ!") == "xin chao duong pho"
    # đ/Đ are separate letters, not combining marks.
    assert normalize("Đà Nẵng") == "da nang"


def test_parse_keywords_accepts_commas_newlines_and_deduplicates():
    parsed = parse_keywords("xin chào, KHẨN CẤP\n khẩn cấp ;đường phố\n\n")
    assert parsed == ["xin chào", "KHẨN CẤP", "đường phố"]


def test_accent_and_case_insensitive_exact_match():
    matcher = KeywordMatcher(["xin chào"], threshold=0.80)
    matches = matcher.find_matches("XIN CHAO mọi người")
    assert len(matches) == 1
    assert matches[0].keyword == "xin chào"
    assert matches[0].similarity == pytest.approx(1.0)


def test_vietnamese_d_keyword_matches():
    matcher = KeywordMatcher(["đường phố"], threshold=0.80)
    matches = matcher.find_matches("Tai nạn trên ĐƯỜNG PHỐ trung tâm")
    assert len(matches) == 1
    assert matches[0].similarity == pytest.approx(1.0)


def test_keyword_found_inside_long_transcript_window():
    matcher = KeywordMatcher(["khẩn cấp"], threshold=0.80)
    matches = matcher.find_matches(
        "Hôm nay trời đẹp nhưng có một tình huống khẩn cấp cần xử lý ngay"
    )
    assert len(matches) == 1
    assert matches[0].similarity == pytest.approx(1.0)
    assert matches[0].window == "khan cap"


def test_near_miss_above_threshold_matches():
    matcher = KeywordMatcher(["khẩn cấp"], threshold=0.80)
    matches = matcher.find_matches("Tình huống khẩn cấpp")
    assert len(matches) == 1
    assert 0.80 <= matches[0].similarity < 1.0


def test_near_miss_below_threshold_does_not_match():
    matcher = KeywordMatcher(["khẩn cấp"], threshold=0.80)
    assert matcher.find_matches("Thời tiết hôm nay rất đẹp") == []


def test_threshold_is_adjustable():
    text = "xin chàoo"  # one extra character
    strict = KeywordMatcher(["xin chào"], threshold=0.98)
    relaxed = KeywordMatcher(["xin chào"], threshold=0.80)
    assert strict.find_matches(text) == []
    matches = relaxed.find_matches(text)
    assert len(matches) == 1
    assert matches[0].similarity > 0.80


def test_multiple_keywords_return_multiple_matches():
    matcher = KeywordMatcher(["xin chào", "khẩn cấp", "đường phố"])
    matches = matcher.find_matches("Xin chào! Có tình huống KHẨN CẤP tại đường phố.")
    assert {match.keyword for match in matches} == {
        "xin chào",
        "khẩn cấp",
        "đường phố",
    }
    assert all(match.similarity >= 0.80 for match in matches)


def test_best_match_returns_highest_similarity():
    matcher = KeywordMatcher(["xin chào", "chào"], threshold=0.80)
    best = matcher.best_match("xin chào mọi người")
    assert best is not None
    assert best.similarity == pytest.approx(1.0)


def test_window_similarity_range_and_empty_inputs():
    score, window = window_similarity("xin chào", "xin chào các bạn")
    assert 0.0 <= score <= 1.0
    assert window == "xin chao"
    assert window_similarity("", "abc") == (0.0, "")
    assert window_similarity("abc", "") == (0.0, "")


def test_percentage_threshold_and_invalid_value():
    matcher = KeywordMatcher(["xin chào"], threshold=80)
    assert matcher.threshold == pytest.approx(0.80)
    with pytest.raises(ValueError):
        KeywordMatcher([], threshold=0)


def test_empty_keyword_list_returns_no_matches():
    assert KeywordMatcher([], threshold=0.80).find_matches("xin chào") == []
