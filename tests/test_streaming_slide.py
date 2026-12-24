"""Regression tests: LocalAgreement-2 must not lose words when the buffer slides.

These use the real :class:`audio_whisper.streaming.LocalAgreementStreamer` (no
mock of the streamer).  Only the transcribe callable is a fake whose output is
derived from the audio window exactly like a deterministic model: one word per
second, recovered from the sample value at the start of that second.
"""
from __future__ import annotations

import numpy as np

from audio_whisper.matcher import KeywordMatcher, KeywordSpec
from audio_whisper.streaming import (
    LocalAgreementStreamer,
    StreamingConfig,
    match_tentative,
)

SR = 16000


def _second(samples):
    """Return the fake-model word index encoded in one 1-second block."""
    return int(round(float(samples[0]) * 1000.0))


class UniqueWordTranscriber:
    """Emit one unique word ``wN`` per second of the current audio window."""

    def __init__(self, sample_rate=SR):
        self.sample_rate = sample_rate
        self.calls = 0

    def __call__(self, samples):
        self.calls += 1
        count = samples.size // self.sample_rate
        words = []
        for index in range(count):
            value = _second(samples[index * self.sample_rate : (index + 1) * self.sample_rate])
            words.append(f"w{value}")
        return " ".join(words)


def _second_chunk(value, sample_rate=SR):
    return np.full(sample_rate, value, dtype=np.float32)


def _push_seconds(streamer, seconds, *, sample_rate=SR, state=None):
    """Push *seconds* one-second blocks encoded as value i/1000 at now=i."""
    updates = []
    for second in range(1, seconds + 1):
        if state is not None:
            state["t"] = second
        updates.extend(streamer.push(_second_chunk(second / 1000.0, sample_rate), now=second))
    return updates


def _committed_words(updates):
    words = []
    for update in updates:
        words.extend(update.committed_new.split())
    return words


def test_slide_unique_words_10s_buffer():
    """Once the 10 s window slides every push, no unique word may be lost."""
    streamer = LocalAgreementStreamer(
        UniqueWordTranscriber(), StreamingConfig(buffer_seconds=10.0, update_interval=1.0)
    )
    updates = _push_seconds(streamer, 60)
    final = streamer.flush(now=60)
    if final is not None:
        updates.append(final)
    assert streamer.committed_text.split() == [f"w{i}" for i in range(1, 61)]


def test_slide_default_config_120s():
    """Default 30 s buffer + 1.5 s cadence: every word exactly once, in order."""
    streamer = LocalAgreementStreamer(UniqueWordTranscriber(), StreamingConfig())
    updates = _push_seconds(streamer, 120)
    final = streamer.flush(now=120)
    if final is not None:
        updates.append(final)
    assert streamer.config.buffer_seconds == 30.0
    assert streamer.committed_text.split() == [f"w{i}" for i in range(1, 121)]


def test_slide_window_ending_now():
    """Model speech depends on the window end time, not on sample values."""
    state = {"t": 0}
    transcriber = lambda samples: " ".join(
        f"w{i}"
        for i in range(
            round(state["t"] - samples.size / float(SR)) + 1, state["t"] + 1
        )
    )
    streamer = LocalAgreementStreamer(
        transcriber, StreamingConfig(buffer_seconds=30.0, update_interval=1.0)
    )
    updates = _push_seconds(streamer, 120, state=state)
    final = streamer.flush(now=120)
    if final is not None:
        updates.append(final)
    assert _committed_words(updates) == [f"w{i}" for i in range(1, 121)]


def test_slide_genuine_repetitions():
    """Real repetitions (alternating ``ok``) are all committed, not deduplicated."""

    def transcriber(samples):
        words = []
        for index in range(samples.size // SR):
            value = _second(samples[index * SR : (index + 1) * SR])
            words.append("ok" if value % 2 else f"w{value}")
        return " ".join(words)

    streamer = LocalAgreementStreamer(
        transcriber, StreamingConfig(buffer_seconds=10.0, update_interval=1.0)
    )
    updates = _push_seconds(streamer, 90)
    final = streamer.flush(now=90)
    if final is not None:
        updates.append(final)
    committed = _committed_words(updates)
    expected = ["ok" if i % 2 else f"w{i}" for i in range(1, 91)]
    assert committed == expected
    assert committed.count("ok") == 45


def test_slide_buffer_never_exceeds_limit():
    """The window stays bounded while updates keep flowing."""
    streamer = LocalAgreementStreamer(
        UniqueWordTranscriber(), StreamingConfig(buffer_seconds=10.0, update_interval=1.0)
    )
    for second in range(1, 61):
        streamer.push(_second_chunk(second / 1000.0), now=second)
        assert streamer.buffer_seconds <= streamer.config.buffer_seconds


def test_matcher_alias_only_match():
    """A declared alias matches on its own and alias handling is required."""
    keyword = KeywordSpec(
        "Cao Minh Quốc Thái",
        aliases=("Bác Sĩ Hùng",),
        partial_syllables=2,
        proper_name=True,
    )
    with_alias = KeywordMatcher(specs=[keyword], threshold=0.80)
    matches = with_alias.find_matches("hôm qua bác sĩ hùng gọi điện")
    assert matches, "alias-only transcript must match through the alias"
    assert matches[0].keyword == "Cao Minh Quốc Thái"
    assert matches[0].matched_alias == "Bác Sĩ Hùng"

    without_alias = KeywordMatcher(
        specs=[KeywordSpec("Cao Minh Quốc Thái", partial_syllables=2, proper_name=True)],
        threshold=0.80,
    )
    assert without_alias.find_matches("hôm qua bác sĩ hùng gọi điện") == []


def _check_tentative_tail_after_trim(config, total_seconds):
    """Both the update and the live property must expose the exact uncommitted tail.

    ``tentative_text`` is derived from ``_previous`` using the previous window's
    absolute base index.  Dropping that base offset makes the tail empty (or too
    short) once the sliding buffer has been trimmed, while the committed text
    still looks correct.
    """
    streamer = LocalAgreementStreamer(UniqueWordTranscriber(), config)
    post_trim_updates = 0
    post_trim_with_tail = 0
    for second in range(1, total_seconds + 1):
        updates = streamer.push(_second_chunk(second / 1000.0), now=second)
        if not updates:
            continue
        words = [f"w{i}" for i in range(1, second + 1)]
        committed = streamer.committed_text.split()
        assert committed == words[: len(committed)]
        expected_tail = words[len(committed) : second]
        for update in updates:
            assert update.tentative.split() == expected_tail
            assert streamer.tentative_text.split() == expected_tail
            matcher = KeywordMatcher(
                [expected_tail[-1] if expected_tail else "__no_tail__"]
            )
            actual = [
                (match.keyword, match.similarity)
                for match in match_tentative(matcher, update)
            ]
            expected = [
                (match.keyword, match.similarity)
                for match in matcher.find_matches(" ".join(expected_tail))
            ]
            assert actual == expected
            if second > config.buffer_seconds:
                post_trim_updates += 1
                if expected_tail:
                    post_trim_with_tail += 1
    assert post_trim_updates > 0, "no post-trim updates were exercised"
    assert post_trim_with_tail > 0, "no post-trim update had a tentative tail"


def test_tentative_tail_after_buffer_trim():
    """Tentative text stays the real uncommitted tail after the buffer slides.

    Covers a custom 10 s buffer pushed for 45 s (every second triggers an
    update) and the default 30 s buffer pushed for 75 s (1.5 s cadence, so
    updates happen every second push).  In both cases later pushes happen after
    the buffer has been trimmed, which is where a missing base offset shows up.
    """
    _check_tentative_tail_after_trim(
        StreamingConfig(buffer_seconds=10.0, update_interval=1.0), 45
    )
    _check_tentative_tail_after_trim(StreamingConfig(), 75)
