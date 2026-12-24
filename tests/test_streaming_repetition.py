"""LocalAgreement-2 post-trim alignment with identical / periodic tokens.

The controller probes that motivated the fix:

* 60 spoken ``alert`` words through a 30 s sliding buffer used to commit only
  30 (shift 0 won the first-wins longest-common-prefix tie and the stream
  stalled);
* a 30-slot tone/silence probe with a 1 s push step used to commit only 15.

These tests use the real :class:`audio_whisper.streaming.LocalAgreementStreamer`.
Only the transcribe callable is a fake: it derives its output from the window
content/length deterministically.  No commit logic is faked.
"""
from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest

from audio_whisper import streaming
from audio_whisper.streaming import LocalAgreementStreamer, StreamingConfig

SR = 16000


def _alert_transcriber(samples):
    """One ``alert`` per complete second in the window."""
    return " ".join(["alert"] * (samples.size // SR))


def _run_alert(words, *, buffer_seconds=30.0, update_interval=1.0, injected_clock=False):
    state = {"t": 0.0}
    clock = (lambda: state["t"]) if injected_clock else time.monotonic
    streamer = LocalAgreementStreamer(
        _alert_transcriber,
        StreamingConfig(buffer_seconds=buffer_seconds, update_interval=update_interval),
        clock=clock,
    )
    updates = []
    for second in range(1, words + 1):
        if injected_clock:
            state["t"] = float(second)
        updates.extend(
            streamer.push(
                np.full(SR, 0.1, dtype=np.float32),
                now=None if injected_clock else second,
            )
        )
    if injected_clock:
        state["t"] = float(words + 1)
        final = streamer.flush(now=None)
    else:
        final = streamer.flush(now=words + 1)
    if final is not None:
        updates.append(final)
    return streamer, updates


def _slot_transcriber(samples):
    """One ``alert`` per fully non-zero 1 s segment of the window."""
    count = 0
    for start in range(0, samples.size // SR):
        segment = samples[start * SR : (start + 1) * SR]
        if np.all(segment != 0.0):
            count += 1
    return " ".join(["alert"] * count)


def _slot_audio(slots=30, sample_rate=SR):
    audio = np.zeros((slots, 2 * sample_rate), dtype=np.float32)
    for slot in range(slots):
        audio[slot, :sample_rate] = np.full(sample_rate, (slot + 1) / 200.0, dtype=np.float32)
    return audio


def test_sixty_identical_words_through_30s_buffer_commit_all():
    """Probe (a): 60 spoken ``alert`` at 1/s must commit 60, not 30."""
    streamer, updates = _run_alert(60)
    committed = sum(len(update.committed_new.split()) for update in updates)
    assert committed == 60
    assert streamer.committed_text.split() == ["alert"] * 60


def test_sixty_identical_words_with_injected_clock():
    """Probe (a), injected-clock variant using ``streamer.committed_text``."""
    streamer, updates = _run_alert(60, injected_clock=True)
    assert len(streamer.committed_text.split()) == 60
    assert sum(len(update.committed_new.split()) for update in updates) == 60


@pytest.mark.parametrize("step_seconds", [1, 2])
def test_thirty_tone_slots_commit_every_slot(step_seconds):
    """Probe (b): 30 two-second slots, push step 1 s and 2 s commit 30."""
    audio = _slot_audio(30).reshape(-1)
    streamer = LocalAgreementStreamer(
        _slot_transcriber, StreamingConfig(buffer_seconds=30.0, update_interval=1.5)
    )
    updates = []
    now = 0.0
    for start in range(0, audio.size, step_seconds * SR):
        now += step_seconds
        updates.extend(streamer.push(audio[start : start + step_seconds * SR], now=now))
    final = streamer.flush(now=now + 1.0)
    if final is not None:
        updates.append(final)
    assert sum(len(update.committed_new.split()) for update in updates) == 30
    assert len(streamer.committed_text.split()) == 30


@pytest.mark.parametrize("buffer_seconds", [10.0, 30.0])
@pytest.mark.parametrize("words", [25, 60, 95])
@pytest.mark.parametrize("update_interval", [1.0, 2.0])
def test_identical_word_matrix_commits_every_spoken_word(buffer_seconds, words, update_interval):
    """Probe (c): the matrix of buffer sizes, lengths and cadences."""
    streamer, _ = _run_alert(
        words, buffer_seconds=buffer_seconds, update_interval=update_interval
    )
    assert streamer.committed_text.split() == ["alert"] * words


def test_unique_words_commit_exactly_once_in_order():
    """Probe (d): unique words are neither duplicated nor dropped."""

    def transcriber(samples):
        count = samples.size // SR
        return " ".join(
            f"w{int(round(float(samples[index * SR]) * 1000.0))}" for index in range(count)
        )

    streamer = LocalAgreementStreamer(
        transcriber, StreamingConfig(buffer_seconds=30.0, update_interval=1.0)
    )
    for second in range(60):
        streamer.push(np.full(SR, second / 1000.0, dtype=np.float32), now=second + 1)
    streamer.flush(now=61)
    assert streamer.committed_text.split() == [f"w{i}" for i in range(60)]


def test_repeated_phrase_counts_every_repetition():
    """Probe (d): 40 genuine ``bóng em`` repetitions are all counted."""

    def transcriber(samples):
        return "bóng em " * (samples.size // SR)

    streamer = LocalAgreementStreamer(
        transcriber, StreamingConfig(buffer_seconds=30.0, update_interval=1.0)
    )
    for second in range(40):
        streamer.push(np.full(SR, 0.1, dtype=np.float32), now=second + 1)
    streamer.flush(now=41)
    assert streamer.committed_text.count("bóng em") == 40


def test_committed_count_never_stalls_after_buffer_fills():
    """Probe (e): after the window fills, every update commits new tokens."""
    streamer = LocalAgreementStreamer(
        _alert_transcriber, StreamingConfig(buffer_seconds=30.0, update_interval=1.0)
    )
    previous = 0
    filled = False
    for second in range(1, 61):
        streamer.push(np.full(SR, 0.1, dtype=np.float32), now=second)
        count = len(streamer.committed_text.split())
        if filled:
            assert count > previous, f"stalled at second {second}: {previous} -> {count}"
        else:
            assert count >= previous
        previous = count
        if streamer.buffer_seconds >= streamer.config.buffer_seconds:
            filled = True
    assert filled


def test_mutation_disabling_commit_slice_breaks_repetition_probe():
    """Probe (f): a mutant that empties the commit slice no longer commits 60.

    The mutant is exec'd in memory from the real module source; no file is
    written.  It proves the probe detects a regression in the commit path.
    """
    source_path = streaming.__file__
    with open(source_path, encoding="utf-8") as handle:
        source = handle.read()
    needle = "new_tokens = hypothesis[committed_index:common] if common > committed_index else []"
    assert needle in source
    mutant = types.ModuleType("mutant_streaming_repetition")
    mutant.__file__ = source_path
    sys.modules[mutant.__name__] = mutant
    try:
        exec(compile(source.replace(needle, "new_tokens = []"), source_path, "exec"), mutant.__dict__)
        streamer = mutant.LocalAgreementStreamer(
            _alert_transcriber, mutant.StreamingConfig(buffer_seconds=30.0, update_interval=1.0)
        )
        updates = []
        for second in range(1, 61):
            updates.extend(streamer.push(np.full(SR, 0.1, dtype=np.float32), now=second))
        final = streamer.flush(now=61)
        if final is not None:
            updates.append(final)
        committed = sum(len(update.committed_new.split()) for update in updates)
    finally:
        sys.modules.pop(mutant.__name__, None)
    assert committed != 60, "mutation of the commit slice was not detected"
