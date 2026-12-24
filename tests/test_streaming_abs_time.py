"""Absolute-coordinate regression probes for :class:`LocalAgreementStreamer`.

The controller probes behind this file:

* s4 -- identical ``alpha`` blocks pushed at a finer cadence than the word
  period, with a 30 s window and identical-token results;
* p1 -- a grid of word periods, stream lengths, push steps and update
  intervals where the fake ASR only reports words fully inside the window.

Both use the real streamer.  Only ``transcribe`` is deterministic fake logic;
no commit path is faked.  The tests never write tracked files.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from audio_whisper.streaming import (
    LocalAgreementStreamer,
    StreamingConfig,
    StreamingUpdate,
)

SR = 16000


def _block_transcriber(total_blocks, per):
    """Emit one ``alpha`` per both block >=95 % present in the window."""

    def transcribe(buffer):
        values = np.rint(buffer).astype(int)
        ids = [
            int(value)
            for value in np.unique(values)
            if value >= 1 and (values == value).sum() >= per * 0.95
        ]
        return " ".join("alpha" for _ in ids)

    return transcribe


def _block_stream(n, period, step, interval):
    per = int(period * SR)
    audio = np.concatenate(
        [np.full(per, index + 1, dtype=np.float32) for index in range(n)]
    )
    streamer = LocalAgreementStreamer(
        _block_transcriber(n, per),
        StreamingConfig(buffer_seconds=30.0, update_interval=interval),
    )
    updates = []
    moment = 0.0
    size = int(step * SR)
    for start in range(0, audio.size, size):
        result = streamer.push(audio[start : start + size], now=moment)
        moment += step
        assert isinstance(result, list)
        assert all(isinstance(update, StreamingUpdate) for update in result)
        updates.extend(result)
    final = streamer.flush()
    if final is not None:
        updates.append(final)
    return streamer, updates


@pytest.mark.parametrize(
    "n,period,step,interval",
    [
        (50, 0.8, 0.4, 1.2),
        (80, 0.6, 0.5, 1.5),
        (45, 0.8, 0.4, 1.2),
        (60, 0.8, 0.4, 1.2),
    ],
)
def test_s4_identical_blocks_after_trim_commit_every_word(n, period, step, interval):
    streamer, updates = _block_stream(n, period, step, interval)
    committed = sum(len(update.committed_new.split()) for update in updates)
    assert committed == n
    assert streamer.committed_text.split() == ["alpha"] * n
    assert streamer.buffer_seconds <= 30.0


def _run_p1(n, period, step, interval):
    total = n * period + 1.0
    state = {"pushed": 0}

    def transcribe(buffer):
        end = state["pushed"] / SR
        start = end - len(buffer) / SR
        count = 0
        for index in range(n):
            word_start = index * period
            word_end = word_start + period * 0.8
            if word_start >= start - 1e-9 and word_end <= end + 1e-9:
                count += 1
        return "alpha " * count

    streamer = LocalAgreementStreamer(
        transcribe, StreamingConfig(buffer_seconds=30.0, update_interval=interval)
    )
    got = 0
    moment = 0.0
    chunk = np.ones(int(step * SR), dtype=np.float32)
    while moment < total:
        state["pushed"] += len(chunk)
        moment += step
        for update in streamer.push(chunk, now=moment):
            got += len(update.committed_new.split())
        assert streamer.buffer_seconds <= 30.0
    final = streamer.flush(now=moment + 10)
    if final is not None:
        got += len(final.committed_new.split())
    return got, streamer


@pytest.mark.parametrize("period", [0.5, 0.7, 0.9, 1.0, 1.3, 2.0])
@pytest.mark.parametrize("n", [45, 50, 60, 80])
@pytest.mark.parametrize("step", [0.5, 1.0])
@pytest.mark.parametrize("interval", [1.0, 1.5])
def test_p1_grid_commits_exactly_n_words(period, n, step, interval):
    got, streamer = _run_p1(n, period, step, interval)
    assert got == n
    assert len(streamer.committed_text.split()) == n


class _NoCommitStreamer(LocalAgreementStreamer):
    """Mutant: run the real decode/alignment but discard every commit."""

    def _update(self, *, force=False):
        before = len(self._committed)
        update = super()._update(force=force)
        del self._committed[before:]
        return StreamingUpdate(
            committed_new="",
            committed_text=self.committed_text,
            tentative="" if force else update.tentative,
            buffer_seconds=update.buffer_seconds,
            final=update.final,
            update_index=update.update_index,
        )


def test_mutation_suppressing_commits_breaks_exact_count():
    """Proves the probes above assert counts rather than accepting any run."""
    n, period, step, interval = 45, 0.8, 0.4, 1.2
    per = int(period * SR)
    audio = np.concatenate(
        [np.full(per, index + 1, dtype=np.float32) for index in range(n)]
    )
    streamer = _NoCommitStreamer(
        _block_transcriber(n, per),
        StreamingConfig(buffer_seconds=30.0, update_interval=interval),
    )
    updates = []
    moment = 0.0
    size = int(step * SR)
    for start in range(0, audio.size, size):
        updates.extend(streamer.push(audio[start : start + size], now=moment))
        moment += step
    final = streamer.flush()
    if final is not None:
        updates.append(final)
    committed = sum(len(update.committed_new.split()) for update in updates)
    assert committed != n


def _timestamped_transcriber(n, period):
    """Fake returning faster-whisper-like Segment/Word objects."""

    state = {"pushed": 0.0}

    def transcribe(buffer):
        end = state["pushed"] / SR
        start = end - buffer.size / SR
        segments = []
        for index in range(n):
            word_start = index * period
            word_end = word_start + period * 0.8
            if word_start < start - 1e-9 or word_end > end + 1e-9:
                continue
            relative_start = word_start - start
            relative_end = word_end - start
            word = SimpleNamespace(
                word="alpha",
                start=relative_start,
                end=relative_end,
                probability=1.0,
            )
            segments.append(
                SimpleNamespace(
                    id=index,
                    seek=0,
                    start=relative_start,
                    end=relative_end,
                    text="alpha",
                    tokens=[],
                    avg_logprob=-0.1,
                    compression_ratio=1.0,
                    no_speech_prob=0.0,
                    words=[word],
                )
            )
        return segments

    return transcribe, state


def test_timestamped_asr_segments_commit_every_repetition():
    n, period, step, interval = 60, 0.7, 0.5, 1.0
    total = n * period + 1.0
    transcribe, state = _timestamped_transcriber(n, period)
    streamer = LocalAgreementStreamer(
        transcribe, StreamingConfig(buffer_seconds=30.0, update_interval=interval)
    )
    got = 0
    moment = 0.0
    chunk = np.ones(int(step * SR), dtype=np.float32)
    while moment < total:
        state["pushed"] += len(chunk)
        moment += step
        for update in streamer.push(chunk, now=moment):
            got += len(update.committed_new.split())
        assert streamer.buffer_seconds <= 30.0
    final = streamer.flush(now=moment + 10)
    if final is not None:
        got += len(final.committed_new.split())
    assert got == n
    assert streamer.committed_text.split() == ["alpha"] * n
