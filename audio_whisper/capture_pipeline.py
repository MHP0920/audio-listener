"""Gapless continuous capture, spill-to-disk queue and ordered transcript merge.

The v2 worker reads audio and transcribes in the same loop, so no audio is
recorded while the model runs.  This module separates the two:

* :class:`ContinuousCapture` turns the stream into sample-indexed chunks with a
  small overlap; every input sample belongs to at least one chunk;
* :class:`ChunkSpool` persists chunks outside RAM and never drops one, so a
  slow model only makes the backlog grow (the GUI shows "behind X s");
* :class:`TranscriptMerger` consumes results strictly in chunk order, maps
  chunk-relative timestamps to absolute time and removes a word only when it
  is the same word inside the overlap region and less than 0.3 s apart;
* :class:`RawAudioRecorder` writes rotating, size-limited WAVs with their
  start/end sample indices for honest offline diagnosis.

All decoder parameters live in :class:`TranscribeParams` (one place, adjustable
from the GUI Advanced fields).

Mission E wiring: chunk results feed ``runtime.score_transcript`` (which uses
``two_streams`` labels, ``cascade`` stage RTF, ``feedback`` per-name
thresholds, ``multihyp``/``calibration`` when enabled); capture source labels
are attached by the GUI for the loopback and microphone streams.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .engines import (
    DropReason,
    SegmentResult,
    TranscriptionResult,
    WordResult,
    clean_transcript,
    normalise_text,
)

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
DEDUP_WINDOW_SECONDS = 0.3


# ------------------------------------------------------------------ parameters
@dataclass(frozen=True)
class TranscribeParams:
    """Every decoder knob in one place; the GUI Advanced fields copy this."""

    language: str = "vi"
    beam_size: int = 2
    condition_on_previous_text: bool = False
    temperature: float | tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    vad_filter: bool = False  # opt-in: light VAD only
    vad_min_silence_ms: int = 450
    vad_speech_pad_ms: int = 200
    word_timestamps: bool = True  # required for overlap de-duplication
    initial_prompt: str = ""
    hotwords: str = ""
    use_hotwords: bool = False

    def kwargs(self, prompt: str | None = None) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "language": self.language,
            "beam_size": max(1, int(self.beam_size)),
            "condition_on_previous_text": bool(self.condition_on_previous_text),
            "temperature": self.temperature,
            "no_speech_threshold": float(self.no_speech_threshold),
            "log_prob_threshold": float(self.log_prob_threshold),
            "compression_ratio_threshold": float(self.compression_ratio_threshold),
            "vad_filter": bool(self.vad_filter),
            "word_timestamps": bool(self.word_timestamps),
        }
        if self.vad_filter:
            kwargs["vad_parameters"] = {
                "min_silence_duration_ms": max(0, int(self.vad_min_silence_ms)),
                "speech_pad_ms": max(0, int(self.vad_speech_pad_ms)),
            }
        chosen = self.initial_prompt if prompt is None else prompt
        if chosen:
            kwargs["initial_prompt"] = chosen
        if self.use_hotwords and self.hotwords.strip():
            kwargs["hotwords"] = self.hotwords.strip()
        return kwargs

    def with_overrides(self, **changes: object) -> "TranscribeParams":
        return replace(self, **changes)  # type: ignore[arg-type]


def parse_temperature(value: str | float | Sequence[float] | None) -> tuple[float, ...]:
    """Parse ``"0.0,0.2,...,1.0"`` (or a number/sequence) into a tuple."""
    if value is None or value == "":
        return (0.0,)
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r"[,;\s]+", value) if part.strip()]
        numbers = [float(part) for part in parts]
    else:
        numbers = [float(item) for item in value]
    if not numbers:
        return (0.0,)
    return tuple(max(0.0, item) for item in numbers)



# ---------------------------------------------------------------------- chunks
@dataclass(frozen=True)
class AudioChunk:
    """A contiguous window of audio with absolute sample indices."""

    chunk_id: int
    start_sample: int
    end_sample: int
    samples: np.ndarray
    sample_rate: int = TARGET_SAMPLE_RATE
    captured_at: float = 0.0
    enqueued_at: float = 0.0

    @property
    def start_seconds(self) -> float:
        return self.start_sample / float(self.sample_rate)

    @property
    def end_seconds(self) -> float:
        return self.end_sample / float(self.sample_rate)

    @property
    def duration(self) -> float:
        return max(0.0, self.samples.size / float(self.sample_rate))


class ChunkSpool:
    """Append-only chunk queue that spills to disk and never drops audio."""

    def __init__(
        self,
        temp_dir: str | Path | None = None,
        *,
        prefix: str = "audio-whisper-chunk-",
    ) -> None:
        self._owns_dir = temp_dir is None
        self._dir = Path(temp_dir) if temp_dir is not None else Path(
            tempfile.mkdtemp(prefix=prefix)
        )
        self._dir.mkdir(parents=True, exist_ok=True)
        self._items: deque[tuple[AudioChunk, Path]] = deque()
        self._lock = threading.Lock()
        self.pushed = 0
        self.popped = 0

    @property
    def directory(self) -> Path:
        return self._dir

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def pending_chunks(self) -> int:
        return len(self)

    @property
    def pending_seconds(self) -> float:
        with self._lock:
            return sum(chunk.duration for chunk, _path in self._items)

    def push(self, chunk: AudioChunk) -> None:
        path = self._dir / (
            f"{chunk.chunk_id:06d}_{chunk.start_sample}_{chunk.end_sample}.npy"
        )
        enqueued_at = time.monotonic()
        np.save(path, np.asarray(chunk.samples, dtype=np.float32))
        with self._lock:
            self._items.append((replace(chunk, enqueued_at=enqueued_at), path))
            self.pushed += 1

    def pop(self) -> AudioChunk | None:
        with self._lock:
            if not self._items:
                return None
            chunk, path = self._items.popleft()
            self.popped += 1
        try:
            samples = np.load(path, allow_pickle=False).astype(np.float32)
        finally:
            try:
                path.unlink()
            except OSError:
                pass
        return replace(chunk, samples=samples)

    def pop_timeout(self, timeout: float = 0.1) -> AudioChunk | None:
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            chunk = self.pop()
            if chunk is not None:
                return chunk
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def clear(self) -> None:
        with self._lock:
            items = list(self._items)
            self._items.clear()
        for _chunk, path in items:
            try:
                path.unlink()
            except OSError:
                pass

    def close(self) -> None:
        self.clear()
        if self._owns_dir:
            try:
                self._dir.rmdir()
            except OSError:
                pass


class ContinuousCapture:
    """Sample-indexed, gapless chunker.

    ``feed``/``finish`` are deterministic and used by tests; ``run`` wraps them
    around a capture source for the GUI worker.  Overlap only re-covers audio,
    it never creates a gap.
    """

    def __init__(
        self,
        source=None,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        chunk_seconds: float = 10.0,
        overlap_seconds: float = 1.5,
        spool: ChunkSpool | None = None,
        frames_per_read: int = 1600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
            raise ValueError("overlap_seconds must be >= 0 and < chunk_seconds")
        self.source = source
        self.sample_rate = int(sample_rate)
        self.chunk_samples = max(1, int(round(chunk_seconds * sample_rate)))
        self.overlap_samples = max(0, int(round(overlap_seconds * sample_rate)))
        self.frames_per_read = max(1, int(frames_per_read))
        self.spool = spool if spool is not None else ChunkSpool()
        self.clock = clock
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0
        self._next_start = 0
        self._total_samples = 0
        self._next_id = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ------------------------------------------------------------- indexing
    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def total_seconds(self) -> float:
        return self._total_samples / float(self.sample_rate)

    @property
    def fill_seconds(self) -> float:
        """Seconds already captured into the chunk currently filling up."""
        return max(0, self._total_samples - self._next_start) / float(self.sample_rate)

    def feed(self, samples: np.ndarray) -> list[AudioChunk]:
        incoming = np.asarray(samples, dtype=np.float32).reshape(-1)
        if incoming.size == 0:
            return []
        if self._buffer.size == 0:
            self._buffer_start = self._total_samples
        self._buffer = (
            incoming.copy() if self._buffer.size == 0 else np.concatenate(
                (self._buffer, incoming)
            )
        )
        self._total_samples += incoming.size
        emitted: list[AudioChunk] = []
        while (
            self._buffer_start + self._buffer.size
            >= self._next_start + self.chunk_samples
        ):
            offset = self._next_start - self._buffer_start
            window = self._buffer[offset : offset + self.chunk_samples].copy()
            chunk = AudioChunk(
                self._next_id,
                self._next_start,
                self._next_start + self.chunk_samples,
                window,
                self.sample_rate,
                captured_at=self.clock(),
            )
            self._next_id += 1
            self._next_start += self.chunk_samples - self.overlap_samples
            self.spool.push(chunk)
            emitted.append(chunk)
        if self._next_start > self._buffer_start:
            drop = min(self._next_start - self._buffer_start, self._buffer.size)
            self._buffer = self._buffer[drop:].copy()
            self._buffer_start += drop
        return emitted

    def finish(self) -> list[AudioChunk]:
        """Emit the final (possibly short) chunk covering the last samples."""
        if self._total_samples <= self._next_start:
            return []
        offset = self._next_start - self._buffer_start
        window = self._buffer[offset:].copy()
        if window.size == 0:
            return []
        chunk = AudioChunk(
            self._next_id,
            self._next_start,
            self._total_samples,
            window,
            self.sample_rate,
            captured_at=self.clock(),
        )
        self._next_id += 1
        self._next_start = self._total_samples
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = self._total_samples
        self.spool.push(chunk)
        return [chunk]

    # -------------------------------------------------------------- running
    def run(self, *, max_empty_reads: int = 3, timeout: float = 0.5) -> None:
        if self.source is None:
            raise RuntimeError("ContinuousCapture.run needs a capture source")
        empty = 0
        while not self._stop.is_set():
            data = self.source.read(self.frames_per_read, timeout=timeout)
            if data is not None and np.asarray(data).size:
                empty = 0
                self.feed(np.asarray(data, dtype=np.float32))
            else:
                empty += 1
                if max_empty_reads and empty >= max_empty_reads:
                    break
        self.finish()

    def start(self, *, max_empty_reads: int = 0, timeout: float = 0.5) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _target() -> None:
            try:
                self.run(max_empty_reads=max_empty_reads, timeout=timeout)
            except Exception as exc:
                logger.warning("capture loop stopped: %s", exc)

        self._thread = threading.Thread(target=_target, name="aw-capture")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


# --------------------------------------------------------------- streaming
class StreamingCapturePipeline:
    """LocalAgreement-2 front-end used by the GUI worker's streaming mode.

    The sliding buffer is capped at 30 s and re-decoded every ``update_interval``
    seconds (1-2 s).  Only the agreed prefix is committed; the un-agreed tail is
    exposed as :attr:`tentative_text` so the GUI can show it without counting a
    hit.  ``feed`` returns the ``StreamingUpdate`` objects produced by this
    push, which is what the worker forwards to ``chunk_ready``.
    """

    def __init__(
        self,
        transcribe: Callable[[np.ndarray], object],
        *,
        buffer_seconds: float = 30.0,
        update_interval: float = 1.5,
        sample_rate: int = TARGET_SAMPLE_RATE,
        clock: Callable[[], float] | None = None,
        agreement: int = 2,
    ) -> None:
        from .streaming import LocalAgreementStreamer, StreamingConfig

        self.config = StreamingConfig(
            buffer_seconds=min(30.0, max(1.0, float(buffer_seconds))),
            update_interval=max(0.1, min(2.0, float(update_interval))),
            agreement=max(1, int(agreement)),
            sample_rate=int(sample_rate),
        )
        self.streamer = LocalAgreementStreamer(
            transcribe, self.config, clock=clock or time.monotonic
        )
        self.sample_rate = int(sample_rate)
        self.updates: list = []
        self.samples_fed = 0

    @property
    def buffer_seconds(self) -> float:
        return self.streamer.buffer_seconds

    @property
    def committed_text(self) -> str:
        return self.streamer.committed_text

    @property
    def tentative_text(self) -> str:
        return self.streamer.tentative_text

    def current_buffer(self) -> np.ndarray:
        """Newest audio window (<= 30 s) for evidence clips."""
        return self.streamer.current_buffer()

    def feed(self, samples, *, now: float | None = None) -> list:
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.samples_fed += int(data.size)
        updates = self.streamer.push(data, now=now)
        self.updates.extend(updates)
        return updates

    def finish(self, *, now: float | None = None):
        update = self.streamer.flush(now=now)
        if update is not None:
            self.updates.append(update)
        return update


# -------------------------------------------------------------------- merging
@dataclass(frozen=True)
class MergedWord:
    word: str
    start: float
    end: float
    chunk_id: int
    probability: float | None = None


@dataclass(frozen=True)
class MergedSegment:
    chunk_id: int
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    words: tuple[MergedWord, ...] = ()
    hallucination_reason: str | None = None
    drop_reason: DropReason | None = None

    @property
    def suspected_hallucination(self) -> bool:
        return self.hallucination_reason is not None


@dataclass(frozen=True)
class RawTranscriptEntry:
    """One raw line: every model segment, never keyword-filtered."""

    chunk_id: int
    start: float
    end: float
    text: str = ""
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    segment_count: int = 1
    rms: float = 0.0
    hallucination_reason: str | None = None
    post_filter_count: int = 1
    drop_reason: DropReason | None = None

    def format(self) -> str:
        stamp = f"{self.start:8.3f}-{self.end:8.3f}s"
        if self.segment_count == 0:
            reason = f"  [drop: {self.drop_reason.format()}]" if self.drop_reason is not None else ""
            return (f"[chunk {self.chunk_id:04d} | {stamp}] (0 segments) "
                    f"rms={self.rms:.4f}{reason}")
        labels = []
        if self.hallucination_reason:
            labels.append(f"suspected hallucination: {self.hallucination_reason}")
        if self.drop_reason is not None:
            labels.append(f"drop: {self.drop_reason.format()}")
        label = f"  [{'; '.join(labels)}]" if labels else ""
        return (
            f"[chunk {self.chunk_id:04d} | {stamp}] {self.text}{label}  "
            f"(avg_logprob={_fmt(self.avg_logprob)}, "
            f"no_speech_prob={_fmt(self.no_speech_prob)}, "
            f"compression_ratio={_fmt(self.compression_ratio)}, "
            f"raw={self.segment_count}, post-filter={self.post_filter_count})"
        )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def chunk_rms(samples: np.ndarray) -> float:
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data))))


class TranscriptMerger:
    """Ordered merge with overlap de-duplication and raw transcript lines."""

    def __init__(self, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.segments: list[MergedSegment] = []
        self.raw_entries: list[RawTranscriptEntry] = []
        self._recent_words: deque[MergedWord] = deque(maxlen=200)
        self._loop_seen: set[str] = set()
        self._previous_chunk_end = 0.0
        self._last_chunk_id = -1

    @property
    def transcript(self) -> str:
        return clean_transcript(" ".join(segment.text for segment in self.segments))

    @property
    def raw_segment_total(self) -> int:
        return sum(entry.segment_count for entry in self.raw_entries)

    @property
    def post_filter_segment_total(self) -> int:
        return sum(entry.post_filter_count for entry in self.raw_entries)

    def add_result(
        self, chunk: AudioChunk, result: TranscriptionResult | Iterable
    ) -> list[MergedSegment]:
        if self._last_chunk_id >= 0 and chunk.chunk_id < self._last_chunk_id:
            raise ValueError("chunk results must be merged in order")
        self._last_chunk_id = chunk.chunk_id
        segments = tuple(getattr(result, "segments", ()) or ())
        # API engines return text without segment timestamps; keep that text in
        # the Raw transcript instead of falsely reporting "(0 segments)".
        if not segments and clean_transcript(getattr(result, "text", "")):
            segments = (
                SegmentResult(
                    start=0.0,
                    end=chunk.duration,
                    text=clean_transcript(getattr(result, "text", "")),
                ),
            )
        overlap_start = chunk.start_seconds
        overlap_end = self._previous_chunk_end
        new_segments: list[MergedSegment] = []

        if not segments:
            self.raw_entries.append(
                RawTranscriptEntry(
                    chunk_id=chunk.chunk_id,
                    start=chunk.start_seconds,
                    end=chunk.end_seconds,
                    segment_count=0,
                    rms=chunk_rms(chunk.samples),
                    post_filter_count=0,
                    drop_reason=DropReason("no_segments", "model returned no segments for this window"),
                )
            )
        for segment in segments:
            absolute_start = chunk.start_seconds + float(segment.start)
            absolute_end = chunk.start_seconds + float(segment.end)
            drop = getattr(segment, "drop_reason", None)
            is_loop = drop is not None and drop.rule == "loop"
            loop_key = normalise_text(segment.text) if is_loop else ""
            if is_loop and loop_key in self._loop_seen:
                self.raw_entries.append(self._raw_entry(chunk, segment, post_filter=0))
                continue
            if is_loop:
                self._loop_seen.add(loop_key)
            words = [
                MergedWord(
                    word=str(word.word),
                    start=chunk.start_seconds + float(word.start),
                    end=chunk.start_seconds + float(word.end),
                    chunk_id=chunk.chunk_id,
                    probability=word.probability,
                )
                for word in getattr(segment, "words", ()) or ()
            ]
            kept_words: list[MergedWord] = []
            for word in words:
                if (
                    overlap_end > overlap_start
                    and overlap_start <= word.start < overlap_end
                    and self._is_duplicate(word)
                ):
                    continue
                kept_words.append(word)
            if words and not kept_words:
                # The whole segment was the repeated tail of the previous
                # chunk; raw keeps the model line, merged text stays deduped.
                self.raw_entries.append(self._raw_entry(chunk, segment, segment_count=1, post_filter=1 if is_loop else None))
                continue
            if words:
                text = clean_transcript(" ".join(word.word for word in kept_words))
            else:
                text = clean_transcript(segment.text)
            merged = MergedSegment(
                chunk_id=chunk.chunk_id,
                start=absolute_start,
                end=absolute_end,
                text=text,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob,
                compression_ratio=segment.compression_ratio,
                words=tuple(kept_words),
                hallucination_reason=getattr(segment, "hallucination_reason", None),
                drop_reason=getattr(segment, "drop_reason", None),
            )
            if not text and not words:
                self.raw_entries.append(self._raw_entry(chunk, segment))
                continue
            self.segments.append(merged)
            self._recent_words.extend(kept_words)
            new_segments.append(merged)
            self.raw_entries.append(self._raw_entry(chunk, segment, post_filter=1 if is_loop else None))
        self._previous_chunk_end = max(self._previous_chunk_end, chunk.end_seconds)
        return new_segments

    def _is_duplicate(self, word: MergedWord) -> bool:
        target = normalise_text(word.word)
        if not target:
            return False
        for previous in reversed(self._recent_words):
            if abs(previous.start - word.start) >= DEDUP_WINDOW_SECONDS:
                continue
            if normalise_text(previous.word) == target:
                return True
        return False

    @staticmethod
    def _raw_entry(
        chunk: AudioChunk,
        segment: SegmentResult,
        *,
        segment_count: int = 1,
        text: str | None = None,
        post_filter: int | None = None,
    ) -> RawTranscriptEntry:
        reason = getattr(segment, "hallucination_reason", None)
        drop = getattr(segment, "drop_reason", None)
        return RawTranscriptEntry(
            chunk_id=chunk.chunk_id,
            start=chunk.start_seconds + float(segment.start),
            end=chunk.start_seconds + float(segment.end),
            text=clean_transcript(segment.text) if text is None else text,
            avg_logprob=segment.avg_logprob,
            no_speech_prob=segment.no_speech_prob,
            compression_ratio=segment.compression_ratio,
            segment_count=segment_count,
            rms=chunk_rms(chunk.samples),
            hallucination_reason=reason,
            post_filter_count=(post_filter if post_filter is not None else (0 if reason or (drop is not None and drop.rule in {"loop", "no_speech_prob", "avg_logprob", "compression_ratio"}) else segment_count)),
            drop_reason=drop,
        )


def format_behind(pending_seconds: float, pending_chunks: int) -> str:
    return (
        f"running behind {max(0.0, pending_seconds):.1f} s "
        f"({max(0, pending_chunks)} chunks waiting) — consider a smaller model "
        "or the int8 compute type"
    )


# ---------------------------------------------------------------- timing
@dataclass(frozen=True)
class ChunkTiming:
    """Per-chunk latency evidence (all values are ``time.monotonic``)."""

    chunk_id: int
    t_last_sample: float
    t_enqueued: float
    t_transcribe_start: float
    t_transcribe_end: float
    t_shown: float

    @property
    def latency(self) -> float:
        """End-to-end latency from last captured sample to GUI display."""
        return max(0.0, self.t_shown - self.t_last_sample)

    @property
    def queue_delay(self) -> float:
        return max(0.0, self.t_transcribe_start - self.t_enqueued)

    @property
    def processing_time(self) -> float:
        return max(0.0, self.t_transcribe_end - self.t_transcribe_start)

    def format(self) -> str:
        return (
            f"chunk {self.chunk_id}: latency {self.latency:.2f}s "
            f"(queue {self.queue_delay:.2f}s, model {self.processing_time:.2f}s)"
        )


# ---------------------------------------------------------- default folders
def default_raw_audio_dir(
    platform: str | None = None,
    environ: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Per-OS default location for saved raw audio (chosen by sys.platform)."""
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ
    home_path = Path(home).expanduser() if home is not None else Path.home()
    if platform.startswith("win"):
        base = environ.get("LOCALAPPDATA") or str(
            home_path / "AppData" / "Local"
        )
        return Path(base) / "audio-whisper" / "raw-audio"
    return home_path / ".local" / "share" / "audio-whisper" / "raw-audio"


def default_evidence_dir(
    platform: str | None = None,
    environ: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> Path:
    """Per-OS default location for keyword evidence clips."""
    return default_raw_audio_dir(platform, environ, home).parent / "evidence"


# ------------------------------------------------------------ evidence audio
class EvidenceRecorder:
    """Rolling audio buffer that saves a -3 s .. +3 s WAV per keyword match.

    Files are rotated by count and total byte size.  The buffer is bounded so a
    long listening session never grows without limit.
    """

    #: Hard cap for the rolling buffer (about 38 MB at 16 kHz mono float32).
    MAX_HISTORY_SECONDS = 600.0

    def __init__(
        self,
        directory: str | Path,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        pre_seconds: float = 3.0,
        post_seconds: float = 3.0,
        history_seconds: float | None = None,
        max_bytes: int = 64 * 1024 * 1024,
        max_files: int = 50,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.directory = Path(directory)
        self.sample_rate = int(sample_rate)
        self.pre_seconds = max(0.0, float(pre_seconds))
        self.post_seconds = max(0.0, float(post_seconds))
        self.max_bytes = max(1, int(max_bytes))
        self.max_files = max(1, int(max_files))
        self.clock = clock
        self.files: list[Path] = []
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0
        self._has_audio = False
        self._pending: list[tuple[int, int, str, int]] = []
        self._counter = 0
        minimum = self.pre_seconds + self.post_seconds + 2.0
        requested = minimum if history_seconds is None else float(history_seconds)
        self._set_history_seconds(max(minimum, requested))

    def _set_history_seconds(self, seconds: float) -> None:
        """Grow the buffer window so a whole chunk plus its clip margin fits."""
        seconds = min(max(0.0, float(seconds)), self.MAX_HISTORY_SECONDS)
        self.history_seconds = seconds
        self._max_history = int(round(seconds * self.sample_rate))

    def ensure_history_seconds(self, seconds: float) -> None:
        """Enlarge the rolling window (never shrink it) to cover a long chunk."""
        if float(seconds) > self.history_seconds:
            self._set_history_seconds(float(seconds))

    @property
    def buffered_seconds(self) -> float:
        return self._buffer.size / float(self.sample_rate)

    @property
    def buffer_start_sample(self) -> int:
        return int(self._buffer_start)

    @property
    def buffer_end_sample(self) -> int:
        return self._buffer_start + int(self._buffer.size)

    def append_chunk(self, chunk: AudioChunk) -> None:
        samples = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        # The GUI appends a complete chunk before transcription and only asks
        # for evidence after the match is known.  Keep the whole chunk plus the
        # clip margin, so a match early in a 30 s/60 s/120 s chunk still has its
        # -3 s pre-roll instead of being trimmed away first.
        self.ensure_history_seconds(
            samples.size / float(self.sample_rate)
            + self.pre_seconds
            + self.post_seconds
            + 2.0
        )
        start = int(chunk.start_sample)
        if not self._has_audio:
            self._buffer = samples.copy()
            self._buffer_start = start
            self._has_audio = True
        else:
            end = self.buffer_end_sample
            if start > end:
                self._buffer = np.concatenate(
                    (self._buffer, np.zeros(start - end, dtype=np.float32))
                )
            elif start < end:
                trim = min(end - start, samples.size)
                samples = samples[trim:]
                start += trim
            if samples.size:
                self._buffer = np.concatenate((self._buffer, samples))
        self._trim_history()
        self.flush_ready()

    def _trim_history(self) -> None:
        if self._buffer.size <= self._max_history:
            return
        drop = self._buffer.size - self._max_history
        self._buffer = self._buffer[drop:].copy()
        self._buffer_start += drop

    def request_match(self, center_sample: int, label: str = "match", chunk_id: int = 0) -> Path | None:
        start = int(center_sample) - int(round(self.pre_seconds * self.sample_rate))
        end = int(center_sample) + int(round(self.post_seconds * self.sample_rate))
        if end <= self.buffer_end_sample:
            return self.save_span(start, end, label=label, chunk_id=chunk_id)
        self._pending.append((start, end, label, chunk_id))
        return None

    def flush_ready(self) -> list[Path]:
        written: list[Path] = []
        remaining: list[tuple[int, int, str, int]] = []
        for start, end, label, chunk_id in self._pending:
            if end <= self.buffer_end_sample:
                path = self.save_span(start, end, label=label, chunk_id=chunk_id)
                if path is not None:
                    written.append(path)
            else:
                remaining.append((start, end, label, chunk_id))
        self._pending = remaining
        return written

    def flush_all(self) -> list[Path]:
        written: list[Path] = []
        for start, end, label, chunk_id in self._pending:
            path = self.save_span(start, end, label=label, chunk_id=chunk_id)
            if path is not None:
                written.append(path)
        self._pending.clear()
        return written

    def save_span(
        self, start_sample: int, end_sample: int, *, label: str = "match", chunk_id: int = 0
    ) -> Path | None:
        if end_sample <= start_sample or self._buffer.size == 0:
            return None
        start = max(int(start_sample), self._buffer_start)
        end = min(int(end_sample), self.buffer_end_sample)
        if end <= start:
            return None
        left = start - self._buffer_start
        right = end - self._buffer_start
        data = self._buffer[left:right]
        if data.size == 0:
            return None
        safe_label = re.sub(r"[^A-Za-z0-9_-]+", "-", str(label)).strip("-") or "match"
        self._counter += 1
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / (
            f"evidence-{self._counter:05d}-{safe_label}-"
            f"{start}-{end}.wav"
        )
        pcm = np.clip(data, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self.sample_rate)
            handle.writeframes(pcm.tobytes())
        self.files.append(path)
        self._rotate()
        return path

    def _rotate(self) -> None:
        while len(self.files) > self.max_files:
            oldest = self.files.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass
        while self.files and self._total_bytes() > self.max_bytes:
            oldest = self.files.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _total_bytes(self) -> int:
        total = 0
        for path in self.files:
            try:
                total += path.stat().st_size
            except OSError:
                pass
        return total



# --------------------------------------------------------------- raw audio
class RawAudioRecorder:
    """Rotating, size-limited WAV writer with start/end sample indices."""

    def __init__(
        self,
        directory: str | Path,
        *,
        sample_rate: int = TARGET_SAMPLE_RATE,
        max_bytes: int = 64 * 1024 * 1024,
        max_files: int = 20,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.max_bytes = max(1, int(max_bytes))
        self.max_files = max(1, int(max_files))
        self.files: list[Path] = []

    def write_chunk(self, chunk: AudioChunk) -> Path:
        path = self.directory / (
            f"chunk-{chunk.chunk_id:05d}-{chunk.start_sample}-{chunk.end_sample}.wav"
        )
        pcm = np.clip(np.asarray(chunk.samples, dtype=np.float32), -1.0, 1.0)
        pcm = (pcm * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self.sample_rate)
            handle.writeframes(pcm.tobytes())
        self.files.append(path)
        self._rotate()
        return path

    def _rotate(self) -> None:
        while len(self.files) > self.max_files:
            oldest = self.files.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass
        while self.files and self._total_bytes() > self.max_bytes:
            oldest = self.files.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _total_bytes(self) -> int:
        total = 0
        for path in self.files:
            try:
                total += path.stat().st_size
            except OSError:
                pass
        return total


# ------------------------------------------------------------- worker thread
class TranscriptionWorker:
    """Consume chunks in order; bounded parallel API transcription with retry."""

    def __init__(
        self,
        transcriber,
        spool: ChunkSpool,
        *,
        params: TranscribeParams | None = None,
        parallel: int = 3,
        api_mode: bool = False,
        max_retries: int = 2,
        on_result: Callable[[AudioChunk, object], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.transcriber = transcriber
        self.spool = spool
        self.params = params or TranscribeParams()
        self.parallel = max(1, int(parallel)) if api_mode else 1
        self.api_mode = bool(api_mode)
        self.max_retries = max(1, int(max_retries))
        self.on_result = on_result
        self.on_status = on_status
        self.on_error = on_error
        self.stop_event = stop_event or threading.Event()
        self.processed: list[int] = []
        self.failed: list[int] = []
        self._thread: threading.Thread | None = None

    def _transcribe(self, chunk: AudioChunk):
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.transcriber.transcribe(
                    chunk.samples, params=self.params
                )
            except Exception as exc:
                last_error = exc
            if self.on_status is not None:
                self.on_status(
                    f"Chunk {chunk.chunk_id}: retry {attempt + 1}/"
                    f"{self.max_retries - 1}"
                )
            time.sleep(0.05 * (attempt + 1))
        assert last_error is not None
        raise last_error

    def run(self) -> None:
        if self.parallel <= 1:
            self._run_sequential()
        else:
            self._run_parallel()

    def _run_sequential(self) -> None:
        while not self.stop_event.is_set():
            chunk = self.spool.pop_timeout(0.05)
            if chunk is None:
                if self.stop_event.is_set():
                    break
                continue
            try:
                result = self._transcribe(chunk)
            except Exception as exc:
                self.failed.append(chunk.chunk_id)
                if self.on_error is not None:
                    self.on_error(f"Chunk {chunk.chunk_id} failed: {exc}")
                continue
            self.processed.append(chunk.chunk_id)
            if self.on_result is not None:
                self.on_result(chunk, result)

    def _run_parallel(self) -> None:
        pending: deque = deque()
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            while (
                not self.stop_event.is_set()
                or self.spool.pending_chunks()
                or pending
            ):
                while (
                    len(pending) < self.parallel
                    and (
                        not self.stop_event.is_set()
                        or self.spool.pending_chunks()
                    )
                ):
                    chunk = self.spool.pop()
                    if chunk is None:
                        break
                    pending.append((chunk, pool.submit(self._transcribe, chunk)))
                if not pending:
                    time.sleep(0.01)
                    continue
                chunk, future = pending.popleft()
                try:
                    result = future.result()
                except Exception as exc:
                    self.failed.append(chunk.chunk_id)
                    if self.on_error is not None:
                        self.on_error(f"Chunk {chunk.chunk_id} failed: {exc}")
                    continue
                self.processed.append(chunk.chunk_id)
                if self.on_result is not None:
                    self.on_result(chunk, result)

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="aw-transcribe")
        self._thread.start()

    def join(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def drain(self) -> None:
        """Synchronously consume everything currently in the spool."""
        while self.spool.pending_chunks():
            chunk = self.spool.pop()
            if chunk is None:
                break
            try:
                result = self._transcribe(chunk)
            except Exception as exc:
                self.failed.append(chunk.chunk_id)
                if self.on_error is not None:
                    self.on_error(f"Chunk {chunk.chunk_id} failed: {exc}")
                continue
            self.processed.append(chunk.chunk_id)
            if self.on_result is not None:
                self.on_result(chunk, result)


__all__ = [
    "AudioChunk",
    "ChunkSpool",
    "ChunkTiming",
    "ContinuousCapture",
    "DEDUP_WINDOW_SECONDS",
    "EvidenceRecorder",
    "MergedSegment",
    "MergedWord",
    "RawAudioRecorder",
    "RawTranscriptEntry",
    "StreamingCapturePipeline",
    "TARGET_SAMPLE_RATE",
    "TranscribeParams",
    "TranscriptMerger",
    "TranscriptionWorker",
    "chunk_rms",
    "default_evidence_dir",
    "default_raw_audio_dir",
    "format_behind",
    "parse_temperature",
]
