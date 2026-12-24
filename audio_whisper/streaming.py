"""LocalAgreement-2 sliding-buffer streaming with absolute token coordinates.

Mission E wiring: committed/tentative text is matched by the shared matcher
owned by ``runtime.MissionERuntime`` (which applies ``feedback`` per-name
thresholds and approved aliases, ``multihyp`` learned costs and ``cascade``
grey-zone handling, and labels detections through ``two_streams`` before any
``calibration`` level thresholds are applied).
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_BUFFER_SECONDS = 30.0
DEFAULT_UPDATE_INTERVAL = 1.5
DEFAULT_AGREEMENT = 2
TOKEN_PERIOD_QUANTUM = 0.05
TranscribeCallable = Callable[[np.ndarray], object]

def _tokens(text): return [token for token in str(text or "").split() if token]

def _common_prefix(left, right):
    limit = min(len(left), len(right)); index = 0
    while index < limit and left[index] == right[index]: index += 1
    return index

def _text_of(result):
    if result is None: return ""
    if isinstance(result, str): return result
    if isinstance(result, (list, tuple)):
        parts = []
        for item in result: parts.append(item if isinstance(item, str) else str(getattr(item, "text", "") or ""))
        return " ".join(parts)
    return str(getattr(result, "text", "") or result)

def _iter_segments(result):
    if result is None or isinstance(result, (str, bytes)): return
    if isinstance(result, (list, tuple)):
        items = list(result)
        if any(isinstance(item, str) for item in items): return
        for item in items:
            segs = getattr(item, "segments", None)
            if segs is not None:
                for seg in segs: yield seg
            elif hasattr(item, "start") and hasattr(item, "end"):
                yield item
    else:
        segs = getattr(result, "segments", None)
        if segs is not None:
            for seg in segs: yield seg
        elif hasattr(result, "start") and hasattr(result, "end"):
            yield result

def _timestamped_tokens(result):
    segments = list(_iter_segments(result))
    if not segments: return None, None
    tokens = []; times = []
    for seg in segments:
        words = getattr(seg, "words", None)
        if words:
            for word in words:
                word_text = getattr(word, "word", getattr(word, "text", ""))
                parts = _tokens(word_text)
                start = float(getattr(word, "start", getattr(seg, "start", 0.0)))
                end = float(getattr(word, "end", getattr(seg, "end", start)))
                span = max(0.0, end - start)
                for k, part in enumerate(parts):
                    tokens.append(part); times.append(start + k * span / max(1, len(parts)))
        else:
            parts = _tokens(getattr(seg, "text", ""))
            start = float(getattr(seg, "start", 0.0)); end = float(getattr(seg, "end", start))
            span = max(0.0, end - start)
            for k, part in enumerate(parts):
                tokens.append(part); times.append(start + k * span / max(1, len(parts)))
    return tokens, times

@dataclass(frozen=True)
class StreamingConfig:
    buffer_seconds: float = DEFAULT_BUFFER_SECONDS
    update_interval: float = DEFAULT_UPDATE_INTERVAL
    agreement: int = DEFAULT_AGREEMENT
    sample_rate: int = DEFAULT_SAMPLE_RATE
    def __post_init__(self):
        if self.buffer_seconds <= 0: raise ValueError("buffer_seconds must be positive")
        if self.update_interval <= 0: raise ValueError("update_interval must be positive")
        if self.agreement < 1: raise ValueError("agreement must be >= 1")

@dataclass(frozen=True)
class StreamingUpdate:
    committed_new: str = ""
    committed_text: str = ""
    tentative: str = ""
    buffer_seconds: float = 0.0
    final: bool = False
    update_index: int = 0
    @property
    def committed_tokens(self): return self.committed_text.split()

class LocalAgreementStreamer:
    def __init__(self, transcribe, config=None, *, clock=time.monotonic):
        self.transcribe = transcribe; self.config = config or StreamingConfig(); self.clock = clock
        self._buffer = np.zeros(0, dtype=np.float32); self._committed = []
        self._previous = []; self._previous_times = []; self._previous_base = 0
        self._total_samples = 0
        self._first_seen = {}
        self._token_period = None
        self._last_update = 0.0; self._started = False; self._update_index = 0
    @property
    def buffer_seconds(self): return self._buffer.size / float(self.config.sample_rate)
    @property
    def buffer_start_seconds(self):
        return max(0, self._total_samples - self._buffer.size) / float(self.config.sample_rate)
    @property
    def buffer_end_seconds(self): return self._total_samples / float(self.config.sample_rate)
    @property
    def committed_text(self): return " ".join(self._committed).strip()
    @property
    def tentative_text(self):
        if not self._previous: return ""
        index = max(0, len(self._committed) - self._previous_base)
        return " ".join(self._previous[index:]).strip()
    def current_buffer(self): return self._buffer.copy()
    def _trim(self):
        maximum = int(self.config.buffer_seconds * self.config.sample_rate)
        if self._buffer.size > maximum:
            self._buffer = self._buffer[-maximum:]
    def _observe(self, end, count):
        # Learn the text-only token period while the window still starts at 0.
        if count < 1: return
        if self.buffer_start_seconds > 1e-9: return
        self._first_seen.setdefault(count, end)
    def _estimate_period(self):
        """Estimate the text-only token cadence from first appearances.

        The estimate is made while the window still starts at absolute zero and
        is then frozen.  It is only used for string/list-of-string ASR results;
        timestamped results use their own word times.
        """
        if self._token_period is not None: return self._token_period
        if not self._first_seen: return None
        points = sorted(self._first_seen.items())
        slope = None
        if len(points) >= 2:
            xs = [count for count, _ in points]; ys = [end for _, end in points]
            mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
            denom = sum((x - mx) ** 2 for x in xs)
            if denom:
                slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
        if slope is None or slope <= 0:
            count, end = points[-1]
            slope = end / count if count else TOKEN_PERIOD_QUANTUM
        quantum = TOKEN_PERIOD_QUANTUM
        self._token_period = max(quantum, round(slope / quantum) * quantum)
        return self._token_period
    def _hypothesis(self):
        result = self.transcribe(self._buffer.copy())
        timestamped, relative = _timestamped_tokens(result)
        start = self.buffer_start_seconds
        if timestamped is not None:
            return timestamped, [start + float(t) for t in relative], True
        tokens = _tokens(_text_of(result))
        count = len(tokens)
        self._observe(self.buffer_end_seconds, count)
        length = self.buffer_seconds
        if count:
            times = [start + (index + 0.5) * length / count for index in range(count)]
        else:
            times = []
        return tokens, times, False
    def _base_index(self, timestamped):
        start = self.buffer_start_seconds
        if start <= 1e-9: return 0
        if timestamped:
            if self._previous:
                before = sum(1 for t in self._previous_times if t < start - 1e-9)
                return min(self._previous_base + len(self._previous), self._previous_base + before)
            return len(self._committed)
        period = self._estimate_period()
        if period: return int(math.ceil(start / period - 1e-9))
        if self._previous:
            before = sum(1 for t in self._previous_times if t < start - 1e-9)
            return min(self._previous_base + len(self._previous), self._previous_base + before)
        return len(self._committed)
    def _update(self, *, force=False):
        hypothesis, times, timestamped = self._hypothesis()
        previous = self._previous
        prev_base = self._previous_base
        prev_end = prev_base + len(previous)
        base = self._base_index(timestamped)
        offset = max(0, min(len(previous), base - prev_base))
        common = _common_prefix(previous[offset:], hypothesis) if previous else 0
        committed = len(self._committed)
        committed_index = max(0, committed - base)
        if force:
            last = min(len(hypothesis), base + len(hypothesis) - base)
            new_tokens = hypothesis[committed_index:last]
        else:
            limit = min(prev_end, base + len(hypothesis), base + common)
            common = min(len(hypothesis), limit - base)
            new_tokens = hypothesis[committed_index:common] if common > committed_index else []
        self._committed.extend(new_tokens)
        self._previous = hypothesis; self._previous_times = times; self._previous_base = base
        self._started = True; self._update_index += 1
        return StreamingUpdate(committed_new=" ".join(new_tokens).strip(), committed_text=self.committed_text,
                               tentative=self.tentative_text if not force else "", buffer_seconds=self.buffer_seconds,
                               final=force, update_index=self._update_index)
    def push(self, samples, *, now=None, force=False):
        if isinstance(samples, (bytes, bytearray)): data = np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0
        else: data = np.asarray(samples, dtype=np.float32).reshape(-1)
        if data.size:
            self._buffer = np.concatenate((self._buffer, data)); self._total_samples += data.size
        self._trim(); moment = self.clock() if now is None else float(now)
        if not force and self._started and moment - self._last_update < self.config.update_interval: return []
        self._last_update = moment; return [self._update(force=force)]
    feed = push
    def flush(self, *, now=None):
        if self._buffer.size == 0: return None
        self._last_update = self.clock() if now is None else float(now); return self._update(force=True)
    def reset(self):
        self._buffer = np.zeros(0, dtype=np.float32); self._committed = []
        self._previous = []; self._previous_times = []; self._previous_base = 0
        self._total_samples = 0; self._first_seen = {}; self._token_period = None
        self._last_update = 0.0; self._started = False; self._update_index = 0

def match_committed(matcher, update): return matcher.find_matches(update.committed_new) if update.committed_new else []
def match_tentative(matcher, update): return matcher.find_matches(update.tentative) if update.tentative else []
def fixed_chunks(samples, chunk_seconds=10.0, sample_rate=DEFAULT_SAMPLE_RATE, *, overlap_seconds=0.5):
    data = np.asarray(samples, dtype=np.float32).reshape(-1); size = max(1, int(chunk_seconds * sample_rate))
    overlap = max(0, min(size - 1, int(overlap_seconds * sample_rate))); stride = max(1, size - overlap)
    return [data[start:start+size] for start in range(0, data.size, stride) if data[start:start+size].size]
class FixedChunkStreamer:
    def __init__(self, transcribe, *, chunk_seconds=10.0, sample_rate=DEFAULT_SAMPLE_RATE):
        self.transcribe = transcribe; self.chunk_seconds = float(chunk_seconds); self.sample_rate = int(sample_rate); self._buffer = np.zeros(0, dtype=np.float32)
    def push(self, samples):
        data = np.asarray(samples, dtype=np.float32).reshape(-1); self._buffer = np.concatenate((self._buffer, data))
        size = max(1, int(self.chunk_seconds * self.sample_rate)); updates = []
        while self._buffer.size >= size:
            chunk = self._buffer[:size]; self._buffer = self._buffer[size:]; text = _text_of(self.transcribe(chunk.copy())).strip()
            updates.append(StreamingUpdate(committed_new=text, committed_text=text, buffer_seconds=size/float(self.sample_rate), final=True, update_index=len(updates)))
        return updates
    def flush(self):
        if self._buffer.size == 0: return None
        chunk = self._buffer; self._buffer = np.zeros(0, dtype=np.float32); text = _text_of(self.transcribe(chunk.copy())).strip()
        return StreamingUpdate(committed_new=text, committed_text=text, buffer_seconds=chunk.size/float(self.sample_rate), final=True, update_index=1)
__all__ = ["DEFAULT_AGREEMENT", "DEFAULT_BUFFER_SECONDS", "DEFAULT_SAMPLE_RATE", "DEFAULT_UPDATE_INTERVAL", "FixedChunkStreamer", "LocalAgreementStreamer", "StreamingConfig", "StreamingUpdate", "fixed_chunks", "match_committed", "match_tentative"]
