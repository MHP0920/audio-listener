"""Two capture streams (system loopback + microphone) with de-duplication.

Every detection carries its source label (``loopback`` or ``mic``).  When the
same keyword is heard on both streams within a short window, only one event is
counted and both source labels are recorded on the merged detection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .matcher import KeywordMatcher, normalize

SOURCE_LOOPBACK = "loopback"
SOURCE_MIC = "mic"
SOURCES = (SOURCE_LOOPBACK, SOURCE_MIC)


@dataclass
class StreamDetection:
    keyword: str
    source: str
    timestamp: float
    text: str = ""
    score: float = 1.0
    matched_text: str = ""
    sources: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"unknown stream source {self.source!r}; expected one of {SOURCES}")
        if not self.sources:
            self.sources = (self.source,)

    @property
    def label(self) -> str:
        return "+".join(self.sources)

    def as_dict(self) -> dict[str, object]:
        return {
            "keyword": self.keyword,
            "source": self.source,
            "sources": list(self.sources),
            "label": self.label,
            "timestamp": float(self.timestamp),
            "text": self.text,
            "score": float(self.score),
            "matched_text": self.matched_text,
        }


class TwoStreamDeduplicator:
    """Merge cross-stream detections of the same event without double counting."""

    def __init__(
        self,
        *,
        dedupe_window_s: float = 2.0,
        similarity_threshold: float = 0.75,
    ) -> None:
        self.dedupe_window_s = float(dedupe_window_s)
        self.similarity_threshold = float(similarity_threshold)
        self.detections: list[StreamDetection] = []
        self.duplicates = 0
        self.accepted = 0
        # Set by add() when a cross-stream duplicate was merged into an
        # existing detection; runtime uses it to update the stats/CSV source
        # label without counting the event twice.
        self.last_merged: StreamDetection | None = None

    @staticmethod
    def _text_similarity(left: str, right: str) -> float:
        a = normalize(left)
        b = normalize(right)
        if not a or not b:
            return 1.0
        if a == b:
            return 1.0
        a_tokens, b_tokens = a.split(), b.split()
        if not a_tokens or not b_tokens:
            return 0.0
        overlap = len(set(a_tokens) & set(b_tokens))
        return overlap / float(max(len(a_tokens), len(b_tokens)))

    def add(
        self,
        detection: StreamDetection | None = None,
        *,
        keyword: str | None = None,
        source: str | None = None,
        timestamp: float | None = None,
        text: str = "",
        score: float = 1.0,
        matched_text: str = "",
    ) -> StreamDetection | None:
        self.last_merged = None
        if detection is None:
            if keyword is None or source is None or timestamp is None:
                raise ValueError("keyword, source and timestamp are required")
            detection = StreamDetection(
                keyword=str(keyword),
                source=str(source),
                timestamp=float(timestamp),
                text=str(text or ""),
                score=float(score),
                matched_text=str(matched_text or ""),
            )
        if detection.source not in SOURCES:
            raise ValueError(f"unknown stream source {detection.source!r}")
        key = normalize(detection.keyword)
        for existing in self.detections:
            # De-duplication is CROSS-STREAM ONLY: a repeat of the same
            # keyword from a source already present on an existing detection
            # is a separate utterance and must be kept.
            if detection.source in existing.sources:
                continue
            if normalize(existing.keyword) != key:
                continue
            if abs(float(existing.timestamp) - float(detection.timestamp)) > self.dedupe_window_s:
                continue
            similarity = self._text_similarity(existing.text, detection.text)
            if similarity + 1e-12 < self.similarity_threshold:
                continue
            existing.sources = tuple(existing.sources) + (detection.source,)
            if float(detection.score) > float(existing.score):
                existing.score = float(detection.score)
                existing.matched_text = detection.matched_text or existing.matched_text
            self.duplicates += 1
            self.last_merged = existing
            return None
        self.detections.append(detection)
        self.accepted += 1
        return detection

    def feed(
        self,
        source: str,
        keyword: str,
        timestamp: float,
        *,
        text: str = "",
        score: float = 1.0,
        matched_text: str = "",
    ) -> StreamDetection | None:
        return self.add(
            source=source,
            keyword=keyword,
            timestamp=timestamp,
            text=text,
            score=score,
            matched_text=matched_text,
        )

    def feed_transcript(
        self,
        source: str,
        transcript: str,
        *,
        timestamp: float,
        matcher: KeywordMatcher,
        sample_rate: int = 16000,
    ) -> list[StreamDetection]:
        accepted: list[StreamDetection] = []
        for match in matcher.find_matches(transcript):
            offset = (match.start / float(sample_rate)) if match.start >= 0 else 0.0
            detection = self.add(
                source=source,
                keyword=match.keyword,
                timestamp=float(timestamp) + offset,
                text=transcript,
                score=float(match.similarity),
                matched_text=match.matched_text,
            )
            if detection is not None:
                accepted.append(detection)
        return accepted

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for detection in self.detections:
            result[detection.keyword] = result.get(detection.keyword, 0) + 1
        return result

    def by_source(self, source: str) -> list[StreamDetection]:
        if source not in SOURCES:
            raise ValueError(f"unknown stream source {source!r}")
        return [item for item in self.detections if source in item.sources]

    def reset(self) -> None:
        self.detections = []
        self.duplicates = 0
        self.accepted = 0


def deduplicate_detections(
    detections: Iterable[StreamDetection],
    *,
    dedupe_window_s: float = 2.0,
    similarity_threshold: float = 0.75,
) -> list[StreamDetection]:
    deduper = TwoStreamDeduplicator(
        dedupe_window_s=dedupe_window_s,
        similarity_threshold=similarity_threshold,
    )
    for detection in detections:
        deduper.add(detection)
    return deduper.detections


__all__ = [
    "SOURCE_LOOPBACK",
    "SOURCE_MIC",
    "SOURCES",
    "StreamDetection",
    "TwoStreamDeduplicator",
    "deduplicate_detections",
]
