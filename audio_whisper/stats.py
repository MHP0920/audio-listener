"""Detection statistics and CSV export."""

from __future__ import annotations

import csv
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable

CSV_COLUMNS = ("timestamp", "keyword", "similarity", "text", "session")
# Backward-compatible opt-in export: the legacy 5 columns keep their exact
# order and meaning; Mission E source label + timing metrics are appended.
CSV_COLUMNS_WITH_SOURCE = CSV_COLUMNS + (
    "source",
    "level",
    "rtf",
    "stage_rtf",
    "rss_delta_mb",
    "end_to_end_latency_s",
)


@dataclass(frozen=True)
class Detection:
    timestamp: str
    keyword: str
    similarity: float
    text: str
    session: str
    matched_text: str = ""
    span_start: int = -1
    span_end: int = -1
    evidence_path: str = ""
    level: str = ""
    sources: tuple[tuple[str, float], ...] = ()
    source: str = ""
    rtf: float | None = None
    stage_rtf: tuple[tuple[str, float], ...] = ()
    rss_delta_mb: float | None = None
    end_to_end_latency_s: float | None = None

    def as_row(self) -> list[str]:
        return [
            self.timestamp,
            self.keyword,
            f"{self.similarity:.4f}",
            self.text,
            self.session,
        ]

    def as_row_with_source(self) -> list[str]:
        stage_text = ";".join(
            f"{name}={float(value):.6f}" for name, value in self.stage_rtf
        )
        return self.as_row() + [
            self.source,
            self.level,
            "" if self.rtf is None else f"{float(self.rtf):.6f}",
            stage_text,
            "" if self.rss_delta_mb is None else f"{float(self.rss_delta_mb):.3f}",
            (
                ""
                if self.end_to_end_latency_s is None
                else f"{float(self.end_to_end_latency_s):.6f}"
            ),
        ]


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class StatsTracker:
    """Keep detections overall and per listening session.

    A session is one run of the listener.  Counts and similarity values are
    thread-safe because detections can arrive from the transcription worker.
    """

    def __init__(self, session: str = "Session 1") -> None:
        self._lock = threading.RLock()
        self._session = session
        self._session_number = 1
        self._session_recorded = False
        self._detections: list[Detection] = []

    # --------------------------------------------------------------- sessions
    @property
    def session(self) -> str:
        with self._lock:
            return self._session

    @property
    def sessions(self) -> list[str]:
        with self._lock:
            seen: list[str] = []
            for detection in self._detections:
                if detection.session not in seen:
                    seen.append(detection.session)
            if self._session not in seen:
                seen.append(self._session)
            return seen

    def start_session(self, name: str | None = None) -> str:
        with self._lock:
            if name:
                self._session = name
            elif self._session_recorded:
                self._session_number += 1
                self._session = f"Session {self._session_number}"
            self._session_recorded = False
            return self._session

    # -------------------------------------------------------------- recording
    def _detection(
        self,
        keyword: str,
        similarity: float,
        text: str,
        *,
        timestamp: str | None,
        session: str | None,
        matched_text: str,
        span_start: int,
        span_end: int,
        evidence_path: str,
        level: str,
        sources: dict[str, float] | None,
        source: str = "",
        rtf: float | None = None,
        stage_rtf: dict[str, float] | None = None,
        rss_delta_mb: float | None = None,
        end_to_end_latency_s: float | None = None,
    ) -> Detection:
        return Detection(
            timestamp=timestamp or _timestamp(),
            keyword=keyword,
            similarity=float(similarity),
            text=text,
            session=session or self._session,
            matched_text=matched_text,
            span_start=span_start,
            span_end=span_end,
            evidence_path=evidence_path,
            level=level,
            sources=tuple(sorted((sources or {}).items())),
            source=str(source or ""),
            rtf=None if rtf is None else float(rtf),
            stage_rtf=tuple(
                (str(name), float(value))
                for name, value in sorted((stage_rtf or {}).items())
                if value is not None
            ),
            rss_delta_mb=None if rss_delta_mb is None else float(rss_delta_mb),
            end_to_end_latency_s=(
                None
                if end_to_end_latency_s is None
                else float(end_to_end_latency_s)
            ),
        )

    def record(
        self,
        keyword: str,
        similarity: float,
        text: str,
        timestamp: str | None = None,
        session: str | None = None,
        *,
        matched_text: str = "",
        span_start: int = -1,
        span_end: int = -1,
        evidence_path: str = "",
        level: str = "",
        sources: dict[str, float] | None = None,
        source: str = "",
        rtf: float | None = None,
        stage_rtf: dict[str, float] | None = None,
        rss_delta_mb: float | None = None,
        end_to_end_latency_s: float | None = None,
    ) -> Detection:
        with self._lock:
            detection = self._detection(
                keyword,
                similarity,
                text,
                timestamp=timestamp,
                session=session,
                matched_text=matched_text,
                span_start=span_start,
                span_end=span_end,
                evidence_path=evidence_path,
                level=level,
                sources=sources,
                source=source,
                rtf=rtf,
                stage_rtf=stage_rtf,
                rss_delta_mb=rss_delta_mb,
                end_to_end_latency_s=end_to_end_latency_s,
            )
            self._detections.append(detection)
            self._session_recorded = True
            return detection

    def preview(
        self,
        keyword: str,
        similarity: float,
        text: str,
        timestamp: str | None = None,
        session: str | None = None,
        *,
        matched_text: str = "",
        span_start: int = -1,
        span_end: int = -1,
        evidence_path: str = "",
        level: str = "",
        sources: dict[str, float] | None = None,
        source: str = "",
        rtf: float | None = None,
        stage_rtf: dict[str, float] | None = None,
        rss_delta_mb: float | None = None,
        end_to_end_latency_s: float | None = None,
    ) -> Detection:
        """Build a detection row without counting it as a hit.

        Used for ``bỏ qua`` (ignored) and non-alerting grey-zone rows: they
        must stay visible in the matches table and per-source scores while
        never inflating bell/CSV/statistics counts.
        """
        with self._lock:
            return self._detection(
                keyword,
                similarity,
                text,
                timestamp=timestamp,
                session=session,
                matched_text=matched_text,
                span_start=span_start,
                span_end=span_end,
                evidence_path=evidence_path,
                level=level,
                sources=sources,
                source=source,
                rtf=rtf,
                stage_rtf=stage_rtf,
                rss_delta_mb=rss_delta_mb,
                end_to_end_latency_s=end_to_end_latency_s,
            )

    def clear(self) -> None:
        with self._lock:
            self._detections.clear()

    @property
    def detections(self) -> list[Detection]:
        with self._lock:
            return list(self._detections)

    def __len__(self) -> int:
        with self._lock:
            return len(self._detections)

    # ----------------------------------------------------------------- charts
    def overall_counts(self) -> dict[str, int]:
        """Keyword -> count across all sessions (stable first-seen order)."""
        with self._lock:
            counts: OrderedDict[str, int] = OrderedDict()
            for detection in self._detections:
                counts[detection.keyword] = counts.get(detection.keyword, 0) + 1
            return dict(counts)

    def session_counts(self, session: str | None = None) -> dict[str, int]:
        target = session or self.session
        with self._lock:
            counts: OrderedDict[str, int] = OrderedDict()
            for detection in self._detections:
                if detection.session == target:
                    counts[detection.keyword] = counts.get(detection.keyword, 0) + 1
            return dict(counts)

    def counts_by_session(self) -> dict[str, dict[str, int]]:
        with self._lock:
            result: OrderedDict[str, dict[str, int]] = OrderedDict()
            for detection in self._detections:
                bucket = result.setdefault(detection.session, OrderedDict())
                bucket[detection.keyword] = bucket.get(detection.keyword, 0) + 1
            return {name: dict(values) for name, values in result.items()}

    def similarities(self, keyword: str | None = None) -> list[float]:
        with self._lock:
            return [
                detection.similarity
                for detection in self._detections
                if keyword is None or detection.keyword == keyword
            ]

    def similarity_by_keyword(self) -> dict[str, list[float]]:
        with self._lock:
            result: OrderedDict[str, list[float]] = OrderedDict()
            for detection in self._detections:
                result.setdefault(detection.keyword, []).append(detection.similarity)
            return dict(result)

    def records(self) -> Iterable[Detection]:
        return self.detections

    def update_detection(self, detection: Detection, **changes) -> Detection:
        """Replace a stored detection by identity (used for cross-stream merges)."""
        with self._lock:
            for index, current in enumerate(self._detections):
                if current is detection:
                    updated = replace(current, **changes)
                    self._detections[index] = updated
                    return updated
        return detection

    # -------------------------------------------------------------------- CSV
    def export_csv(
        self,
        path: str | Path,
        *,
        include_source: bool = False,
    ) -> Path:
        """Write all detections to *path*.

        The default keeps the legacy five columns exactly (backward
        compatible).  ``include_source=True`` appends the source label,
        level, RTF per stage, RSS delta and end-to-end latency columns.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            detections = list(self._detections)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            columns = CSV_COLUMNS_WITH_SOURCE if include_source else CSV_COLUMNS
            writer.writerow(columns)
            for detection in detections:
                writer.writerow(
                    detection.as_row_with_source()
                    if include_source
                    else detection.as_row()
                )
        return destination

    def export_csv_with_source(self, path: str | Path) -> Path:
        return self.export_csv(path, include_source=True)

    def summary(self) -> str:
        counts = self.overall_counts()
        if not counts:
            return "No detections yet."
        parts = [f"{keyword}: {count}" for keyword, count in counts.items()]
        return f"{len(self)} detections — " + ", ".join(parts)


__all__ = [
    "CSV_COLUMNS",
    "CSV_COLUMNS_WITH_SOURCE",
    "Detection",
    "StatsTracker",
]
