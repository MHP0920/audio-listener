"""Local user feedback store, per-name threshold adjustment and alias approval.

Uses SQLite at an injectable path (``tmp_path`` in tests, the user data
directory in the application).  No network access and no telemetry are used.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable

from .matcher import KeywordSpec, make_keyword_spec

DEFAULT_BASE_THRESHOLD = 0.80
THRESHOLD_MIN = 0.55
THRESHOLD_MAX = 0.99
INCORRECT_STEP = 0.03
CORRECT_STEP = 0.015


class FeedbackStore:
    """SQLite-backed feedback, thresholds and alias review queue."""

    def __init__(self, path: str | Path = ":memory:", *, clock: Callable[[], float] = time.time):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            self.path = str(Path(self.path).expanduser())
        self.clock = clock
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    keyword TEXT NOT NULL,
                    level TEXT NOT NULL DEFAULT '',
                    score REAL NOT NULL DEFAULT 0.0,
                    matched_text TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    correct INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS thresholds (
                    keyword TEXT PRIMARY KEY,
                    base_threshold REAL NOT NULL,
                    adjusted_threshold REAL NOT NULL,
                    correct_count INTEGER NOT NULL DEFAULT 0,
                    incorrect_count INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aliases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    keyword TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    evidence TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(keyword, alias)
                );
                """
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "FeedbackStore":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _clamp(self, value: float) -> float:
        return round(min(THRESHOLD_MAX, max(THRESHOLD_MIN, float(value))), 6)

    def _recompute(self, keyword: str, base: float | None = None) -> float:
        row = self._connection.execute(
            "SELECT * FROM thresholds WHERE keyword = ?", (keyword,)
        ).fetchone()
        if row is None:
            effective_base = DEFAULT_BASE_THRESHOLD if base is None else float(base)
            correct = incorrect = 0
        else:
            effective_base = float(row["base_threshold"]) if base is None else float(base)
            correct = int(row["correct_count"])
            incorrect = int(row["incorrect_count"])
        adjusted = self._clamp(
            effective_base + INCORRECT_STEP * incorrect - CORRECT_STEP * correct
        )
        self._connection.execute(
            """
            INSERT INTO thresholds(keyword, base_threshold, adjusted_threshold,
                                   correct_count, incorrect_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(keyword) DO UPDATE SET
                base_threshold=excluded.base_threshold,
                adjusted_threshold=excluded.adjusted_threshold,
                correct_count=excluded.correct_count,
                incorrect_count=excluded.incorrect_count,
                updated_at=excluded.updated_at
            """,
            (keyword, effective_base, adjusted, correct, incorrect, float(self.clock())),
        )
        self._connection.commit()
        return adjusted

    def set_base_threshold(self, keyword: str, threshold: float) -> float:
        with self._lock:
            return self._recompute(keyword, base=float(threshold))

    def record_feedback(
        self,
        keyword: str,
        *,
        correct: bool,
        level: str = "",
        score: float = 0.0,
        matched_text: str = "",
        source: str = "",
        timestamp: float | None = None,
    ) -> int:
        """Store one correct/incorrect click and adjust the per-name threshold."""
        clean_keyword = str(keyword or "").strip()
        if not clean_keyword:
            raise ValueError("keyword must not be empty")
        when = float(self.clock() if timestamp is None else timestamp)
        with self._lock:
            cursor = self._connection.execute(
                """
                INSERT INTO feedback(created_at, keyword, level, score, matched_text, source, correct)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (when, clean_keyword, str(level or ""), float(score), str(matched_text or ""),
                 str(source or ""), 1 if correct else 0),
            )
            row = self._connection.execute(
                "SELECT * FROM thresholds WHERE keyword = ?", (clean_keyword,)
            ).fetchone()
            base = float(row["base_threshold"]) if row else DEFAULT_BASE_THRESHOLD
            correct_count = (int(row["correct_count"]) if row else 0) + (1 if correct else 0)
            incorrect_count = (int(row["incorrect_count"]) if row else 0) + (0 if correct else 1)
            adjusted = self._clamp(
                base + INCORRECT_STEP * incorrect_count - CORRECT_STEP * correct_count
            )
            self._connection.execute(
                """
                INSERT INTO thresholds(keyword, base_threshold, adjusted_threshold,
                                       correct_count, incorrect_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(keyword) DO UPDATE SET
                    adjusted_threshold=excluded.adjusted_threshold,
                    correct_count=excluded.correct_count,
                    incorrect_count=excluded.incorrect_count,
                    updated_at=excluded.updated_at
                """,
                (clean_keyword, base, adjusted, correct_count, incorrect_count, when),
            )
            self._connection.commit()
            return int(cursor.lastrowid)

    def record_correct(self, keyword: str, **kwargs) -> int:
        return self.record_feedback(keyword, correct=True, **kwargs)

    def record_incorrect(self, keyword: str, **kwargs) -> int:
        return self.record_feedback(keyword, correct=False, **kwargs)

    def threshold_for(self, keyword: str, default: float = DEFAULT_BASE_THRESHOLD) -> float:
        with self._lock:
            row = self._connection.execute(
                "SELECT adjusted_threshold FROM thresholds WHERE keyword = ?", (str(keyword),)
            ).fetchone()
            return float(row["adjusted_threshold"]) if row else float(default)

    def adjusted_threshold(self, keyword: str) -> float | None:
        """Return the persisted adjusted threshold, or ``None`` without feedback."""
        with self._lock:
            row = self._connection.execute(
                "SELECT adjusted_threshold FROM thresholds WHERE keyword = ?", (str(keyword),)
            ).fetchone()
            return float(row["adjusted_threshold"]) if row else None

    def feedback_counts(self, keyword: str | None = None) -> dict[str, int]:
        with self._lock:
            if keyword is None:
                row = self._connection.execute(
                    "SELECT COALESCE(SUM(correct),0) AS correct, "
                    "COALESCE(SUM(1-correct),0) AS incorrect FROM feedback"
                ).fetchone()
            else:
                row = self._connection.execute(
                    "SELECT COALESCE(SUM(correct),0) AS correct, "
                    "COALESCE(SUM(1-correct),0) AS incorrect FROM feedback WHERE keyword = ?",
                    (str(keyword),),
                ).fetchone()
            return {"correct": int(row["correct"]), "incorrect": int(row["incorrect"])}

    def feedback_rows(self, keyword: str | None = None) -> list[dict[str, object]]:
        with self._lock:
            if keyword is None:
                rows = self._connection.execute("SELECT * FROM feedback ORDER BY id").fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM feedback WHERE keyword = ? ORDER BY id", (str(keyword),)
                ).fetchall()
            return [dict(row) for row in rows]

    def propose_alias(self, keyword: str, alias: str, *, evidence: str = "") -> str:
        clean_keyword = str(keyword or "").strip()
        clean_alias = str(alias or "").strip()
        if not clean_keyword or not clean_alias:
            raise ValueError("keyword and alias must not be empty")
        now = float(self.clock())
        with self._lock:
            existing = self._connection.execute(
                "SELECT status FROM aliases WHERE keyword = ? AND alias = ?",
                (clean_keyword, clean_alias),
            ).fetchone()
            if existing is not None:
                return str(existing["status"])
            self._connection.execute(
                """
                INSERT INTO aliases(keyword, alias, status, evidence, created_at, updated_at)
                VALUES (?, ?, 'pending', ?, ?, ?)
                """,
                (clean_keyword, clean_alias, str(evidence or ""), now, now),
            )
            self._connection.commit()
            return "pending"

    def _set_alias_status(self, keyword: str, alias: str, status: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "UPDATE aliases SET status = ?, updated_at = ? WHERE keyword = ? AND alias = ?",
                (status, float(self.clock()), str(keyword), str(alias)),
            )
            self._connection.commit()
            return cursor.rowcount > 0

    def approve_alias(self, keyword: str, alias: str) -> bool:
        return self._set_alias_status(keyword, alias, "approved")

    def reject_alias(self, keyword: str, alias: str) -> bool:
        return self._set_alias_status(keyword, alias, "rejected")

    def review_alias(self, keyword: str, alias: str, *, approve: bool) -> bool:
        return self.approve_alias(keyword, alias) if approve else self.reject_alias(keyword, alias)

    def aliases_for(self, keyword: str, *, status: str | None = "approved") -> list[str]:
        with self._lock:
            if status is None:
                rows = self._connection.execute(
                    "SELECT alias FROM aliases WHERE keyword = ? ORDER BY id",
                    (str(keyword),),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT alias FROM aliases WHERE keyword = ? AND status = ? ORDER BY id",
                    (str(keyword), str(status)),
                ).fetchall()
            return [str(row["alias"]) for row in rows]

    def approved_aliases(self, keyword: str | None = None) -> dict[str, list[str]] | list[str]:
        with self._lock:
            if keyword is not None:
                return self.aliases_for(keyword, status="approved")
            rows = self._connection.execute(
                "SELECT keyword, alias FROM aliases WHERE status = 'approved' ORDER BY keyword, id"
            ).fetchall()
            result: dict[str, list[str]] = {}
            for row in rows:
                result.setdefault(str(row["keyword"]), []).append(str(row["alias"]))
            return result

    def pending_aliases(self) -> list[dict[str, object]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT keyword, alias, evidence, created_at FROM aliases WHERE status = 'pending' ORDER BY id"
            ).fetchall()
            return [dict(row) for row in rows]

    def spec_with_feedback(self, keyword: str | KeywordSpec) -> KeywordSpec:
        spec = make_keyword_spec(keyword)
        approved = self.aliases_for(spec.text, status="approved")
        merged = list(spec.aliases)
        for alias in approved:
            if alias not in merged:
                merged.append(alias)
        threshold = self.threshold_for(spec.text, spec.threshold or DEFAULT_BASE_THRESHOLD)
        return KeywordSpec(
            text=spec.text,
            aliases=tuple(merged),
            partial_syllables=spec.partial_syllables,
            partial_mode=spec.partial_mode,
            proper_name=spec.proper_name,
            threshold=threshold,
            is_proper_name=spec.is_proper_name,
        )

    def summary(self) -> dict[str, object]:
        with self._lock:
            thresholds = {
                str(row["keyword"]): {
                    "base_threshold": float(row["base_threshold"]),
                    "adjusted_threshold": float(row["adjusted_threshold"]),
                    "correct_count": int(row["correct_count"]),
                    "incorrect_count": int(row["incorrect_count"]),
                }
                for row in self._connection.execute("SELECT * FROM thresholds ORDER BY keyword").fetchall()
            }
            aliases = [
                {
                    "keyword": str(row["keyword"]),
                    "alias": str(row["alias"]),
                    "status": str(row["status"]),
                    "evidence": str(row["evidence"]),
                }
                for row in self._connection.execute("SELECT * FROM aliases ORDER BY keyword, id").fetchall()
            ]
            return {
                "path": self.path,
                "feedback": self.feedback_rows(),
                "thresholds": thresholds,
                "aliases": aliases,
            }

    def export_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return target


__all__ = [
    "CORRECT_STEP",
    "DEFAULT_BASE_THRESHOLD",
    "FeedbackStore",
    "INCORRECT_STEP",
    "THRESHOLD_MAX",
    "THRESHOLD_MIN",
]
