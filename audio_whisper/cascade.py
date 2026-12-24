"""Light-first cascade with grey-zone escalation (Mission E, item 7).

The light model runs first.  The heavy model and optional third-party STT are
called only when the light score falls in the grey zone ``[grey_low, grey_high)``.
RTF, RSS and end-to-end latency are recorded as numbers; a missing heavy model
or missing API keys is reported explicitly instead of being simulated as real.
"""
from __future__ import annotations

try:                          # POSIX only; on Windows peak RSS is simply reported as None
    import resource
except ImportError:
    resource = None
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

from .calibration import (
    DEFAULT_LEVEL_THRESHOLDS,
    VERDICT_CONFIRMED,
    VERDICT_IGNORED,
    VERDICT_POSSIBLE,
)
from .matcher import DEFAULT_THRESHOLD, KeywordMatcher, normalize


def _current_rss_mb() -> float | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return None
    return round(float(usage) / 1024.0, 3)


def _as_text(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, (list, tuple)):
        parts = []
        for item in result:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "text"):
                parts.append(str(getattr(item, "text") or ""))
        return " ".join(part for part in parts if part).strip()
    if hasattr(result, "text"):
        return str(getattr(result, "text") or "")
    return str(result)


@dataclass
class CascadeConfig:
    grey_low: float = 0.60
    grey_high: float = 0.85
    threshold: float = DEFAULT_THRESHOLD
    use_third_party: bool = False
    third_party_threshold: float | None = None
    # Optional per-level overrides (e.g. calibrated thresholds from
    # calibration.py).  When omitted the default grey zone [0.60, 0.85) is
    # kept unchanged so Mission D behaviour is preserved.
    level_thresholds: Mapping[str, float] | None = None
    confirmed_threshold: float | None = None
    possible_threshold: float | None = None

    def _level_override(self, level: str) -> float | None:
        if level == VERDICT_CONFIRMED and self.confirmed_threshold is not None:
            return float(self.confirmed_threshold)
        if level == VERDICT_POSSIBLE and self.possible_threshold is not None:
            return float(self.possible_threshold)
        if self.level_thresholds:
            value = self.level_thresholds.get(level)
            if isinstance(value, Mapping):
                value = value.get("threshold")
            if value is not None:
                return float(value)
        return None

    def effective_thresholds(self) -> dict[str, float]:
        confirm = self._level_override(VERDICT_CONFIRMED)
        possible = self._level_override(VERDICT_POSSIBLE)
        return {
            VERDICT_CONFIRMED: float(self.grey_high if confirm is None else confirm),
            VERDICT_POSSIBLE: float(self.grey_low if possible is None else possible),
        }


@dataclass
class StageResult:
    stage: str
    text: str
    score: float
    latency_s: float
    rtf: float | None = None
    rss_mb: float | None = None
    note: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "text": self.text,
            "score": round(float(self.score), 6),
            "latency_s": round(float(self.latency_s), 6),
            "rtf": None if self.rtf is None else round(float(self.rtf), 6),
            "rss_mb": self.rss_mb,
            "note": self.note,
        }


@dataclass
class CascadeResult:
    text: str
    score: float
    level: str
    escalated: bool
    final_source: str
    stages: list[StageResult] = field(default_factory=list)
    metrics: dict[str, object] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "score": round(float(self.score), 6),
            "level": self.level,
            "escalated": bool(self.escalated),
            "final_source": self.final_source,
            "stages": [stage.as_dict() for stage in self.stages],
            "metrics": dict(self.metrics),
            "notes": list(self.notes),
        }


class Cascade:
    """Run the light model, escalate only in the grey zone."""

    def __init__(
        self,
        light_transcriber,
        heavy_transcriber=None,
        *,
        third_party_verifier=None,
        keywords: str | Iterable[str] | None = None,
        matcher: KeywordMatcher | None = None,
        config: CascadeConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.light_transcriber = light_transcriber
        self.heavy_transcriber = heavy_transcriber
        self.third_party_verifier = third_party_verifier
        self.config = config or CascadeConfig()
        self.clock = clock
        if matcher is not None:
            self.matcher = matcher
            self.keywords = list(matcher.keywords)
        else:
            self.keywords = list(keywords or [])
            self.matcher = KeywordMatcher(self.keywords, threshold=self.config.threshold)

    def _call(self, transcriber, samples, sample_rate: int) -> str:
        if transcriber is None:
            raise ValueError("transcriber is not configured")
        if hasattr(transcriber, "transcribe"):
            return _as_text(transcriber.transcribe(samples))
        if callable(transcriber):
            return _as_text(transcriber(samples))
        raise TypeError("transcriber must be callable or provide transcribe(samples)")

    def _name_threshold(self, keyword: str) -> float | None:
        target = normalize(keyword)
        for spec in getattr(self.matcher, "specs", ()) or ():
            if normalize(getattr(spec, "text", "")) != target:
                continue
            threshold = getattr(spec, "threshold", None)
            if threshold is not None:
                return float(threshold)
            return None
        return None

    def _accept(self, match) -> bool:
        similarity = float(match.similarity)
        threshold = self._name_threshold(getattr(match, "keyword", ""))
        if threshold is not None and similarity + 1e-12 < threshold:
            return False
        # A matcher threshold stricter than the cascade confirm boundary is a
        # real rejection, not something a fresh low-threshold matcher may
        # override.  Thresholds at/below the cascade boundary keep the default
        # grey-zone scoring unchanged.
        confirm = self.config.effective_thresholds()[VERDICT_CONFIRMED]
        matcher_threshold = getattr(self.matcher, "threshold", None)
        if matcher_threshold is not None:
            matcher_threshold = float(matcher_threshold)
            if matcher_threshold > confirm and similarity + 1e-12 < matcher_threshold:
                return False
        return True

    def _score(self, text: str, keywords: Sequence[str] | None = None) -> float:
        """Score *text* with the injected matcher (never a fresh matcher).

        Aliases, learned substitution costs, thresholds and per-name
        thresholds all come from ``self.matcher``.  ``floor=0.0`` requests the
        raw best score from the matcher; Cascade's own grey-zone thresholds
        decide the level.  If ``keywords`` differs from the matcher keywords,
        only matches for the requested names are considered.
        """
        transcript = str(text or "")
        if not self.keywords:
            # Matcher without keywords keeps the original non-empty-text rule.
            return 1.0 if transcript.strip() else 0.0
        requested = list(keywords) if keywords is not None else list(self.keywords)
        requested_norm = {normalize(name) for name in requested if normalize(name)}
        known_norm = {normalize(name) for name in self.keywords if normalize(name)}
        if keywords is not None and requested_norm != known_norm:
            matches = self.matcher.find_matches(transcript, floor=0.0)
            filtered = [
                match
                for match in matches
                if normalize(getattr(match, "keyword", "")) in requested_norm
                and self._accept(match)
            ]
            return float(max((match.similarity for match in filtered), default=0.0))
        best = self.matcher.best_match(transcript, floor=0.0)
        if best is None or not self._accept(best):
            return 0.0
        return float(best.similarity)

    def run(
        self,
        samples,
        *,
        sample_rate: int = 16000,
        keywords: Sequence[str] | None = None,
        audio_seconds: float | None = None,
    ) -> CascadeResult:
        audio = samples
        duration = (
            float(audio_seconds)
            if audio_seconds is not None
            else (float(getattr(audio, "size", len(audio) if hasattr(audio, "__len__") else 0)) / float(sample_rate))
        )
        names = list(keywords or self.keywords)
        stages: list[StageResult] = []
        notes: list[str] = []
        started = float(self.clock())
        rss = _current_rss_mb()

        light_started = float(self.clock())
        light_text = self._call(self.light_transcriber, audio, sample_rate)
        light_latency = max(0.0, float(self.clock()) - light_started)
        light_score = self._score(light_text, names)
        stages.append(
            StageResult(
                stage="light",
                text=light_text,
                score=light_score,
                latency_s=light_latency,
                rtf=(light_latency / duration) if duration > 0 else None,
                rss_mb=rss,
            )
        )
        level_thresholds = self.config.effective_thresholds()
        grey_high = level_thresholds[VERDICT_CONFIRMED]
        grey_low = level_thresholds[VERDICT_POSSIBLE]
        high = float(
            self.config.third_party_threshold
            if self.config.third_party_threshold is not None
            else grey_high
        )
        final_text = light_text
        final_score = light_score
        final_source = "light"
        escalated = False

        in_grey = (light_score + 1e-12 >= grey_low) and (light_score + 1e-12 < grey_high)
        if light_score + 1e-12 >= grey_high:
            level = VERDICT_CONFIRMED
        elif light_score + 1e-12 < grey_low:
            level = VERDICT_IGNORED
        else:
            level = VERDICT_POSSIBLE
            if self.heavy_transcriber is not None:
                escalated = True
                heavy_started = float(self.clock())
                heavy_text = self._call(self.heavy_transcriber, audio, sample_rate)
                heavy_latency = max(0.0, float(self.clock()) - heavy_started)
                heavy_score = self._score(heavy_text, names)
                stages.append(
                    StageResult(
                        stage="heavy",
                        text=heavy_text,
                        score=heavy_score,
                        latency_s=heavy_latency,
                        rtf=(heavy_latency / duration) if duration > 0 else None,
                        rss_mb=_current_rss_mb(),
                    )
                )
                final_text, final_score, final_source = heavy_text, heavy_score, "heavy"
                if heavy_score + 1e-12 >= grey_high:
                    level = VERDICT_CONFIRMED
                    in_grey = False
                elif heavy_score + 1e-12 < grey_low:
                    level = VERDICT_IGNORED
                    in_grey = False
                else:
                    level = VERDICT_POSSIBLE
                    in_grey = True
            else:
                notes.append("heavy model not configured: grey-zone escalation NOT MEASURED")
            if in_grey and self.config.use_third_party:
                if self.third_party_verifier is None:
                    notes.append("third-party STT not configured: NOT MEASURED")
                else:
                    escalated = True
                    third_started = float(self.clock())
                    outcome = self.third_party_verifier.verify(
                        audio,
                        sample_rate=sample_rate,
                        local_score=final_score,
                        threshold=high,
                        phrases=names,
                    )
                    third_latency = max(0.0, float(self.clock()) - third_started)
                    outcome_text = str(getattr(outcome, "text", "") or "")
                    if outcome_text:
                        third_score = self._score(outcome_text, names)
                    else:
                        third_score = float(getattr(outcome, "fused_score", 0.0) or 0.0)
                    stages.append(
                        StageResult(
                            stage="third_party",
                            text="",
                            score=third_score,
                            latency_s=third_latency,
                            rtf=(third_latency / duration) if duration > 0 else None,
                            rss_mb=_current_rss_mb(),
                            note=str(getattr(outcome, "reason", "") or ""),
                        )
                    )
                    if getattr(outcome, "verdict", "") in {VERDICT_CONFIRMED, VERDICT_POSSIBLE, VERDICT_IGNORED}:
                        level = str(outcome.verdict)
                    if third_score > final_score:
                        final_score = third_score
                        final_source = "third_party"
            elif in_grey:
                notes.append("third-party STT disabled: NOT MEASURED")

        total_latency = max(0.0, float(self.clock()) - started)
        metrics = {
            "audio_seconds": round(duration, 6),
            "light_rtf": None if duration <= 0 else round(light_latency / duration, 6),
            "end_to_end_latency_s": round(total_latency, 6),
            "total_rtf": None if duration <= 0 else round(total_latency / duration, 6),
            "rss_mb": _current_rss_mb(),
            "heavy_called": any(stage.stage == "heavy" for stage in stages),
            "third_party_called": any(stage.stage == "third_party" for stage in stages),
        }
        return CascadeResult(
            text=final_text,
            score=final_score,
            level=level,
            escalated=escalated,
            final_source=final_source,
            stages=stages,
            metrics=metrics,
            notes=notes,
        )


__all__ = [
    "Cascade",
    "CascadeConfig",
    "CascadeResult",
    "DEFAULT_LEVEL_THRESHOLDS",
    "StageResult",
]
