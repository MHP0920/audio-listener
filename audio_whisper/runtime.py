"""Mission E runtime wiring: one shared state object for the real app.

``MissionERuntime`` (aliased ``MissionEState``) owns the single
:class:`feedback.FeedbackStore`, the persisted calibration model, learned
confusion costs, per-name thresholds and approved aliases.  ``build_matcher()``
creates ONE :class:`matcher.KeywordMatcher` and hands that exact instance to
:class:`cascade.Cascade`; nothing in this module or in ``cascade.py`` ever
builds a fresh hard-coded-threshold matcher during scoring.

``score_transcript(text, source)`` is the single detection entry point used by
the GUI for both the ``loopback`` and ``mic`` streams:

* candidate matches come from the shared matcher (or the multi-hypothesis
  confusion matcher when the ``multihyp_learned`` feature flag is ON);
* the light cascade runs first and heavy/provider STT is called only inside
  the configured grey zone ``[possible_threshold, confirm_threshold)``;
* calibrated probabilities/thresholds map scores to ``xác nhận`` /
  ``có thể`` / ``bỏ qua`` when the ``calibration`` flag is ON; otherwise the
  documented Mission D default thresholds (identity mapping) are used;
* every detection goes through :class:`two_streams.TwoStreamDeduplicator`
  with its ``loopback``/``mic`` label; a cross-stream duplicate is merged into
  the existing event and updates that event's stats source label instead of
  double-counting;
* per-stage RTF, RSS delta (``cascade._current_rss_mb``) and end-to-end
  latency are attached to the returned detection and the stats/CSV row.

Defaults when artifacts are missing are explicit: feedback goes to a SQLite
file under the existing local user-data directory, the calibration artifact is
read from ``eval/mission_e/results/baseline_vs_new.json`` when present and
falls back to an identity calibrator with the Mission D thresholds, and
learned costs fall back to ``multihyp.uniform_costs`` (reported by
``costs_learned=False``).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import calibration, cascade, feature_flags, feedback, multihyp, two_streams
from .capture_pipeline import default_evidence_dir
from .matcher import (
    DEFAULT_THRESHOLD,
    VERDICT_CONFIRMED,
    VERDICT_IGNORED,
    VERDICT_POSSIBLE,
    KeywordMatcher,
    MatchDecision,
    KeywordSpec,
    normalize,
    parse_keyword_specs,
    verdict_for,
)
from .stats import StatsTracker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_JSON = (
    PROJECT_ROOT / "eval" / "mission_e" / "results" / "baseline_vs_new.json"
)
IDENTITY_FALLBACK_NOTE = (
    "calibration artifact absent/unreadable: using documented identity mapping "
    "with Mission D threshold defaults (0.85 confirm / 0.60 possible)"
)


def default_feedback_path() -> Path:
    """SQLite feedback store under the existing local user-data directory."""
    env = os.environ.get("AUDIO_WHISPER_FEEDBACK_PATH")
    if env:
        return Path(env).expanduser()
    return Path(default_evidence_dir()).parent / "feedback.sqlite3"


def default_calibration_path() -> Path:
    env = os.environ.get("AUDIO_WHISPER_CALIBRATION_JSON")
    if env:
        return Path(env).expanduser()
    return DEFAULT_CALIBRATION_JSON


@dataclass
class RuntimeDetection:
    """One deduplicated detection returned by ``MissionERuntime``."""

    keyword: str
    similarity: float
    text: str
    matched_text: str = ""
    level: str = VERDICT_IGNORED
    source: str = ""
    sources: tuple[str, ...] = ()
    label: str = ""
    timestamp: float = 0.0
    is_new: bool = True
    accepted: bool = True
    counted: bool = False
    matched_alias: str = ""
    match_type: str = "full"
    run_syllables: str = ""
    start: int = -1
    end: int = -1
    stage_rtf: dict[str, float] = field(default_factory=dict)
    rss_delta_mb: float | None = None
    end_to_end_latency_s: float = 0.0
    probability: float | None = None
    escalated: bool = False
    final_source: str = "light"
    stats_detection: object = None
    stream_detection: object = None
    match: object = None
    provider_outcome: object = None

    @property
    def score(self) -> float:
        return float(self.similarity)

    def as_dict(self) -> dict[str, object]:
        return {
            "keyword": self.keyword,
            "similarity": float(self.similarity),
            "text": self.text,
            "matched_text": self.matched_text,
            "level": self.level,
            "source": self.source,
            "sources": list(self.sources),
            "label": self.label,
            "timestamp": float(self.timestamp),
            "is_new": bool(self.is_new),
            "accepted": bool(self.accepted),
            "counted": bool(self.counted),
            "matched_alias": self.matched_alias,
            "match_type": self.match_type,
            "stage_rtf": dict(self.stage_rtf),
            "rss_delta_mb": self.rss_delta_mb,
            "end_to_end_latency_s": float(self.end_to_end_latency_s),
            "probability": self.probability,
            "escalated": bool(self.escalated),
            "final_source": self.final_source,
        }


class MissionERuntime:
    """Shared Mission E runtime state consumed by app/gui/pipeline."""

    def __init__(
        self,
        *,
        keywords: str | Iterable | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        feedback_path: str | os.PathLike[str] | None = None,
        feedback_store: feedback.FeedbackStore | None = None,
        calibration_path: str | os.PathLike[str] | None = None,
        costs_path: str | os.PathLike[str] | None = None,
        stats: StatsTracker | None = None,
        heavy_transcriber=None,
        third_party_verifier=None,
        use_third_party: bool | None = None,
        confirm_threshold: float = 0.85,
        possible_threshold: float = 0.60,
        grey_low: float | None = None,
        grey_high: float | None = None,
        candidate_floor: float | None = None,
        dedupe_window_s: float = 2.0,
        flags: Mapping[str, object] | None = None,
        clock: Callable[[], float] = time.time,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.clock = clock
        self.monotonic = monotonic_clock
        self.flags = flags if flags is not None else feature_flags.MISSION_E_DEFAULTS
        self.multihyp_enabled = self._flag_enabled("multihyp_learned")
        self.calibration_enabled = self._flag_enabled("calibration")
        self.acoustic_kws_enabled = self._flag_enabled("acoustic_kws")
        self.alias_boosted_enabled = self._flag_enabled("alias_boosted")

        self.global_threshold = float(threshold)
        self.confirm_threshold = float(confirm_threshold)
        self.possible_threshold = float(possible_threshold)
        self.grey_low = (
            float(possible_threshold if grey_low is None else grey_low)
        )
        self.grey_high = (
            float(confirm_threshold if grey_high is None else grey_high)
        )
        self.candidate_floor = float(
            min(self.possible_threshold, self.grey_low)
            if candidate_floor is None
            else candidate_floor
        )
        self.count_possible = False

        self._owns_feedback = feedback_store is None
        self.feedback_note = ""
        if feedback_store is not None:
            self.feedback = feedback_store
        else:
            path = Path(feedback_path) if feedback_path is not None else default_feedback_path()
            try:
                self.feedback = feedback.FeedbackStore(path)
            except Exception as exc:  # pragma: no cover - defensive fallback
                self.feedback_note = f"feedback sqlite unavailable ({exc}); using memory store"
                self.feedback = feedback.FeedbackStore(":memory:")

        self.stats = stats if stats is not None else StatsTracker()

        self.confusion_costs = multihyp.load_confusion_costs(
            costs_path, search=costs_path is None
        )
        self.learned_costs_path = (
            self.confusion_costs.source_path
            or (str(costs_path) if costs_path is not None else "")
        )
        self.costs_learned = bool(self.confusion_costs.learned)

        self.calibration_source = ""
        self.calibration_loaded = False
        cal_path = (
            Path(calibration_path)
            if calibration_path is not None
            else default_calibration_path()
        )
        loaded_model, cal_note = calibration.load_calibration_model(cal_path)
        if loaded_model is not None:
            self.calibration_loaded = True
            self.calibration_source = cal_note
            thresholds = {
                VERDICT_CONFIRMED: float(
                    loaded_model.thresholds.get(
                        VERDICT_CONFIRMED, self.confirm_threshold
                    )
                ),
                VERDICT_POSSIBLE: float(
                    loaded_model.thresholds.get(
                        VERDICT_POSSIBLE, self.possible_threshold
                    )
                ),
            }
            self.calibration_model = calibration.CalibrationModel(
                calibrator=loaded_model.calibrator,
                thresholds=thresholds,
                target_precision=dict(loaded_model.target_precision),
                details=dict(loaded_model.details),
            )
        else:
            self.calibration_source = cal_note or IDENTITY_FALLBACK_NOTE
            self.calibration_model = calibration.CalibrationModel(
                calibrator=calibration.IdentityCalibrator(),
                thresholds={
                    VERDICT_CONFIRMED: self.confirm_threshold,
                    VERDICT_POSSIBLE: self.possible_threshold,
                },
                target_precision=dict(calibration.DEFAULT_TARGET_PRECISION),
                details={
                    "fallback": "identity/default",
                    "reason": self.calibration_source,
                },
            )

        self.heavy_transcriber = heavy_transcriber
        self.third_party_verifier = third_party_verifier
        self.use_third_party = (
            bool(third_party_verifier is not None)
            if use_third_party is None
            else bool(use_third_party)
        )
        self.deduper = two_streams.TwoStreamDeduplicator(
            dedupe_window_s=float(dedupe_window_s)
        )
        self._keywords_input: object = keywords if keywords is not None else ""
        self.matcher: KeywordMatcher | None = None
        self.multi_matcher: multihyp.MultiHypothesisMatcher | None = None
        self.cascade: cascade.Cascade | None = None
        self._active_text = ""
        self._stream_stats: dict[int, object] = {}
        self.last_merged: two_streams.StreamDetection | None = None
        self.build_matcher()

    # ----------------------------------------------------------- flags/loaders
    @staticmethod
    def _entry_enabled(entry: object) -> bool:
        if isinstance(entry, Mapping):
            return bool(entry.get("enabled_by_default", False))
        return bool(entry)

    def _flag_enabled(self, name: str) -> bool:
        if isinstance(self.flags, Mapping):
            return self._entry_enabled(self.flags.get(name, {}))
        return feature_flags.enabled(name)

    def _ensure_matcher(self) -> KeywordMatcher:
        if self.matcher is None:
            self.build_matcher()
        assert self.matcher is not None
        return self.matcher

    def _light_call(self, _samples) -> str:
        return self._active_text

    # --------------------------------------------------------------- matcher
    def _feedback_specs(self) -> list[KeywordSpec]:
        parsed = parse_keyword_specs(self._keywords_input)
        specs: list[KeywordSpec] = []
        for spec in parsed:
            merged = list(spec.aliases)
            try:
                approved = self.feedback.aliases_for(spec.text, status="approved")
            except Exception:
                approved = []
            for alias in approved:
                if alias not in merged:
                    merged.append(alias)
            threshold = spec.threshold
            try:
                adjusted = self.feedback.adjusted_threshold(spec.text)
            except Exception:
                adjusted = None
            if adjusted is not None:
                threshold = float(adjusted)
            specs.append(
                KeywordSpec(
                    text=spec.text,
                    aliases=tuple(merged),
                    partial_syllables=spec.partial_syllables,
                    partial_mode=spec.partial_mode,
                    proper_name=spec.proper_name,
                    threshold=threshold,
                    is_proper_name=spec.is_proper_name,
                )
            )
        return specs

    def build_matcher(self) -> KeywordMatcher:
        """Create ONE shared KeywordMatcher and pass it into Cascade."""
        specs = self._feedback_specs()
        matcher = KeywordMatcher(specs=specs, threshold=self.global_threshold)
        self.matcher = matcher
        if self.multihyp_enabled:
            self.multi_matcher = multihyp.MultiHypothesisMatcher(
                specs=specs,
                threshold=self.global_threshold,
                costs=self.confusion_costs,
            )
        else:
            self.multi_matcher = None
        self.cascade = cascade.Cascade(
            self._light_call,
            self.heavy_transcriber,
            third_party_verifier=self.third_party_verifier,
            keywords=matcher.keywords,
            matcher=matcher,
            config=cascade.CascadeConfig(
                grey_low=self.grey_low,
                grey_high=self.grey_high,
                threshold=self.global_threshold,
                use_third_party=self.use_third_party,
                level_thresholds={
                    VERDICT_CONFIRMED: self.confirm_threshold,
                    VERDICT_POSSIBLE: self.possible_threshold,
                },
            ),
        )
        return matcher

    def configure(
        self,
        keywords: str | Iterable | None = None,
        *,
        threshold: float | None = None,
        confirm_threshold: float | None = None,
        possible_threshold: float | None = None,
        grey_low: float | None = None,
        grey_high: float | None = None,
        candidate_floor: float | None = None,
    ) -> KeywordMatcher:
        """Update keyword specs/thresholds and rebuild the single matcher."""
        if keywords is not None:
            self._keywords_input = keywords
        if threshold is not None:
            self.global_threshold = float(threshold)
        if confirm_threshold is not None:
            self.confirm_threshold = float(confirm_threshold)
        if possible_threshold is not None:
            self.possible_threshold = float(possible_threshold)
        self.grey_low = float(
            self.possible_threshold if grey_low is None else grey_low
        )
        self.grey_high = float(
            self.confirm_threshold if grey_high is None else grey_high
        )
        self.candidate_floor = float(
            min(self.possible_threshold, self.grey_low)
            if candidate_floor is None
            else candidate_floor
        )
        return self.build_matcher()

    def configure_keywords(
        self, keywords: str | Iterable | None, threshold: float | None = None
    ) -> KeywordMatcher:
        return self.configure(keywords, threshold=threshold)

    def set_heavy_transcriber(self, transcriber) -> None:
        self.heavy_transcriber = transcriber
        self.build_matcher()

    def set_third_party_verifier(self, verifier, *, enabled: bool = True) -> None:
        self.third_party_verifier = verifier
        self.use_third_party = bool(enabled and verifier is not None)
        self.build_matcher()

    def attach_stats(self, stats: StatsTracker) -> StatsTracker:
        self.stats = stats
        self._stream_stats.clear()
        return self.stats

    # --------------------------------------------------------------- feedback
    def record_feedback(
        self,
        keyword: str,
        *,
        correct: bool,
        level: str = "",
        score: float = 0.0,
        matched_text: str = "",
        source: str = "",
    ) -> int:
        row_id = self.feedback.record_feedback(
            keyword,
            correct=bool(correct),
            level=level,
            score=score,
            matched_text=matched_text,
            source=source,
        )
        self.build_matcher()
        return row_id

    def record_correct(self, keyword: str, **kwargs) -> int:
        return self.record_feedback(keyword, correct=True, **kwargs)

    def record_incorrect(self, keyword: str, **kwargs) -> int:
        return self.record_feedback(keyword, correct=False, **kwargs)

    def threshold_for(self, keyword: str, default: float = 0.80) -> float:
        return self.feedback.threshold_for(keyword, default)

    def propose_alias(self, keyword: str, alias: str, *, evidence: str = "") -> str:
        status = self.feedback.propose_alias(keyword, alias, evidence=evidence)
        self.build_matcher()
        return status

    def approve_alias(self, keyword: str, alias: str) -> bool:
        changed = self.feedback.approve_alias(keyword, alias)
        self.build_matcher()
        return changed

    def reject_alias(self, keyword: str, alias: str) -> bool:
        changed = self.feedback.reject_alias(keyword, alias)
        self.build_matcher()
        return changed

    def pending_aliases(self) -> list[dict[str, object]]:
        return self.feedback.pending_aliases()

    def approved_aliases(self, keyword: str | None = None):
        return self.feedback.approved_aliases(keyword)

    # -------------------------------------------------------------- detection
    def _level_for_score(self, score: float) -> str:
        if self.calibration_enabled:
            try:
                return self.calibration_model.level(float(score))
            except Exception:
                pass
        return verdict_for(
            float(score),
            confirm_threshold=self.confirm_threshold,
            possible_threshold=self.possible_threshold,
        )

    def _probability_for_score(self, score: float) -> float | None:
        if not self.calibration_enabled:
            return None
        try:
            return float(self.calibration_model.probability(float(score)))
        except Exception:
            return None

    def _name_threshold(self, keyword: str) -> float | None:
        target = normalize(keyword)
        matcher = self._ensure_matcher()
        for spec in getattr(matcher, "specs", ()) or ():
            if normalize(getattr(spec, "text", "")) != target:
                continue
            threshold = getattr(spec, "threshold", None)
            return None if threshold is None else float(threshold)
        return None

    def _threshold_rejects(self, keyword: str, score: float) -> bool:
        """Apply per-name feedback thresholds and a strict global threshold."""
        threshold = self._name_threshold(keyword)
        if threshold is not None and score + 1e-12 < threshold:
            return True
        matcher = self._ensure_matcher()
        matcher_threshold = getattr(matcher, "threshold", None)
        if matcher_threshold is not None:
            matcher_threshold = float(matcher_threshold)
            if (
                matcher_threshold > self.confirm_threshold
                and score + 1e-12 < matcher_threshold
            ):
                return True
        return False

    def _find_candidates(self, text, search_text: str):
        if self.multihyp_enabled and self.multi_matcher is not None:
            hypotheses = list(text) if isinstance(text, (list, tuple)) else [search_text]
            grey_floor = min(self.global_threshold, self.candidate_floor)
            return self.multi_matcher.find_matches(hypotheses, threshold=grey_floor)
        matcher = self._ensure_matcher()
        return matcher.find_matches(search_text, floor=self.candidate_floor)

    def score_transcript(
        self,
        text,
        source: str,
        *,
        timestamp: float | None = None,
        chunk=None,
        audio=None,
        sample_rate: int = 16000,
        audio_seconds: float | None = None,
        display_text: str | None = None,
        skip_before: int = 0,
        verify_callback: Callable | None = None,
        count_possible: bool | None = None,
        evidence_resolver: Callable | None = None,
        session: str | None = None,
    ) -> list[RuntimeDetection]:
        """Score a transcript for ``loopback``/``mic`` and de-duplicate it."""
        if source not in two_streams.SOURCES:
            raise ValueError(
                f"source must be one of {two_streams.SOURCES}, got {source!r}"
            )
        if isinstance(text, (list, tuple)):
            hypotheses = [str(item) for item in text]
            search_text = " ".join(item for item in hypotheses if item).strip()
        else:
            search_text = str(text or "")
            hypotheses = None
        if not search_text.strip():
            return []
        shown_text = str(display_text if display_text is not None else search_text).strip()
        if not shown_text:
            shown_text = search_text.strip()
        started_mono = float(self.monotonic())
        rss_start = cascade._current_rss_mb()
        when = float(self.clock() if timestamp is None else timestamp)
        count_ok = self.count_possible if count_possible is None else bool(count_possible)
        matches = list(self._find_candidates(text, search_text))
        results: list[RuntimeDetection] = []

        escalation_configured = bool(
            self.heavy_transcriber is not None
            or (self.use_third_party and self.third_party_verifier is not None)
            or verify_callback is not None
        )
        for match in matches:
            match_start = int(getattr(match, "start", -1))
            match_end = int(getattr(match, "end", -1))
            if skip_before and match_end > 0 and match_end <= skip_before:
                continue
            base_score = float(getattr(match, "similarity", 0.0))
            keyword = str(getattr(match, "keyword", ""))
            rejected_by_threshold = self._threshold_rejects(keyword, base_score)
            if rejected_by_threshold:
                base_score = 0.0
            level = self._level_for_score(base_score)
            final_score = base_score
            final_source = "light"
            escalated = False
            stage_rtf: dict[str, float] = {}
            provider_outcome = None
            sources: dict[str, float] = {"local": round(base_score, 6)}
            notes: list[str] = []
            cascade_result = None

            needs_cascade = bool(
                not rejected_by_threshold
                and (chunk is not None or audio is not None or escalation_configured)
                and self.cascade is not None
            )
            if needs_cascade:
                samples = None
                if chunk is not None and hasattr(chunk, "samples"):
                    samples = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
                elif audio is not None:
                    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
                if samples is None:
                    samples = np.zeros(1600, dtype=np.float32)
                duration = audio_seconds
                if duration is None:
                    if chunk is not None and hasattr(chunk, "duration"):
                        duration = float(chunk.duration)
                    elif sample_rate and samples.size:
                        duration = samples.size / float(sample_rate)
                    else:
                        duration = None
                self._active_text = search_text
                self.cascade.heavy_transcriber = self.heavy_transcriber
                self.cascade.third_party_verifier = self.third_party_verifier
                self.cascade.config.use_third_party = self.use_third_party
                cascade_result = self.cascade.run(
                    samples,
                    sample_rate=sample_rate,
                    keywords=[keyword],
                    audio_seconds=duration,
                )
                stage_rtf = {
                    stage.stage: round(float(stage.rtf), 6)
                    for stage in cascade_result.stages
                    if stage.rtf is not None
                }
                escalated = bool(cascade_result.escalated)
                final_source = str(cascade_result.final_source or "light")
                notes = list(cascade_result.notes)
                if escalated:
                    # Escalated stages (heavy/provider) re-scored the audio;
                    # otherwise keep this occurrence's own score so repeated
                    # occurrences in one transcript keep their own levels.
                    final_score = float(cascade_result.score)
                    if self.calibration_enabled:
                        level = self._level_for_score(final_score)
                    else:
                        level = str(cascade_result.level)
                else:
                    final_score = base_score
                    level = self._level_for_score(base_score)
            if level == VERDICT_POSSIBLE and verify_callback is not None:
                decision = MatchDecision(
                    keyword=keyword,
                    level=level,
                    score=round(final_score, 6),
                    sources=dict(sources),
                    match=match,
                )
                provider_outcome = verify_callback(match, decision)
                if provider_outcome is not None and bool(
                    getattr(provider_outcome, "attempted", False)
                ):
                    outcome_level = str(getattr(provider_outcome, "verdict", "") or "")
                    if outcome_level in {
                        VERDICT_CONFIRMED,
                        VERDICT_POSSIBLE,
                        VERDICT_IGNORED,
                    }:
                        level = outcome_level
                    outcome_sources = getattr(provider_outcome, "sources", None)
                    if isinstance(outcome_sources, Mapping) and outcome_sources:
                        sources = {
                            str(name): round(float(value), 6)
                            for name, value in outcome_sources.items()
                        }
                    for item in getattr(provider_outcome, "results", ()) or ():
                        if not bool(getattr(item, "ok", True)):
                            sources[
                                f"{getattr(item, 'provider', 'provider')} (failed)"
                            ] = 0.0

            counted = level == VERDICT_CONFIRMED or (
                level == VERDICT_POSSIBLE and count_ok
            )
            span_start = max(0, match_start - skip_before) if match_start >= 0 else -1
            span_end = max(0, match_end - skip_before) if match_end >= 0 else -1
            offset = (
                match_start / float(sample_rate)
                if match_start >= 0 and sample_rate
                else 0.0
            )
            detection_ts = when + offset
            stream = self.deduper.add(
                source=source,
                keyword=keyword,
                timestamp=detection_ts,
                text=shown_text,
                score=round(final_score, 6),
                matched_text=str(getattr(match, "matched_text", "") or ""),
            )
            if stream is None:
                merged = self.deduper.last_merged
                self.last_merged = merged
                reported = merged if merged is not None else self.deduper.detections[-1]
                updated_stats = None
                old_stats = self._stream_stats.get(id(reported))
                if old_stats is not None:
                    updated_stats = self.stats.update_detection(
                        old_stats,
                        source=reported.label,
                        similarity=round(float(reported.score), 6),
                    )
                    self._stream_stats[id(reported)] = updated_stats
                results.append(
                    RuntimeDetection(
                        keyword=keyword,
                        similarity=round(float(reported.score), 6),
                        text=shown_text,
                        matched_text=reported.matched_text,
                        level=level,
                        source=reported.label,
                        sources=tuple(reported.sources),
                        label=reported.label,
                        timestamp=float(reported.timestamp),
                        is_new=False,
                        accepted=False,
                        counted=False,
                        matched_alias=str(getattr(match, "matched_alias", "") or ""),
                        match_type=str(getattr(match, "match_type", "full") or "full"),
                        run_syllables=str(getattr(match, "run_syllables", "") or ""),
                        start=match_start,
                        end=match_end,
                        stage_rtf=dict(stage_rtf),
                        rss_delta_mb=self._rss_delta(rss_start),
                        end_to_end_latency_s=max(0.0, float(self.monotonic()) - started_mono),
                        probability=self._probability_for_score(final_score),
                        escalated=escalated,
                        final_source=final_source,
                        stats_detection=updated_stats,
                        stream_detection=reported,
                        match=match,
                        provider_outcome=provider_outcome,
                    )
                )
                continue

            rss_delta = self._rss_delta(rss_start)
            elapsed = max(0.0, float(self.monotonic()) - started_mono)
            duration_value = float(audio_seconds) if audio_seconds is not None else None
            if duration_value is None and chunk is not None and hasattr(chunk, "duration"):
                duration_value = float(chunk.duration)
            if duration_value is None and sample_rate:
                if chunk is not None and hasattr(chunk, "samples"):
                    duration_value = float(
                        np.asarray(chunk.samples).size
                    ) / float(sample_rate)
                elif audio is not None:
                    duration_value = float(np.asarray(audio).size) / float(sample_rate)
            total_rtf = (
                round(elapsed / duration_value, 6)
                if duration_value is not None and duration_value > 0
                else None
            )
            if not stage_rtf and total_rtf is not None:
                stage_rtf = {"light": total_rtf}
            e2e_latency = elapsed
            captured_at = float(getattr(chunk, "captured_at", 0.0) or 0.0)
            if captured_at > 0:
                now_mono = float(self.monotonic())
                if 0 <= now_mono - captured_at <= 3600.0:
                    e2e_latency = max(e2e_latency, now_mono - captured_at)
            evidence_path = ""
            if evidence_resolver is not None:
                evidence_path = str(
                    evidence_resolver(
                        match, shown_text, span_start, span_end, keyword
                    )
                    or ""
                )
            builder = self.stats.record if counted else self.stats.preview
            stats_detection = builder(
                keyword,
                round(final_score, 6),
                shown_text,
                session=session,
                matched_text=str(getattr(match, "matched_text", "") or ""),
                span_start=span_start,
                span_end=span_end,
                evidence_path=evidence_path,
                level=level,
                sources=sources,
                source=stream.label,
                rtf=total_rtf,
                stage_rtf=stage_rtf,
                rss_delta_mb=rss_delta,
                end_to_end_latency_s=round(e2e_latency, 6),
            )
            if counted:
                self._stream_stats[id(stream)] = stats_detection
            results.append(
                RuntimeDetection(
                    keyword=keyword,
                    similarity=round(final_score, 6),
                    text=shown_text,
                    matched_text=stats_detection.matched_text,
                    level=level,
                    source=stream.label,
                    sources=tuple(stream.sources),
                    label=stream.label,
                    timestamp=float(stream.timestamp),
                    is_new=True,
                    accepted=True,
                    counted=bool(counted),
                    matched_alias=str(getattr(match, "matched_alias", "") or ""),
                    match_type=str(getattr(match, "match_type", "full") or "full"),
                    run_syllables=str(getattr(match, "run_syllables", "") or ""),
                    start=match_start,
                    end=match_end,
                    stage_rtf=dict(stage_rtf),
                    rss_delta_mb=rss_delta,
                    end_to_end_latency_s=round(e2e_latency, 6),
                    probability=self._probability_for_score(final_score),
                    escalated=escalated,
                    final_source=final_source,
                    stats_detection=stats_detection,
                    stream_detection=stream,
                    match=match,
                    provider_outcome=provider_outcome,
                )
            )
        return results

    @staticmethod
    def _rss_delta(start: float | None) -> float | None:
        end = cascade._current_rss_mb()
        if start is None or end is None:
            return None
        return round(float(end) - float(start), 3)

    def close(self) -> None:
        try:
            if self._owns_feedback:
                self.feedback.close()
        except Exception:
            pass

    def __enter__(self) -> "MissionERuntime":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# The contract names both MissionERuntime and MissionEState; they are the same
# single object type so app/gui/pipeline share one instance.
MissionEState = MissionERuntime


__all__ = [
    "DEFAULT_CALIBRATION_JSON",
    "IDENTITY_FALLBACK_NOTE",
    "MissionERuntime",
    "MissionEState",
    "RuntimeDetection",
    "default_calibration_path",
    "default_feedback_path",
]
