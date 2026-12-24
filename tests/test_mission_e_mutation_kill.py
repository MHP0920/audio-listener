"""Mutation-kill tests for Mission E behaviours (follow-up on LKG 50884f2).

Every behavioural test here is designed to fail if one specific delivered
behaviour is broken by a source mutation:

* two-stream de-duplication merges a cross-stream duplicate,
* all six Mission E feature flags default to OFF,
* learned confusion costs are loaded and affect runtime scoring,
* the cascade reuses the runtime's single shared ``KeywordMatcher``.

The module also contains static guards for docstrings, real assertions and the
absence of mock helpers in both new Mission E test files.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import calibration, feature_flags, multihyp, two_streams
from audio_whisper.matcher import KeywordMatcher
from audio_whisper.runtime import MissionERuntime
from audio_whisper.stats import StatsTracker

ROOT = Path(__file__).resolve().parents[1]
NEW_TEST_FILES = (
    ROOT / "tests" / "test_mission_e_mutation_kill.py",
    ROOT / "tests" / "test_mission_e_runtime_wiring.py",
)
EXPECTED_DEFAULT_FLAGS = (
    "multihyp_learned",
    "calibration",
    "acoustic_kws",
    "alias_boosted",
    "cascade",
    "two_streams",
)


def _runtime(tmp_path: Path, **kwargs) -> MissionERuntime:
    """Build a real MissionERuntime with isolated SQLite/calibration paths."""
    defaults = {
        "keywords": ["Cao Minh Quốc Thái"],
        "threshold": 0.80,
        "feedback_path": tmp_path / "feedback.sqlite3",
        "calibration_path": tmp_path / "missing_calibration.json",
        "stats": StatsTracker(),
    }
    defaults.update(kwargs)
    return MissionERuntime(**defaults)


def test_two_streams_cross_stream_dedup_merges_and_counts_once():
    """Cross-stream duplicate inside the window returns None and records both sources."""
    deduper = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    first = deduper.add(
        source=two_streams.SOURCE_MIC,
        keyword="Cao Minh Quốc Thái",
        timestamp=10.0,
        text="cao minh quốc thái",
        score=0.91,
    )
    assert first is not None
    assert first.sources == (two_streams.SOURCE_MIC,)
    second = deduper.add(
        source=two_streams.SOURCE_LOOPBACK,
        keyword="Cao Minh Quốc Thái",
        timestamp=10.4,
        text="cao minh quoc thai",
        score=0.97,
    )
    assert second is None
    assert len(deduper.detections) == 1
    assert deduper.duplicates == 1
    merged = deduper.detections[0]
    assert merged.sources == (
        two_streams.SOURCE_MIC,
        two_streams.SOURCE_LOOPBACK,
    )
    assert merged.label == "mic+loopback"
    assert merged.score == pytest.approx(0.97)


def test_two_streams_same_source_and_out_of_window_repeats_are_kept():
    """Same-source repeats and cross-stream pairs outside the window stay separate."""
    deduper = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    mic_first = deduper.add(
        source=two_streams.SOURCE_MIC,
        keyword="đường phố",
        timestamp=1.0,
        text="đường phố",
    )
    mic_repeat = deduper.add(
        source=two_streams.SOURCE_MIC,
        keyword="đường phố",
        timestamp=1.2,
        text="đường phố",
    )
    assert mic_first is not None and mic_repeat is not None
    assert mic_first.sources == (two_streams.SOURCE_MIC,)
    assert mic_repeat.sources == (two_streams.SOURCE_MIC,)
    assert len(deduper.detections) == 2
    assert deduper.duplicates == 0

    far = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    out_first = far.add(
        source=two_streams.SOURCE_MIC,
        keyword="đường phố",
        timestamp=1.0,
        text="đường phố",
    )
    out_second = far.add(
        source=two_streams.SOURCE_LOOPBACK,
        keyword="đường phố",
        timestamp=4.0,
        text="đường phố",
    )
    assert out_first is not None and out_second is not None
    assert len(far.detections) == 2
    assert far.duplicates == 0
    assert far.detections[1].sources == (two_streams.SOURCE_LOOPBACK,)


def test_default_feature_flags_all_off_for_every_mission_e_method():
    """All six Mission E entries default to enabled False and flag OFF."""
    assert set(EXPECTED_DEFAULT_FLAGS) <= set(feature_flags.MISSION_E_DEFAULTS)
    for name in EXPECTED_DEFAULT_FLAGS:
        entry = feature_flags.MISSION_E_DEFAULTS[name]
        assert entry["enabled_by_default"] is False, name
        assert entry["flag"] == "OFF", name
        assert feature_flags.enabled(name) is False, name
        assert feature_flags.flag(name) == "OFF", name


def test_default_runtime_has_mission_e_methods_disabled(tmp_path):
    """A default MissionERuntime consumes the OFF flags and builds no multi-hyp matcher."""
    runtime = _runtime(tmp_path)
    try:
        for name in EXPECTED_DEFAULT_FLAGS:
            assert runtime._flag_enabled(name) is False, name
        assert runtime.multihyp_enabled is False
        assert runtime.calibration_enabled is False
        assert runtime.acoustic_kws_enabled is False
        assert runtime.alias_boosted_enabled is False
        assert runtime.multi_matcher is None
        assert isinstance(runtime.matcher, KeywordMatcher)
        assert runtime.cascade is not None
    finally:
        runtime.close()


def test_learned_confusion_costs_loaded_and_change_runtime_outcome(tmp_path):
    """Runtime loads the learned costs JSON, differs from uniform, and changes scoring."""
    costs_path = tmp_path / "learned_costs.json"
    payload = {
        "version": 1,
        "learned": True,
        "source": "tune",
        "metadata": {
            "source": "tune",
            "pairs": 4,
            "substitutions": 1,
            "note": "learned test cost fixture for onset substitution",
        },
        "components": ["onset", "rhyme", "tone"],
        "component_weights": {"onset": 0.45, "rhyme": 0.45, "tone": 0.10},
        "counts": {"onset": {"đương": {"bương": 4}}, "rhyme": {}, "tone": {}},
        "costs": {"onset": {"đương": {"bương": 0.05}}, "rhyme": {}, "tone": {}},
    }
    costs_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    read_back = json.loads(costs_path.read_text(encoding="utf-8"))
    assert read_back["learned"] is True
    assert read_back["costs"]["onset"]["đương"]["bương"] == pytest.approx(0.05)

    loaded = multihyp.load_confusion_costs(costs_path, search=False)
    uniform = multihyp.uniform_costs()
    assert loaded.learned is True
    assert loaded != uniform
    assert loaded.component_cost("onset", "đương", "bương") < uniform.component_cost(
        "onset", "đương", "bương"
    )

    keywords = ["đường phố hà nội"]
    runtime = _runtime(
        tmp_path,
        keywords=keywords,
        threshold=0.80,
        confirm_threshold=0.95,
        possible_threshold=0.60,
        costs_path=costs_path,
        flags={"multihyp_learned": {"enabled_by_default": True}},
    )
    try:
        assert runtime.multihyp_enabled is True
        assert runtime.confusion_costs == loaded
        assert runtime.confusion_costs != uniform
        assert runtime.costs_learned is True
        assert runtime.multi_matcher is not None
        assert runtime.multi_matcher.costs == loaded

        learned_matches = runtime.multi_matcher.find_matches(
            ["bường phố hà nội"], threshold=0.60
        )
        uniform_matcher = multihyp.MultiHypothesisMatcher(
            keywords, threshold=0.80, costs=uniform
        )
        uniform_matches = uniform_matcher.find_matches(
            ["bường phố hà nội"], threshold=0.60
        )
        assert learned_matches and uniform_matches
        assert learned_matches[0].similarity > uniform_matches[0].similarity + 0.1
        assert learned_matches[0].similarity >= 0.95
        assert uniform_matches[0].similarity < 0.95

        detected = runtime.score_transcript(
            "bường phố hà nội", "loopback", timestamp=10.0
        )
        assert detected and detected[0].counted is True
        assert detected[0].level == calibration.VERDICT_CONFIRMED
        assert detected[0].similarity == pytest.approx(
            learned_matches[0].similarity, abs=1e-5
        )
    finally:
        runtime.close()


def test_cascade_reuses_runtime_shared_matcher_and_observes_keyword_alias(tmp_path):
    """Cascade shares runtime.matcher so an alias setting changes cascade scoring."""
    runtime = _runtime(
        tmp_path,
        keywords=["Cao Minh Quốc Thái | alias: quốc tài"],
        threshold=0.80,
    )
    try:
        assert isinstance(runtime.matcher, KeywordMatcher)
        assert runtime.cascade is not None
        assert runtime.cascade.matcher is runtime.matcher
        runtime._active_text = "quốc tài"
        audio = np.zeros(1600, dtype=np.float32)
        result = runtime.cascade.run(audio, sample_rate=16000)
        fresh = KeywordMatcher(["Cao Minh Quốc Thái"], threshold=0.80)
        fresh_match = fresh.best_match("quốc tài", floor=0.0)
        assert fresh_match is not None
        assert result.score > fresh_match.similarity + 0.01
        assert result.score == pytest.approx(1.0)
        assert result.level == calibration.VERDICT_CONFIRMED
        assert fresh_match.similarity < result.score
    finally:
        runtime.close()


def test_docstrings_and_real_assertions_guard_all_new_tests():
    """Every test function in both new test files has a docstring and real assert."""
    for path in NEW_TEST_FILES:
        assert path.is_file(), path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        test_nodes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
        ]
        assert test_nodes, f"no test functions found in {path}"
        for node in test_nodes:
            docstring = ast.get_docstring(node) or ""
            assert len(docstring.strip()) >= 20, (
                f"{path.name}:{node.name} lacks a substantive docstring"
            )
            assertion_count = sum(
                isinstance(child, ast.Assert) for child in ast.walk(node)
            )
            assert assertion_count >= 1, (
                f"{path.name}:{node.name} has no assert statement"
            )


def test_mutation_targets_exist_in_mission_e_sources():
    """The exact mutation anchor lines used for probes exist in the LKG sources."""
    two_streams_source = (ROOT / "audio_whisper" / "two_streams.py").read_text(
        encoding="utf-8"
    )
    feature_flags_source = (ROOT / "audio_whisper" / "feature_flags.py").read_text(
        encoding="utf-8"
    )
    runtime_source = (ROOT / "audio_whisper" / "runtime.py").read_text(
        encoding="utf-8"
    )
    cascade_source = (ROOT / "audio_whisper" / "cascade.py").read_text(
        encoding="utf-8"
    )
    assert (
        "existing.sources = tuple(existing.sources) + (detection.source,)"
        in two_streams_source
    )
    assert feature_flags_source.count('"enabled_by_default": False') == len(
        EXPECTED_DEFAULT_FLAGS
    )
    for name in EXPECTED_DEFAULT_FLAGS:
        assert f'"{name}": {{' in feature_flags_source
    for anchor in (
        "multihyp.load_confusion_costs(",
        "matcher=matcher,",
        "adjusted = self.feedback.adjusted_threshold(spec.text)",
        'approved = self.feedback.aliases_for(spec.text, status="approved")',
    ):
        assert anchor in runtime_source, anchor
    assert (
        "self.matcher = KeywordMatcher(self.keywords, threshold=self.config.threshold)"
        in cascade_source
    )


def test_new_files_have_no_mock_implementation_in_wiring():
    """Both new test files avoid mock helpers and the wiring file imports zero mocks."""
    forbidden_literals = (
        "Mock" + "(",
        "Magic" + "Mock",
        "unittest" + "." + "mock",
        "monkey" + "patch",
        "patch" + ".setattr(",
    )
    for path in NEW_TEST_FILES:
        source = path.read_text(encoding="utf-8")
        for token in forbidden_literals:
            assert token not in source, (
                f"{path.name} contains forbidden token {token!r}"
            )
    wiring_path = ROOT / "tests" / "test_mission_e_runtime_wiring.py"
    tree = ast.parse(wiring_path.read_text(encoding="utf-8"), filename=str(wiring_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "unittest", alias.name
                assert not alias.name.startswith("unittest" + "."), alias.name
                assert alias.name.split(".")[-1] not in {
                    "Mock",
                    "Magic" + "Mock",
                    "patch",
                    "mock",
                }, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert module != "unittest", module
            assert not module.startswith("unittest" + "."), module
            assert module.split(".")[-1] not in {"mock", "unittest"}, module
            for alias in node.names:
                assert alias.name not in {
                    "Mock",
                    "Magic" + "Mock",
                    "patch",
                    "mock",
                }, alias.name
