"""Mission E runtime wiring / feature-flag / GUI feedback regression tests."""
from __future__ import annotations

import csv
import inspect
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import calibration, feature_flags, multihyp, two_streams
from audio_whisper.alerter import Alerter
from audio_whisper.capture_pipeline import AudioChunk
from audio_whisper.matcher import KeywordMatcher
from audio_whisper.runtime import MissionERuntime, MissionEState, default_feedback_path
from audio_whisper.stats import CSV_COLUMNS, StatsTracker
from audio_whisper.verify_stt import ThirdPartyVerifier

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "mission_e"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import run_eval  # noqa: E402


def _runtime(tmp_path, **kwargs) -> MissionERuntime:
    defaults = {
        "keywords": ["Cao Minh Quốc Thái"],
        "threshold": 0.80,
        "feedback_path": tmp_path / "feedback.sqlite3",
        "calibration_path": tmp_path / "missing_calibration.json",
        "stats": StatsTracker(),
    }
    defaults.update(kwargs)
    return MissionERuntime(**defaults)


def _chunk(seconds: float = 1.0) -> AudioChunk:
    samples = np.zeros(int(16000 * seconds), dtype=np.float32)
    return AudioChunk(0, 0, samples.size, samples, 16000, captured_at=time.monotonic())


# (a) wired.py probe as a pytest, real file inspection only.
def test_runtime_files_reference_mission_e_modules():
    files = [
        "app.py",
        "gui.py",
        "capture_pipeline.py",
        "alerter.py",
        "streaming.py",
        "matcher.py",
        "runtime.py",
    ]
    modules = ["feedback", "two_streams", "multihyp", "cascade", "calibration"]
    runtime_path = ROOT / "audio_whisper" / "runtime.py"
    assert runtime_path.is_file()
    contents = {
        name: (ROOT / "audio_whisper" / name).read_text(encoding="utf-8")
        for name in files
    }
    for name in files:
        text = contents[name]
        for module in modules:
            assert module in text, f"{name} does not reference {module}"
    # Real wiring anchors: app builds the shared object, gui consumes it.
    assert "MissionERuntime(" in contents["app.py"]
    assert "runtime: mission_e_runtime.MissionERuntime" in contents["gui.py"]
    assert "runtime.score_transcript" in contents["gui.py"]
    assert "MissionEState = MissionERuntime" in contents["runtime.py"]
    assert issubclass(MissionEState, MissionERuntime)
    assert not issues_fresh_hardcoded_matcher(contents["runtime.py"])
    assert not issues_fresh_hardcoded_matcher(
        (ROOT / "audio_whisper" / "cascade.py").read_text(encoding="utf-8")
    )


def issues_fresh_hardcoded_matcher(source: str) -> bool:
    """True if a fresh KeywordMatcher is built with a numeric literal threshold."""
    import ast

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
        if name != "KeywordMatcher":
            continue
        for keyword in node.keywords:
            if keyword.arg == "threshold" and isinstance(
                keyword.value, ast.Constant
            ) and isinstance(keyword.value.value, (int, float)):
                return True
    return False


# (b) feature_flags <-> baseline_vs_new.json <-> runtime consumption.
def test_feature_flags_results_json_and_runtime_consistency(tmp_path):
    payload = json.loads(
        (EVAL_DIR / "results" / "baseline_vs_new.json").read_text(encoding="utf-8")
    )
    decisions = payload["defaults_decision"]
    assert decisions["feature_flags_source"] == (
        "audio_whisper/feature_flags.py:MISSION_E_DEFAULTS"
    )
    for name, entry in feature_flags.MISSION_E_DEFAULTS.items():
        decision = decisions[name]
        assert decision["enabled_by_default"] is entry["enabled_by_default"], name
        assert decision["flag"] == ("ON" if entry["enabled_by_default"] else "OFF")
        assert decision["flag"] == entry["flag"]
    assert decisions["summary"]["new_default_method"] == "baseline_D"
    assert decisions["summary"]["any_new_method_beats_baseline"] is False
    for name in ("multihyp_learned", "calibration"):
        assert decisions[name]["paired_bootstrap_gain"]["lower_bound"] <= 0.0
        assert decisions[name]["flag"] == "OFF"

    runtime = _runtime(tmp_path)
    try:
        assert runtime.multihyp_enabled is feature_flags.enabled("multihyp_learned")
        assert runtime.calibration_enabled is feature_flags.enabled("calibration")
        assert runtime.cascade.matcher is runtime.matcher
        assert isinstance(runtime.matcher, KeywordMatcher)
        if not runtime.multihyp_enabled:
            assert runtime.multi_matcher is None
            assert runtime.costs_learned is True  # learned TUNE costs still loaded
        else:  # pragma: no cover - only when a future measured run flips it ON
            assert isinstance(
                runtime.multi_matcher, multihyp.MultiHypothesisMatcher
            )
            assert runtime.multi_matcher.costs.learned
        # Forced-ON consumption path proves runtime actually reads the flags.
        forced = _runtime(
            tmp_path / "forced",
            flags={
                "multihyp_learned": {"enabled_by_default": True},
                "calibration": {"enabled_by_default": True},
            },
            calibration_path=EVAL_DIR / "results" / "baseline_vs_new.json",
        )
        try:
            assert forced.multihyp_enabled is True
            assert isinstance(
                forced.multi_matcher, multihyp.MultiHypothesisMatcher
            )
            assert forced.calibration_enabled is True
            assert isinstance(
                forced.calibration_model.calibrator,
                (calibration.IsotonicCalibrator, calibration.PlattCalibrator),
            )
        finally:
            forced.close()
    finally:
        runtime.close()


def test_paired_bootstrap_gain_requires_strictly_positive_lower_bound():
    base = [
        {"id": str(i), "expected": ["k"], "detected": []} for i in range(36)
    ]
    gain = [
        {"id": str(i), "expected": ["k"], "detected": ["k"] if i == 0 else []}
        for i in range(36)
    ]
    result = run_eval.paired_bootstrap_gain(base, gain, n_boot=200, seed=5)
    assert result["lower_bound"] <= 0.0  # 1/36 advantage: CI lower bound not > 0
    all_hit = [
        {"id": str(i), "expected": ["k"], "detected": ["k"]} for i in range(36)
    ]
    strong = run_eval.paired_bootstrap_gain(base, all_hit, n_boot=200, seed=5)
    assert strong["lower_bound"] > 0.0
    assert run_eval.paired_bootstrap_gain(base, gain, n_boot=200, seed=5) == result


# (c) runtime end-to-end dedup, stats and CSV.
def test_runtime_two_streams_dedup_stats_csv_and_metrics(tmp_path):
    runtime = _runtime(tmp_path)
    try:
        runtime.configure(["Cao Minh Quốc Thái"], threshold=0.80)
        chunk = _chunk(1.0)
        first = runtime.score_transcript(
            "Cao Minh Quốc Thái", "loopback", timestamp=10.0, chunk=chunk
        )
        assert len(first) == 1
        assert first[0].is_new and first[0].counted
        assert first[0].source == "loopback"
        assert first[0].similarity >= 0.99
        assert first[0].stats_detection is not None
        assert first[0].stage_rtf and "light" in first[0].stage_rtf
        assert first[0].rss_delta_mb is not None
        assert first[0].end_to_end_latency_s >= 0.0

        second = runtime.score_transcript(
            "Cao Minh Quốc Thái", "mic", timestamp=10.4, chunk=chunk
        )
        assert len(second) == 1
        assert second[0].is_new is False and second[0].counted is False
        assert second[0].label == "loopback+mic"
        assert second[0].source == "loopback+mic"
        assert second[0].sources == ("loopback", "mic")
        assert len(runtime.deduper.detections) == 1
        assert runtime.deduper.detections[0].label == "loopback+mic"
        assert len(runtime.stats) == 1
        detection = runtime.stats.detections[0]
        assert detection.source == "loopback+mic"
        assert detection.stage_rtf and dict(detection.stage_rtf)["light"] >= 0.0
        assert detection.rss_delta_mb is not None
        assert detection.end_to_end_latency_s is not None
        assert detection.end_to_end_latency_s >= 0.0

        # Two separate utterances on the same source are both counted.
        third = runtime.score_transcript(
            "Cao Minh Quốc Thái", "loopback", timestamp=20.0, chunk=chunk
        )
        fourth = runtime.score_transcript(
            "Cao Minh Quốc Thái", "loopback", timestamp=21.0, chunk=chunk
        )
        assert third[0].is_new and fourth[0].is_new
        assert third[0].counted and fourth[0].counted
        assert len(runtime.stats) == 3
        assert runtime.stats.overall_counts() == {"Cao Minh Quốc Thái": 3}

        full_csv = runtime.stats.export_csv(
            tmp_path / "detections_full.csv", include_source=True
        )
        with full_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert "source" in rows[0]
        assert rows[0]["source"] == "loopback+mic"
        assert float(rows[0]["rtf"]) >= 0.0
        assert "light=" in rows[0]["stage_rtf"]
        assert rows[0]["rss_delta_mb"] != ""
        assert float(rows[0]["end_to_end_latency_s"]) >= 0.0
        legacy_csv = runtime.stats.export_csv(tmp_path / "detections_legacy.csv")
        with legacy_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            legacy_rows = list(reader)
        assert reader.fieldnames == list(CSV_COLUMNS)
        assert "source" not in legacy_rows[0]
    finally:
        runtime.close()


# (d) feedback raises per-name threshold, runtime applies it; correct/approve alias.
def test_runtime_feedback_threshold_and_alias_approval(tmp_path):
    runtime = _runtime(
        tmp_path,
        keywords=["thiếu vắng bóng em | partial=0"],
        threshold=0.80,
    )
    try:
        runtime.configure(["thiếu vắng bóng em | partial=0"], threshold=0.80)
        baseline = runtime.score_transcript("thieu vang bong em", "loopback")
        assert baseline and baseline[0].is_new and baseline[0].counted
        before = runtime.threshold_for("thiếu vắng bóng em")
        for _ in range(6):
            runtime.record_incorrect(
                "thiếu vắng bóng em",
                level="xác nhận",
                score=baseline[0].similarity,
                matched_text="thieu vang bong em",
                source="loopback",
            )
        raised = runtime.threshold_for("thiếu vắng bóng em")
        assert raised > before
        spec = next(
            s for s in runtime.matcher.specs if s.text == "thiếu vắng bóng em"
        )
        assert spec.threshold == pytest.approx(raised)
        after = runtime.score_transcript("thieu vang bong em", "loopback")
        assert all(not item.counted for item in after)
        assert all(item.level == calibration.VERDICT_IGNORED for item in after)
        counted_before = len(runtime.stats)

        # Correct feedback lowers the per-name threshold again.
        runtime.record_correct("thiếu vắng bóng em", score=1.0)
        lowered = runtime.threshold_for("thiếu vắng bóng em")
        assert lowered < raised
        assert len(runtime.stats) == counted_before

        # Alias path: pending -> approve -> runtime matcher accepts the alias.
        runtime.configure(["Cao Minh Quốc Thái"], threshold=0.80)
        assert runtime.score_transcript("anh Tèo", "loopback") == []
        status = runtime.propose_alias(
            "Cao Minh Quốc Thái", "anh Tèo", evidence="test feedback"
        )
        assert status == "pending"
        assert any(
            item["keyword"] == "Cao Minh Quốc Thái"
            and item["alias"] == "anh Tèo"
            for item in runtime.pending_aliases()
        )
        assert runtime.approve_alias("Cao Minh Quốc Thái", "anh Tèo") is True
        assert runtime.approved_aliases("Cao Minh Quốc Thái") == ["anh Tèo"]
        spec = next(
            s for s in runtime.matcher.specs if s.text == "Cao Minh Quốc Thái"
        )
        assert "anh Tèo" in spec.aliases
        detected = runtime.score_transcript(
            "anh Tèo", "loopback", timestamp=100.0
        )
        assert detected and detected[0].counted and detected[0].keyword == "Cao Minh Quốc Thái"
        assert detected[0].matched_alias == "anh Tèo"
    finally:
        runtime.close()


# (e) cascade escalation only in the configured grey zone via runtime.
class CountingHeavyTranscriber:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, samples):
        self.calls += 1
        return self.text


class CountingThirdPartyVerifier:
    def __init__(self) -> None:
        self.calls = 0

    def verify(
        self,
        audio,
        *,
        sample_rate=16000,
        local_score=0.0,
        threshold=0.0,
        phrases=(),
        center_seconds=0.0,
    ):
        self.calls += 1
        return types.SimpleNamespace(
            verdict=calibration.VERDICT_CONFIRMED,
            fused_score=0.97,
            reason="mock third-party NOT MEASURED",
            text="",
            attempted=True,
        )


def test_runtime_cascade_escalates_only_in_grey_zone(tmp_path):
    assert list(inspect.signature(CountingThirdPartyVerifier.verify).parameters) == list(
        inspect.signature(ThirdPartyVerifier.verify).parameters
    )
    heavy = CountingHeavyTranscriber("đường chố")
    provider = CountingThirdPartyVerifier()
    runtime = _runtime(
        tmp_path,
        keywords=["đường phố"],
        threshold=0.80,
        confirm_threshold=0.90,
        possible_threshold=0.60,
        heavy_transcriber=heavy,
        third_party_verifier=provider,
        use_third_party=True,
    )
    try:
        runtime.configure(
            ["đường phố"],
            threshold=0.80,
            confirm_threshold=0.90,
            possible_threshold=0.60,
        )
        chunk = _chunk(1.0)
        high = runtime.score_transcript("đường phố", "loopback", chunk=chunk)
        assert high and high[0].level == calibration.VERDICT_CONFIRMED
        assert heavy.calls == 0 and provider.calls == 0
        low = runtime.score_transcript("không liên quan", "loopback", chunk=chunk)
        assert low == []
        assert heavy.calls == 0 and provider.calls == 0
        grey = runtime.score_transcript("đường chố", "mic", chunk=chunk)
        assert grey and grey[0].escalated
        assert heavy.calls == 1 and provider.calls == 1
        assert grey[0].final_source == "third_party"
        assert grey[0].level == calibration.VERDICT_CONFIRMED
        assert "heavy" in grey[0].stage_rtf and "third_party" in grey[0].stage_rtf
    finally:
        runtime.close()


# (f) offscreen Qt GUI: Correct/Incorrect buttons write to tmp FeedbackStore.
class SilentPlayer:
    def play(self, path) -> None:
        pass

    def stop(self) -> None:
        pass


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_offscreen_gui_feedback_buttons_and_alias_dialog(qapp, tmp_path):
    from PyQt6.QtWidgets import QPushButton

    from audio_whisper.gui import AliasReviewDialog, MainWindow

    stats = StatsTracker()
    runtime = _runtime(tmp_path, stats=stats)
    alerter = Alerter(
        player=SilentPlayer(),
        notifier=lambda _title, _message: None,
        ring_interval=0.0,
    )
    window = MainWindow(alerter=alerter, stats=stats, runtime=runtime)
    window.show()
    qapp.processEvents()
    try:
        assert window.runtime is runtime
        assert runtime.stats is window.stats
        assert window.feedback_store is runtime.feedback
        alerter.mute()
        window.keyword_input.setPlainText("Cao Minh Quốc Thái")
        window._match_context = ""
        matches = window.feed_transcript("quốc tài", chunk=_chunk(1.0))
        assert matches and matches[0].keyword == "Cao Minh Quốc Thái"
        assert window.matches_table.rowCount() == 1
        assert window.matches_table.item(0, 9).text() == "loopback"
        container = window.matches_table.cellWidget(0, 10)
        assert container is not None
        buttons = container.findChildren(QPushButton)
        texts = {button.text() for button in buttons}
        assert {"Correct", "Incorrect"} <= texts
        incorrect = next(button for button in buttons if button.text() == "Incorrect")

        base_threshold = runtime.threshold_for("Cao Minh Quốc Thái")
        incorrect.click()
        qapp.processEvents()
        assert runtime.feedback.feedback_counts("Cao Minh Quốc Thái") == {
            "correct": 0,
            "incorrect": 1,
        }
        assert runtime.threshold_for("Cao Minh Quốc Thái") > base_threshold
        for _ in range(4):
            incorrect.click()
        qapp.processEvents()
        raised = runtime.threshold_for("Cao Minh Quốc Thái")
        assert raised > base_threshold
        before_stats = len(window.stats)
        window._match_context = ""
        rows_before = window.matches_table.rowCount()
        rejected = window.feed_transcript("quốc tài", chunk=_chunk(1.0))
        assert all(not item.counted for item in rejected)
        assert len(window.stats) == before_stats
        assert window.matches_table.rowCount() == rows_before + 1
        assert window.matches_table.item(rows_before, 7).text() == "bỏ qua"

        # Correct feedback lowers the per-name threshold and proposes alias.
        window.keyword_input.setPlainText("đường phố")
        window.verify_confirm_spin.setValue(0.90)
        window._match_context = ""
        grey = window.feed_transcript("đường chố", chunk=_chunk(1.0))
        assert grey and grey[0].level == calibration.VERDICT_POSSIBLE
        grey_row = window.matches_table.rowCount() - 1
        grey_buttons = window.matches_table.cellWidget(
            grey_row, 10
        ).findChildren(QPushButton)
        correct_button = next(
            button for button in grey_buttons if button.text() == "Correct"
        )
        threshold_before = runtime.threshold_for("đường phố")
        correct_button.click()
        qapp.processEvents()
        assert runtime.feedback.feedback_counts("đường phố")["correct"] == 1
        assert runtime.threshold_for("đường phố") < threshold_before
        pending = runtime.pending_aliases()
        assert pending and pending[0]["keyword"] == "đường phố"
        assert pending[0]["alias"] == "đường chố"
        dialog = window._show_alias_review()
        qapp.processEvents()
        assert isinstance(dialog, AliasReviewDialog)
        assert dialog.table.rowCount() == len(dialog.pending) >= 1
        assert dialog.approve_selected() is True
        assert runtime.approved_aliases("đường phố") == ["đường chố"]
        assert runtime.pending_aliases() == []
        dialog.close()
        window._match_context = ""
        alias_hit = window.feed_transcript("đường chố", chunk=_chunk(1.0))
        assert alias_hit and alias_hit[0].counted and alias_hit[0].matched_alias == "đường chố"
    finally:
        window.close()
        qapp.processEvents()


# docs/site screenshots test (>=3 <img> tags whose files exist).
def test_docs_site_has_three_real_screenshots(tmp_path):
    import importlib.util
    import re

    index = ROOT / "docs" / "site" / "index.html"
    html = index.read_text(encoding="utf-8")
    tags = re.findall(r"<img\b[^>]*>", html)
    assert len(tags) >= 3
    sources = []
    for tag in tags:
        src_match = re.search(r'\bsrc="([^"]+)"', tag)
        alt_match = re.search(r'\balt="([^"]*)"', tag)
        assert src_match is not None and alt_match is not None and alt_match.group(1)
        src = src_match.group(1)
        assert src.startswith("img/") and src.endswith(".png")
        path = (index.parent / src).resolve()
        assert path.is_file(), path
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert path.stat().st_size <= 200_000, path.stat().st_size
        sources.append(src)
    assert len(set(sources)) >= 3

    builder = ROOT / "docs" / "site" / "build.py"
    spec = importlib.util.spec_from_file_location("mission_e_runtime_docs_build", builder)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    target = tmp_path / "site" / "index.html"
    module.build(target)
    built_html = target.read_text(encoding="utf-8")
    built_tags = re.findall(r"<img\b[^>]*>", built_html)
    assert len(built_tags) >= 3
    for tag in built_tags:
        src = re.search(r'\bsrc="([^"]+)"', tag).group(1)
        assert (target.parent / src).is_file()
