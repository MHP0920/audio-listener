"""Mission E core module tests: multihyp, calibration, feedback, streams,
cascade, acoustic KWS, aliases and the 2-minute diagnostic command."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import aliases, calibration, cascade, diagnose, feedback, multihyp, two_streams
from audio_whisper.acoustic_kws import AcousticKWS
from audio_whisper.matcher import KeywordMatcher
from audio_whisper.transcriber import Transcriber, TranscriptSegment
from audio_whisper.verify_stt import ThirdPartyVerifier


def test_learn_confusion_costs_persists_and_loads(tmp_path):
    pairs = [
        ("thiếu vắng bóng em", "thiêu văng bóng em"),
        ("thiếu vắng bóng em", "thiêu văng bóng em"),
        ("Cao Minh Quốc Thái", "cao minh quốc tài"),
        ("cô gái", "cô gái"),
    ]
    path = tmp_path / "learned_costs.json"
    costs = multihyp.learn_confusion_costs(pairs, path)
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["source"] == "tune"
    assert payload["counts"]["tone"] and payload["costs"]["tone"]
    assert costs.learned and costs.metadata["pairs"] == 4
    loaded = multihyp.load_confusion_costs(path)
    assert loaded.learned
    seen_cost = loaded.component_cost("onset", "th", "t")
    unseen_cost = loaded.component_cost("onset", "zzz", "qqq")
    assert 0.0 < seen_cost < unseen_cost <= 1.0
    uniform = multihyp.load_confusion_costs(tmp_path / "missing.json", search=False)
    assert not uniform.learned and uniform.component_cost("tone", "a", "b") == 1.0


def test_multihyp_learned_cost_positive_and_anti_false():
    costs = multihyp.learn_confusion_costs(
        [("thiếu vắng bóng em", "thiêu văng bóng em")],
        source="tune",
    )
    matcher = multihyp.MultiHypothesisMatcher(["thiếu vắng bóng em"], threshold=0.80, costs=costs)
    matches = matcher.find_matches(["thiêu văng bóng em"])
    assert len(matches) == 1 and matches[0].matched_text == "thiêu văng bóng em"
    for keyword in ("cô gái",):
        for text in ("có gì cả", "con gái", "co gi ca", "con gai"):
            anti = multihyp.MultiHypothesisMatcher([keyword], threshold=0.80, costs=costs)
            assert anti.find_matches([text]) == [], text
        assert multihyp.MultiHypothesisMatcher([keyword], threshold=0.80, costs=costs).find_matches(["co gai"])


def test_confusion_network_fuses_two_and_three_hypotheses():
    network = multihyp.build_confusion_network(
        ["quốc tài", "quốc thái", ("cao minh quốc thái", 0.8)]
    )
    assert network.slots and network.hypotheses
    costs = multihyp.learn_confusion_costs([("quốc thái", "quốc tài")], source="tune")
    matcher = multihyp.MultiHypothesisMatcher(["Cao Minh Quốc Thái"], threshold=0.80, costs=costs)
    matches = matcher.find_matches(["quốc tài", "quốc thái"])
    assert matches and any("quốc" in item.matched_text for item in matches)
    assert multihyp.MultiHypothesisMatcher(["Cao Minh Quốc Thái"], threshold=0.80, costs=costs).find_matches(["quốc tài"])


def test_calibration_platt_isotonic_thresholds_levels_pr_curve():
    scores = [0.95, 0.9, 0.85, 0.82, 0.7, 0.3, 0.2, 0.1] * 4
    labels = [1, 1, 1, 1, 0, 0, 0, 0] * 4
    platt = calibration.fit_platt(scores, labels)
    probabilities = platt.predict_proba(scores)
    assert all(0.0 <= p <= 1.0 for p in probabilities)
    assert probabilities[0] > probabilities[-1]
    iso = calibration.fit_isotonic(scores, labels)
    iso_values = iso.predict_proba([0.1, 0.5, 0.9])
    assert iso_values[0] <= iso_values[1] <= iso_values[2]
    points = calibration.precision_recall_points(scores, labels, exposure_hours=1.0)
    assert points and all("precision" in p and "recall" in p and "fp_per_hour" in p for p in points)
    thresholds = calibration.thresholds_for_target_precision(scores, labels, {"xác nhận": 0.9, "có thể": 0.7})
    assert set(thresholds) >= {"xác nhận", "có thể", "bỏ qua"}
    assert thresholds["xác nhận"]["threshold"] >= thresholds["có thể"]["threshold"]
    levels = calibration.classify_scores_levels([0.99, 0.75, 0.1], {"xác nhận": 0.9, "có thể": 0.6})
    assert levels == ["xác nhận", "có thể", "bỏ qua"]
    model = calibration.calibrate(scores, labels, exposure_hours=1.0)
    assert 0.0 <= model.probability(0.85) <= 1.0
    assert model.level(0.99) in calibration.VERDICTS
    evaluation = calibration.evaluate_levels(scores, labels, thresholds, exposure_hours=1.0)
    assert set(evaluation["counts"]) == {"xác nhận", "có thể", "bỏ qua"}
    assert "confirmed_precision" in evaluation


def test_feedback_store_thresholds_persist_and_alias_review(tmp_path):
    path = tmp_path / "feedback.sqlite3"
    clock = {"now": 100.0}
    store = feedback.FeedbackStore(path, clock=lambda: clock["now"])
    try:
        base = store.threshold_for("Cao Minh Quốc Thái")
        assert base == pytest.approx(0.80)
        store.record_incorrect("Cao Minh Quốc Thái", level="xác nhận", score=0.91, matched_text="cao minh")
        raised = store.threshold_for("Cao Minh Quốc Thái")
        assert raised > base
        store.record_incorrect("Cao Minh Quốc Thái", score=0.92)
        raised_more = store.threshold_for("Cao Minh Quốc Thái")
        assert raised_more > raised
        store.record_correct("Cao Minh Quốc Thái", score=0.99)
        lowered = store.threshold_for("Cao Minh Quốc Thái")
        assert lowered < raised_more
        assert store.threshold_for("cô gái") == pytest.approx(0.80)
        assert store.feedback_counts("Cao Minh Quốc Thái") == {"correct": 1, "incorrect": 2}
        assert store.propose_alias("Cao Minh Quốc Thái", "cao minh quốc tài", evidence="test") == "pending"
        assert store.pending_aliases()
        assert store.approve_alias("Cao Minh Quốc Thái", "cao minh quốc tài")
        assert store.reject_alias("Cao Minh Quốc Thái", "cao minh quốc hải") is False
        store.propose_alias("Cao Minh Quốc Thái", "cao minh quốc hải")
        assert store.reject_alias("Cao Minh Quốc Thái", "cao minh quốc hải")
        assert store.approved_aliases("Cao Minh Quốc Thái") == ["cao minh quốc tài"]
        spec = store.spec_with_feedback("Cao Minh Quốc Thái")
        assert "cao minh quốc tài" in spec.aliases
        assert spec.threshold == pytest.approx(lowered)
        exported = store.export_json(tmp_path / "feedback.json")
        assert exported.is_file() and "Cao Minh Quốc Thái" in exported.read_text(encoding="utf-8")
    finally:
        store.close()
    reopened = feedback.FeedbackStore(path)
    try:
        assert reopened.threshold_for("Cao Minh Quốc Thái") == pytest.approx(lowered)
        assert reopened.approved_aliases("Cao Minh Quốc Thái") == ["cao minh quốc tài"]
    finally:
        reopened.close()


def test_two_streams_labels_and_no_double_counting():
    deduper = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    first = deduper.add(
        source="loopback", keyword="Cao Minh Quốc Thái", timestamp=10.0, text="cao minh quốc thái", score=0.95
    )
    assert first is not None and first.source == "loopback" and first.sources == ("loopback",)
    # Same event heard on the other stream within the window: merge once.
    duplicate = deduper.add(
        source="mic", keyword="Cao Minh Quốc Thái", timestamp=10.4, text="cao minh quốc thái", score=0.99
    )
    assert duplicate is None
    assert deduper.detections[0].sources == ("loopback", "mic")
    assert deduper.detections[0].label == "loopback+mic"
    assert deduper.detections[0].score == pytest.approx(0.99)  # best-score merge
    assert deduper.counts() == {"Cao Minh Quốc Thái": 1}
    assert deduper.accepted == 1 and deduper.duplicates == 1
    assert len(deduper.by_source("mic")) == 1

    # Regression (mutation guard): same-source repeats must be kept.  If the
    # cross-stream guard in TwoStreamDeduplicator.add is removed, the mic
    # repeat below is falsely collapsed into the loopback+mic detection and
    # these assertions fail.  Empty text must not make same-source repeats
    # look identical either (_text_similarity returns 1.0 for empty text).
    repeat = deduper.add(
        source="mic", keyword="Cao Minh Quốc Thái", timestamp=10.5,
        text="cao minh quốc thái", score=0.90,
    )
    blank_repeat = deduper.add(
        source="mic", keyword="Cao Minh Quốc Thái", timestamp=10.6, text="", score=0.88,
    )
    assert repeat is not None and repeat.sources == ("mic",)
    assert blank_repeat is not None and blank_repeat.sources == ("mic",)
    assert deduper.counts() == {"Cao Minh Quốc Thái": 3}
    assert deduper.accepted == 3 and deduper.duplicates == 1

    # Different keyword at the same time is a separate detection.
    different = deduper.add(
        source="mic", keyword="đường phố", timestamp=10.2, text="đường phố"
    )
    assert different is not None and different.keyword == "đường phố"
    assert deduper.counts() == {"Cao Minh Quốc Thái": 3, "đường phố": 1}

    # Far-apart occurrences from the same stream are both kept.
    far = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    assert far.add(source="loopback", keyword="Cao Minh Quốc Thái", timestamp=10.0,
                   text="cao minh quốc thái") is not None
    assert far.add(source="loopback", keyword="Cao Minh Quốc Thái", timestamp=20.0,
                   text="cao minh quốc thái") is not None
    assert len(far.detections) == 2 and far.duplicates == 0

    # Two mic-only utterances of the same keyword within the window: both kept.
    mic_only = two_streams.TwoStreamDeduplicator(dedupe_window_s=2.0)
    assert mic_only.add(source="mic", keyword="đường phố", timestamp=1.0,
                        text="đường phố") is not None
    assert mic_only.add(source="mic", keyword="đường phố", timestamp=1.2,
                        text="đường phố", score=0.9) is not None
    assert mic_only.add(source="mic", keyword="đường phố", timestamp=1.2,
                        text="") is not None
    assert len(mic_only.detections) == 3
    assert mic_only.counts() == {"đường phố": 3}
    assert mic_only.duplicates == 0

    with pytest.raises(ValueError):
        deduper.add(source="unknown", keyword="x", timestamp=1.0)

    # Same transcript fed from both streams is still counted once.
    matcher = KeywordMatcher(["Cao Minh Quốc Thái"], threshold=0.80)
    integration = two_streams.TwoStreamDeduplicator()
    assert len(integration.feed_transcript(
        "loopback", "cao minh quốc thái", timestamp=5.0, matcher=matcher
    )) == 1
    assert integration.feed_transcript(
        "mic", "cao minh quốc thái", timestamp=5.2, matcher=matcher
    ) == []
    assert integration.counts() == {"Cao Minh Quốc Thái": 1}
    assert integration.detections[0].sources == ("loopback", "mic")


def test_cascade_escalates_only_in_grey_zone_and_measures_metrics():
    calls = {"light": 0, "heavy": 0}

    class FakeLight:
        def __init__(self, text): self.text = text
        def transcribe(self, audio): calls["light"] += 1; return self.text

    class FakeHeavy:
        def transcribe(self, audio): calls["heavy"] += 1; return "quốc tài"

    class FakeVerifier:
        def __init__(self): self.calls = 0
        def verify(self, audio, *, sample_rate=16000, local_score, threshold, phrases, center_seconds=0.0):
            self.calls += 1
            return type("Outcome", (), {"verdict": "xác nhận", "fused_score": 0.97, "reason": ""})()

    audio = np.zeros(16000, dtype=np.float32)
    config = cascade.CascadeConfig(grey_low=0.60, grey_high=0.93, use_third_party=True)
    verifier = FakeVerifier()
    high = cascade.Cascade(FakeLight("Cao Minh Quốc Thái"), FakeHeavy(), third_party_verifier=verifier,
                           keywords=["Cao Minh Quốc Thái"], config=config)
    result = high.run(audio, sample_rate=16000)
    assert result.level == "xác nhận" and not result.escalated
    assert calls == {"light": 1, "heavy": 0} and verifier.calls == 0
    assert result.metrics["light_rtf"] is not None and result.metrics["end_to_end_latency_s"] >= 0.0

    low = cascade.Cascade(FakeLight("không liên quan"), FakeHeavy(), third_party_verifier=verifier,
                          keywords=["Cao Minh Quốc Thái"], config=config)
    result_low = low.run(audio, sample_rate=16000)
    assert result_low.level == "bỏ qua" and not result_low.escalated
    assert calls["heavy"] == 0 and verifier.calls == 0

    grey = cascade.Cascade(FakeLight("quốc tài"), FakeHeavy(), third_party_verifier=verifier,
                           keywords=["Cao Minh Quốc Thái"], config=config)
    result_grey = grey.run(audio, sample_rate=16000)
    assert calls["heavy"] == 1 and verifier.calls == 1
    assert result_grey.escalated and result_grey.final_source in {"heavy", "third_party"}
    assert [stage.stage for stage in result_grey.stages] == ["light", "heavy", "third_party"]
    assert list(inspect.signature(FakeVerifier.verify).parameters) == list(
        inspect.signature(ThirdPartyVerifier.verify).parameters
    )


class CountingMatcher(KeywordMatcher):
    """KeywordMatcher subclass counting top-level best_match/find_matches calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_match_calls = 0
        self.find_matches_calls = 0
        self._depth = 0

    @property
    def calls(self):
        return self.best_match_calls + self.find_matches_calls

    def best_match(self, transcript, *, floor=None):
        if self._depth == 0:
            self.best_match_calls += 1
        self._depth += 1
        try:
            return super().best_match(transcript, floor=floor)
        finally:
            self._depth -= 1

    def find_matches(self, transcript, *, floor=None):
        if self._depth == 0:
            self.find_matches_calls += 1
        self._depth += 1
        try:
            return super().find_matches(transcript, floor=floor)
        finally:
            self._depth -= 1


def test_cascade_uses_injected_matcher_aliases_thresholds_and_keyword_filter():
    class FakeLight:
        def __init__(self, text): self.text = text
        def transcribe(self, audio): return self.text

    class FakeHeavy:
        def __init__(self, text): self.text = text
        def transcribe(self, audio): return self.text

    audio = np.zeros(16000, dtype=np.float32)

    # (a)-(c): alias-only light text escalates in the grey zone; every stage
    # uses the supplied matcher and its alias score (a fresh matcher without
    # aliases would score 0.0 for "quốc tài").
    alias_matcher = CountingMatcher(
        [{"text": "Cao Minh Quốc Thái", "aliases": ["quốc tài"]}], threshold=0.80
    )
    alias_config = cascade.CascadeConfig(grey_low=0.60, grey_high=0.93)
    alias_cascade = cascade.Cascade(
        FakeLight("quoc tai"),
        FakeHeavy("quốc tài"),
        matcher=alias_matcher,
        config=alias_config,
    )
    alias_result = alias_cascade.run(audio, sample_rate=16000)
    assert alias_matcher.calls == len(alias_result.stages) == 2
    assert alias_matcher.best_match_calls == 2 and alias_matcher.find_matches_calls == 0
    assert alias_result.escalated and alias_result.level == "xác nhận"
    assert alias_result.score == pytest.approx(1.0)
    assert alias_result.score == pytest.approx(
        alias_matcher.best_match("quốc tài", floor=0.0).similarity
    )
    assert alias_result.stages[0].score > 0.0  # alias only, raw fresh matcher = 0.0

    # (d): a high per-name threshold carried by the matcher is honoured.
    high_matcher = CountingMatcher(
        [{"text": "Cao Minh Quốc Thái", "aliases": ["quốc tài"], "threshold": 0.99}],
        threshold=0.80,
    )
    high_cascade = cascade.Cascade(FakeLight("quoc tai"), matcher=high_matcher)
    high_result = high_cascade.run(audio, sample_rate=16000)
    assert high_matcher.calls == len(high_result.stages) == 1
    assert high_result.score == 0.0
    assert high_result.level == calibration.VERDICT_IGNORED

    # (d2): a strict global matcher threshold above the cascade boundary rejects
    # a near match instead of confirming it with a fresh low-threshold matcher.
    strict_matcher = CountingMatcher(["Cao Minh Quốc Thái"], threshold=0.99)
    strict_cascade = cascade.Cascade(FakeLight("quoc tai"), matcher=strict_matcher)
    strict_result = strict_cascade.run(audio, sample_rate=16000)
    assert strict_matcher.calls == len(strict_result.stages) == 1
    assert strict_result.score == 0.0
    assert strict_result.level == calibration.VERDICT_IGNORED

    # (e): a matcher without aliases has no alias leakage (it scores only the
    # default partial phrase score, not the exact-alias 1.0 score).
    plain_matcher = CountingMatcher(["Cao Minh Quốc Thái"], threshold=0.80)
    plain_cascade = cascade.Cascade(FakeLight("quốc tài"), matcher=plain_matcher)
    plain_result = plain_cascade.run(audio, sample_rate=16000)
    assert plain_matcher.calls == len(plain_result.stages) == 1
    assert plain_result.score == pytest.approx(
        plain_matcher.best_match("quốc tài", floor=0.0).similarity
    )
    assert plain_result.score < alias_result.score
    assert plain_result.level != calibration.VERDICT_IGNORED or plain_result.score < 0.85

    # run(keywords=...) that differs from matcher keywords uses find_matches
    # filtered by normalized keyword.
    subset_matcher = CountingMatcher(["Cao Minh Quốc Thái", "Nguyễn Văn An"], threshold=0.80)
    subset_cascade = cascade.Cascade(FakeLight("Nguyễn Văn An"), matcher=subset_matcher)
    subset_result = subset_cascade.run(
        audio, sample_rate=16000, keywords=["nguyen van an"]
    )
    assert subset_matcher.calls == len(subset_result.stages) == 1
    assert subset_matcher.find_matches_calls == 1
    assert subset_matcher.best_match_calls == 0
    assert subset_result.score > 0.80

    # Reviewer probe: CountingMatcher(['nguyen van an'], threshold=0.5) must
    # have >=1 calls after run().
    probe = CountingMatcher(["nguyen van an"], threshold=0.5)
    probe_result = cascade.Cascade(FakeLight("Nguyễn Văn An"), matcher=probe).run(audio)
    assert probe.calls >= 1
    assert probe_result.score > 0.0


def test_acoustic_kws_keyword_vs_filler_text_independent():
    embeddings = {
        1.0: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        2.0: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        3.0: np.array([0.8, 0.2, 0.0], dtype=np.float32),
        4.0: np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    embedder = lambda audio: embeddings[float(np.asarray(audio).reshape(-1)[0])]
    scorer = AcousticKWS(["Cao Minh Quốc Thái"], embedder=embedder, threshold=0.1)
    scorer.fit(
        {"Cao Minh Quốc Thái": [np.array([1.0])]},
        filler_templates=[np.array([2.0])],
    )
    keyword_scores = scorer.score_audio(np.array([3.0, 0.0]))
    assert keyword_scores[0].keyword == "Cao Minh Quốc Thái"
    assert keyword_scores[0].raw_similarity > keyword_scores[0].filler_similarity
    assert keyword_scores[0].score > 0.1
    matches = scorer.find_matches(np.array([3.0, 0.0]))
    assert matches and matches[0].keyword == "Cao Minh Quốc Thái"
    unrelated = scorer.score_audio(np.array([4.0, 0.0]))[0]
    assert unrelated.score < keyword_scores[0].score
    with pytest.raises(RuntimeError):
        AcousticKWS(["x"], embedder=None).score_audio(np.zeros(16000, dtype=np.float32))


def test_alias_generation_filters_tune_and_confirms_heldout(tmp_path):
    variants = []
    for index, text in enumerate(("quốc tài", "thiêu văng bóng em")):
        wav = tmp_path / f"v{index}.wav"
        samples = np.full(1600, (index + 1) / 1000.0, dtype=np.float32)
        aliases.write_wav(wav, samples, sample_rate=16000)
        variants.append(wav)
    transcribe = lambda samples: "quốc tài" if float(np.asarray(samples).reshape(-1)[0]) * 1000 < 1.5 else "thiêu văng bóng em"
    collected = aliases.collect_mishearings(
        transcribe, "Cao Minh Quốc Thái", tmp_path, tts_paths=[variants[0]], snr_db=100.0
    )
    assert collected["variants_tested"] >= 1
    collected_phrase = aliases.collect_mishearings(
        transcribe, "thiếu vắng bóng em", tmp_path, tts_paths=[variants[1]], snr_db=100.0
    )
    assert any("thiêu" in item["alias"] for item in collected_phrase["candidates"])
    tune = aliases.filter_aliases_on_tune(
        "Cao Minh Quốc Thái",
        [{"alias": "quốc tài", "count": 2}],
        positive_texts=["quốc tài"],
        negative_texts=["cô gái", "con gái"],
        threshold=0.80,
    )
    assert tune["kept"] == ["quốc tài"] and tune["tune_fp_after"] == tune["tune_fp_before"]
    bad = aliases.filter_aliases_on_tune(
        "cô gái",
        [{"alias": "con gái", "count": 2}],
        positive_texts=["cô gái"],
        negative_texts=["con gái"],
        threshold=0.80,
    )
    assert bad["kept"] == [] and bad["rejected"]
    heldout = aliases.confirm_aliases_on_heldout(
        "Cao Minh Quốc Thái",
        ["quốc tài"],
        positive_texts=["quốc tài"],
        negative_texts=["con gái"],
        threshold=0.80,
    )
    assert heldout["confirmed"] == ["quốc tài"]
    assert heldout["heldout_fp_after"] == heldout["heldout_fp_before"]


class ExactFakeDiagnoseTranscriber:
    """Mirrors the real Transcriber.transcribe signature exactly."""

    def __init__(self): self.calls = []
    def transcribe(self, audio, language=None, vad_filter=True, beam_size=5):
        self.calls.append({"samples": int(np.asarray(audio).size), "language": language,
                           "vad_filter": vad_filter, "beam_size": beam_size})
        return [TranscriptSegment(0.0, 1.0, "Cao Minh Quốc Thái phát biểu")]


class FakeDiagnoseRecorder:
    def __init__(self, seconds=120.0): self.seconds = float(seconds)
    def record(self, duration, sample_rate=16000):
        samples = int(round(min(float(duration), self.seconds) * int(sample_rate)))
        return np.full(samples, 0.05, dtype=np.float32)


def test_diagnose_signature_matches_real_transcriber():
    real = inspect.signature(Transcriber.transcribe)
    fake = inspect.signature(ExactFakeDiagnoseTranscriber.transcribe)
    shape = lambda sig: [(name, p.kind, p.default) for name, p in sig.parameters.items()]
    assert shape(fake) == shape(real)


def test_diagnose_two_minute_command_with_fakes(tmp_path, capsys):
    fake_transcriber = ExactFakeDiagnoseTranscriber()
    output = tmp_path / "diagnose.json"
    code = diagnose.main(
        ["--duration", "120", "--names", "Cao Minh Quốc Thái,đường phố", "--output", str(output)],
        recorder=FakeDiagnoseRecorder(120.0),
        transcriber=fake_transcriber,
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["duration_requested_s"] == 120.0
    assert report["duration_recorded_s"] == pytest.approx(120.0)
    assert report["chunk_count"] == 24
    assert report["matches_total"] >= 1 and report["confirmed_total"] >= 1
    assert report["per_name"]["Cao Minh Quốc Thái"]["matches"] >= 1
    assert report["per_name"]["đường phố"]["matches"] == 0
    assert report["audio"]["rms_dbfs"] < 0 and "estimated_snr_db" in report["audio"]
    assert fake_transcriber.calls and fake_transcriber.calls[0]["language"] == "vi"
    assert fake_transcriber.calls[0]["vad_filter"] is True and fake_transcriber.calls[0]["beam_size"] == 5
    printed = capsys.readouterr().out
    assert any(char.isdigit() for char in printed)
