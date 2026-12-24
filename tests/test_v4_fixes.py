"""v4 regression tests for L1-L7, C10/C11/C14/C16 (offscreen, fakes only).

Every fake model uses an explicit faster-whisper ``transcribe`` signature (no
``**kwargs``); a wrong keyword therefore fails loudly instead of being silently
dropped by the old ``except TypeError`` fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import engines, gui, transcriber
from audio_whisper.audio_capture import CaptureStream
from audio_whisper.capture_pipeline import (
    AudioChunk,
    ChunkSpool,
    ChunkTiming,
    ContinuousCapture,
    EvidenceRecorder,
    TranscribeParams,
    TranscriptMerger,
    TranscriptionWorker,
    default_raw_audio_dir,
    format_behind,
    parse_temperature,
)
from audio_whisper.engines import (
    GroqEngine,
    HttpResponse,
    LocalEngine,
    OpenAICompatEngine,
    SegmentResult,
    TranscriptionResult,
    filter_segments,
    hallucination_reason,
    is_hallucination,
)
from audio_whisper.matcher import KeywordMatcher, syllable_score


# --------------------------------------------------------------- real fake
def fake_model_transcribe(
    self,
    audio,
    language=None,
    task="transcribe",
    beam_size=5,
    best_of=5,
    patience=1.0,
    length_penalty=1.0,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    temperature=(0.0,),
    compression_ratio_threshold=2.4,
    log_prob_threshold=-1.0,
    no_speech_threshold=0.6,
    condition_on_previous_text=True,
    prompt_reset_on_temperature=0.5,
    initial_prompt=None,
    prefix=None,
    suppress_blank=True,
    suppress_tokens=(-1,),
    without_timestamps=False,
    max_initial_timestamp=1.0,
    word_timestamps=False,
    prepend_punctuations="\"'“¿([{-",
    append_punctuations="\"'.。,，!！?？:：”)]}、",
    vad_filter=False,
    vad_parameters=None,
    max_new_tokens=None,
    chunk_length=30,
    clip_timestamps="0",
    hallucination_silence_threshold=None,
    hotwords=None,
    language_detection_threshold=None,
    language_detection_segments=1,
    log_progress=False,
    multilingual=False,
):
    self.transcribe_kwargs = {
        "language": language,
        "beam_size": beam_size,
        "temperature": temperature,
        "compression_ratio_threshold": compression_ratio_threshold,
        "log_prob_threshold": log_prob_threshold,
        "no_speech_threshold": no_speech_threshold,
        "condition_on_previous_text": condition_on_previous_text,
        "initial_prompt": initial_prompt,
        "word_timestamps": word_timestamps,
        "vad_filter": vad_filter,
        "vad_parameters": vad_parameters,
        "hotwords": hotwords,
    }
    return iter(self.segments), types.SimpleNamespace(language=language or "vi")


class RecordingModel:
    """Fake WhisperModel with the real transcribe signature."""

    instances: list["RecordingModel"] = []

    def __init__(self, model_ref, **kwargs):
        self.model_ref = model_ref
        self.kwargs = kwargs
        self.transcribe_kwargs: dict = {}
        self.segments: list = [
            types.SimpleNamespace(
                start=0.0,
                end=1.0,
                text="xin chào các bạn",
                avg_logprob=-0.2,
                no_speech_prob=0.1,
                compression_ratio=1.1,
            )
        ]
        RecordingModel.instances.append(self)

    transcribe = fake_model_transcribe


def make_model_dir(root: Path, name: str = "small") -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "model.bin").write_bytes(b"fake")
    (path / "config.json").write_text("{}")
    return path


def make_engine(tmp_path: Path, **kwargs) -> LocalEngine:
    RecordingModel.instances.clear()
    make_model_dir(tmp_path)
    return LocalEngine(
        "small",
        models_dir=tmp_path,
        model_factory=RecordingModel,
        **kwargs,
    )


class ScriptedTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def request(self, method, url, headers, body=None, timeout=60.0):
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "body": body}
        )
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def wav_response(text: str) -> HttpResponse:
    return HttpResponse(200, {}, json.dumps({"text": text}).encode())


# ------------------------------------------------------------------ C1/L1
def test_params_fake_model_records_gui_values(tmp_path):
    engine = make_engine(tmp_path)
    params = TranscribeParams(
        language="vi",
        beam_size=7,
        temperature=(0.0, 0.5, 1.0),
        no_speech_threshold=1.0,
        log_prob_threshold=-2.0,
        compression_ratio_threshold=3.1,
        vad_filter=False,
        word_timestamps=True,
    )
    engine.transcribe(np.zeros(1600, dtype=np.float32), params=params)
    kwargs = RecordingModel.instances[-1].transcribe_kwargs
    assert kwargs["no_speech_threshold"] == pytest.approx(1.0)
    assert kwargs["vad_filter"] is False
    assert kwargs["log_prob_threshold"] == pytest.approx(-2.0)
    assert kwargs["compression_ratio_threshold"] == pytest.approx(3.1)
    assert kwargs["temperature"] == (0.0, 0.5, 1.0)
    assert kwargs["beam_size"] == 7
    assert kwargs["word_timestamps"] is True
    assert kwargs["language"] == "vi"


def test_params_gui_worker_infer_chunk_reaches_real_model(tmp_path):
    engine = make_engine(tmp_path)
    worker = gui.ListeningWorker(engine, lambda: None, chunk_seconds=1.0)
    worker.transcribe_params = TranscribeParams(
        no_speech_threshold=1.0,
        vad_filter=False,
        temperature=(0.0, 0.2),
        log_prob_threshold=-1.5,
        compression_ratio_threshold=2.8,
    )
    chunk = AudioChunk(
        0, 0, 1600, np.zeros(1600, dtype=np.float32), 1600
    )
    result = worker._infer_chunk(chunk)
    assert result is not None
    kwargs = RecordingModel.instances[-1].transcribe_kwargs
    assert kwargs["no_speech_threshold"] == pytest.approx(1.0)
    assert kwargs["vad_filter"] is False
    assert kwargs["temperature"] == (0.0, 0.2)


def test_params_api_engines_accept_transcribe_params():
    transport = ScriptedTransport([wav_response("ok"), wav_response("ok")])
    params = TranscribeParams(
        language="en",
        no_speech_threshold=1.0,
        vad_filter=True,
        temperature=(0.0,),
    )
    groq = GroqEngine(["gsk_x"], transport=transport)
    assert groq.transcribe(np.zeros(1600, dtype=np.float32), params=params).text == "ok"
    assert b'name="language"' in transport.calls[0]["body"]
    assert b"en" in transport.calls[0]["body"]
    assert b"no_speech_threshold" not in transport.calls[0]["body"]

    openai = OpenAICompatEngine(
        base_url="http://localhost:9000",
        api_key="sk-x",
        model="whisper-1",
        transport=transport,
    )
    assert (
        openai.transcribe(np.zeros(1600, dtype=np.float32), params=params).text
        == "ok"
    )
    assert b"no_speech_threshold" not in transport.calls[1]["body"]


def test_params_no_typeerror_recall_fallback():
    root = Path(__file__).resolve().parents[1] / "audio_whisper"
    for name in ("gui.py", "engines.py", "capture_pipeline.py"):
        assert "except TypeError" not in (root / name).read_text(encoding="utf-8")


# ------------------------------------------------------------------ C2/L2
def test_raw_bong_em_thirty_times_kept_and_counted(tmp_path):
    engine = make_engine(tmp_path)
    RecordingModel.instances.clear()
    engine.load()
    model = RecordingModel.instances[-1]
    model.segments = [
        types.SimpleNamespace(
            start=0.0,
            end=8.0,
            text="bóng em " * 30,
            avg_logprob=-0.2,
            no_speech_prob=0.05,
            compression_ratio=1.5,
        )
    ]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text.count("bóng em") == 30
    assert len(result.segments) == 1
    assert result.segments[0].hallucination_reason is None


def test_hallucination_labels_without_deleting_segments():
    segment = SegmentResult(
        start=0.0,
        end=1.0,
        text="cảm ơn các bạn đã theo dõi",
        avg_logprob=-1.6,
        no_speech_prob=0.95,
        compression_ratio=3.2,
    )
    labelled = filter_segments([segment])
    assert len(labelled) == 1
    assert labelled[0].hallucination_reason
    assert "suspected hallucination" not in labelled[0].text
    raw = TranscriptMerger()
    chunk = AudioChunk(0, 0, 1600, np.zeros(1600, dtype=np.float32), 1600)
    raw.add_result(
        chunk,
        TranscriptionResult(text=segment.text, segments=tuple(labelled)),
    )
    line = raw.raw_entries[0].format()
    assert "[suspected hallucination:" in line
    assert "cảm ơn các bạn đã theo dõi" in line
    assert raw.raw_segment_total == 1
    assert raw.post_filter_segment_total == 0


def test_raw_ten_identical_chunks_all_shown_and_matched():
    merger = TranscriptMerger()
    for index in range(10):
        chunk = AudioChunk(
            index,
            index * 100,
            (index + 1) * 100,
            np.zeros(100, dtype=np.float32),
            100,
        )
        merger.add_result(
            chunk,
            TranscriptionResult(
                text="xin chào các bạn",
                segments=(
                    SegmentResult(
                        start=0.0,
                        end=1.0,
                        text="xin chào các bạn",
                        avg_logprob=-0.1,
                        no_speech_prob=0.01,
                        compression_ratio=1.1,
                    ),
                ),
            ),
        )
    assert len(merger.segments) == 10
    matcher = KeywordMatcher(["xin chào"], threshold=0.8)
    assert sum(1 for segment in merger.segments if matcher.find_matches(segment.text)) == 10


def test_hallucination_repetition_requires_low_confidence():
    assert hallucination_reason("bóng em " * 30) is None
    assert hallucination_reason(
        "bóng em " * 30, avg_logprob=-1.5, compression_ratio=3.0
    )


# ------------------------------------------------------------------ C3/L3
def test_prompt_no_keyword_leak_and_hotwords_off_by_default(tmp_path):
    engine = make_engine(tmp_path, keywords=["cô gái"], hotwords="cô gái")
    engine.transcribe(np.zeros(1600, dtype=np.float32))
    kwargs = RecordingModel.instances[-1].transcribe_kwargs
    assert not kwargs["initial_prompt"]
    assert kwargs["hotwords"] is None
    assert "Từ khóa cần chú ý" not in result_text(engine)


def test_prompt_hotwords_optional_switch(tmp_path):
    engine = make_engine(
        tmp_path, hotwords="cô gái", use_hotwords=True, keywords=["cô gái"]
    )
    engine.transcribe(np.zeros(1600, dtype=np.float32))
    assert RecordingModel.instances[-1].transcribe_kwargs["hotwords"] == "cô gái"


def result_text(engine):
    return getattr(engine, "_last_text", "") or ""


# --------------------------------------------------------------- C4 matcher
def test_matcher_syllable_rejects_correct_lookalikes():
    matcher = KeywordMatcher(["cô gái"], threshold=0.80)
    assert matcher.find_matches("có gì cả") == []
    assert matcher.find_matches("con gái") == []


def test_matcher_syllable_accepts_tone_and_diacritic_variants():
    matcher = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.95)
    matches = matcher.find_matches("thiêu văng bóng em")
    assert len(matches) == 1
    assert matches[0].similarity >= 0.95
    assert matches[0].matched_text == "thiêu văng bóng em"


def test_matcher_threshold_95_rejects_old_0923_case():
    matcher = KeywordMatcher(["cô gái"], threshold=0.95)
    assert matcher.find_matches("con gái") == []
    assert matcher.find_matches("có gì cả") == []


def test_matcher_span_across_chunk_boundaries():
    matcher = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.95)
    matches = matcher.find_matches_across(["thiêu văng", "bóng em"])
    assert len(matches) == 1
    assert "bóng em" in matches[0].matched_text


def test_matcher_single_syllable_is_stricter():
    assert syllable_score("cô", "có") < 0.95
    assert KeywordMatcher(["cô"], threshold=0.80).find_matches("có") == []
    assert KeywordMatcher(["cô"], threshold=0.80).find_matches("cô")


# ------------------------------------------------------------------ C5/L5
def test_temperature_default_fallback_and_gui_parse():
    assert TranscribeParams().temperature == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert parse_temperature("0.0, 0.2,1.0") == (0.0, 0.2, 1.0)
    assert parse_temperature("0.3") == (0.3,)


def test_temperature_values_reach_model(tmp_path):
    engine = make_engine(tmp_path)
    params = TranscribeParams(temperature=(0.0, 0.4, 0.8))
    engine.transcribe(np.zeros(1600, dtype=np.float32), params=params)
    assert RecordingModel.instances[-1].transcribe_kwargs["temperature"] == (
        0.0,
        0.4,
        0.8,
    )


# ------------------------------------------------------------------ C6/L6
def test_label_comes_from_compute_type_not_hard_coded_float16():
    assert transcriber.device_label("cuda", "int8_float32") == "GPU / CUDA (int8_float32)"
    assert all("float16" not in label for label, _value in transcriber.DEVICE_CHOICES)


# ------------------------------------------------------------------ C7/L7
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _make_window(qapp, tmp_path):
    class FakeAlerter:
        muted = False

        def stop(self, mute: bool = False):
            pass

        def unmute(self):
            pass

        def alert_async(self, *args, **kwargs):
            pass

    class FakeTranscriber:
        def transcribe(
            self,
            samples,
            params=None,
            *,
            language=None,
            prompt=None,
            merge_previous=False,
        ):
            return []

    window = gui.MainWindow(
        alerter=FakeAlerter(),
        transcriber_factory=lambda *args: FakeTranscriber(),
    )
    window.show()
    qapp.processEvents()
    return window


def test_layout_scroll_advanced_splitter_1366_and_1920(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QScrollArea, QSplitter

    evidence = Path(os.environ.get("AGENTOS_EVIDENCE", tmp_path / "evidence"))
    evidence.mkdir(parents=True, exist_ok=True)
    window = _make_window(qapp, tmp_path)
    try:
        assert isinstance(window.settings_scroll, QScrollArea)
        assert window.advanced_group is not None
        assert window.advanced_toggle.isChecked() is False
        assert window.advanced_content.isVisible() is False
        assert window.findChild(QSplitter) is not None
        for width, height in ((1366, 768), (1920, 1080)):
            window.resize(width, height)
            qapp.processEvents()
            # Reachability: every settings widget is either visible or a child
            # of the scroll area's scrollable widget.
            for widget in (
                window.keyword_input,
                window.model_combo,
                window.no_speech_spin,
                window.temperature_input,
            ):
                assert (
                    widget.isVisible()
                    or window.settings_scroll.widget().isAncestorOf(widget)
                )
            shot = window.save_screenshot(
                evidence / f"v4_layout_{width}x{height}.png"
            )
            assert shot.is_file() and shot.stat().st_size > 5000
    finally:
        window.close()
        qapp.processEvents()


def _window_rect(window, widget):
    from PyQt6.QtCore import QPoint, QRect

    return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())


def _assert_layout_no_overlap(qapp, tmp_path, width, height):
    window = _make_window(qapp, tmp_path)
    try:
        window.setFixedSize(width, height)
        window.advanced_group.setChecked(False)
        qapp.processEvents()

        assert window.settings_scroll.viewport().height() >= 150
        assert window.raw_box.height() >= 80

        table_rect = _window_rect(window, window.matches_table)
        for button in (
            window.play_evidence_button,
            window.open_evidence_button,
        ):
            assert not _window_rect(window, button).intersects(table_rect)

        assert window.advanced_group.isChecked() is False
        assert window.advanced_toggle.isChecked() is False
        assert window.advanced_content.isVisible() is False

        for label in (
            window.behind_label,
            window.timing_label,
            window.raw_audio_label,
        ):
            assert label.height() >= label.fontMetrics().height()

        window.advanced_group.setChecked(True)
        qapp.processEvents()
        assert window.advanced_content.isVisible() is True
        assert window.compute_type_combo.isVisible() is True
        assert window.compute_type_combo.height() > 0
    finally:
        window.close()
        qapp.processEvents()


def test_layout_no_overlap_1366x768(qapp, tmp_path):
    _assert_layout_no_overlap(qapp, tmp_path, 1366, 768)


def test_layout_no_overlap_1920x1080(qapp, tmp_path):
    _assert_layout_no_overlap(qapp, tmp_path, 1920, 1080)


# --------------------------------------------------------- C10/C16 evidence
def test_evidence_recorder_saves_minus3_plus3_wav_and_rotates(tmp_path):
    recorder = EvidenceRecorder(
        tmp_path, sample_rate=100, max_files=2, max_bytes=10_000_000
    )
    chunk = AudioChunk(
        0, 0, 1000, np.full(1000, 0.1, dtype=np.float32), 100
    )
    recorder.append_chunk(chunk)
    path = recorder.request_match(500, label="cô gái", chunk_id=0)
    assert path is not None and path.is_file()
    with wave.open(str(path), "rb") as handle:
        assert handle.getnframes() == pytest.approx(600, abs=2)
    for index in range(1, 4):
        recorder.save_span(0, 1000, label=str(index))
    assert len(recorder.files) == 2


def test_evidence_and_play_buttons_save_match_clip(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    window = _make_window(qapp, tmp_path)
    try:
        assert window.play_evidence_button is not None
        assert window.open_evidence_button is not None
        assert window.matches_table.columnCount() >= 6
        window.keyword_input.setPlainText("xin chào")
        window.mute_button.setChecked(True)
        chunk = AudioChunk(
            0, 0, 160000, np.zeros(160000, dtype=np.float32), 16000
        )
        window._on_raw_chunk(chunk)
        matches = window.feed_transcript(
            "một hai ba bốn năm xin chào các bạn", chunk=chunk
        )
        assert len(matches) == 1
        assert window.matches_table.rowCount() == 1
        assert window._evidence_by_row
        assert window.stats.detections[0].matched_text
        assert window.stats.detections[0].evidence_path
    finally:
        window.close()
        qapp.processEvents()


def test_rawdir_default_per_platform_and_gui_toggle(qapp, tmp_path, monkeypatch):
    win_dir = default_raw_audio_dir(
        platform="win32", environ={"LOCALAPPDATA": str(tmp_path)}, home=tmp_path
    )
    assert win_dir == tmp_path / "audio-whisper" / "raw-audio"
    linux_dir = default_raw_audio_dir(platform="linux", environ={}, home=tmp_path)
    assert linux_dir == tmp_path / ".local" / "share" / "audio-whisper" / "raw-audio"

    monkeypatch.setattr(gui, "default_raw_audio_dir", lambda: tmp_path / "raw")
    window = _make_window(qapp, tmp_path)
    try:
        assert window.open_raw_audio_button.isEnabled() is False
        window.save_raw_audio_checkbox.setChecked(True)
        qapp.processEvents()
        assert window._raw_recorder is not None
        assert str(tmp_path / "raw") in window.raw_audio_label.text()
        assert window.open_raw_audio_button.isEnabled() is True
        window.save_raw_audio_checkbox.setChecked(False)
        qapp.processEvents()
        assert window._raw_recorder is None
        assert window.open_raw_audio_button.isEnabled() is False
    finally:
        window.close()
        qapp.processEvents()


# ------------------------------------------------------------ C11/C14 timing
class SilentCapture(CaptureStream):
    def __init__(self):
        self.reads = 0
        self.closed = False

    def read(self, frames=1600, timeout=0.5):
        self.reads += 1
        return np.zeros(0, dtype=np.float32)

    def close(self):
        self.closed = True


def test_watchdog_silent_source_errors_and_restarts():
    factory_calls: list[SilentCapture] = []

    def factory():
        capture = SilentCapture()
        factory_calls.append(capture)
        return capture

    worker = gui.ListeningWorker(lambda *a, **k: None, factory, chunk_seconds=0.2)
    worker.watchdog_factor = 1.0
    worker.max_restarts = 1
    errors: list[str] = []
    statuses: list[str] = []
    worker.error.connect(errors.append)
    worker.status_changed.connect(statuses.append)
    worker.run()
    assert worker.restarts >= 1
    assert errors and "silent" in errors[0].casefold()
    assert any("restart" in status.casefold() for status in statuses)
    assert len(factory_calls) >= 2


def test_latency_behind_includes_fill_and_in_progress():
    capture = ContinuousCapture(sample_rate=100, chunk_seconds=10, overlap_seconds=1)
    capture.feed(np.ones(250, dtype=np.float32))
    assert capture.fill_seconds == pytest.approx(2.5)

    timing = ChunkTiming(
        chunk_id=1,
        t_last_sample=0.0,
        t_enqueued=0.0,
        t_transcribe_start=0.2,
        t_transcribe_end=1.0,
        t_shown=1.2,
    )
    chunk_seconds = 1.0
    assert timing.latency <= chunk_seconds + timing.processing_time + 1.0
    assert "latency" in timing.format()
    assert "running behind" in format_behind(3.0, 2)


def test_behind_counts_in_progress_and_fill():
    worker = gui.ListeningWorker(lambda *a, **k: None, lambda: None, chunk_seconds=1)
    worker._in_progress_seconds = 2.0
    capture = ContinuousCapture(sample_rate=100, chunk_seconds=10, overlap_seconds=1)
    capture.feed(np.ones(300, dtype=np.float32))
    seen: list[tuple[float, int]] = []
    worker.behind_changed.connect(lambda s, c: seen.append((s, c)))
    worker._emit_behind(capture)
    assert seen and seen[-1][0] >= 3.0
    assert seen[-1][1] == 1


# --------------------------------------------------------------- C8 presets
def _tree_hashes(root: Path) -> dict[str, str]:
    ignored = {"__pycache__", ".pytest_cache", ".mypy_cache"}
    hashes: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in ignored for part in path.parts):
            continue
        hashes[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return hashes


def test_measure_presets_dry_run_grid_and_no_tracked_changes(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts" / "measure_presets.py"
    assert script.is_file()
    before = _tree_hashes(repo)
    output_dir = tmp_path / "measure"
    process = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dry-run",
            "--out",
            str(output_dir),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "AGENTOS_SCRATCH": str(tmp_path)},
    )
    assert process.returncode == 0, process.stdout + process.stderr
    payload = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    assert payload["measurement"].startswith("NOT MEASURED")
    assert payload["mode"] == "dry-run"
    assert payload["grid"]["cells_per_class"] == 2 * 3 * 2
    assert payload["grid"]["total_cells"] == 2 * 3 * 2 * len(payload["audio_classes"])
    assert payload["audio_classes"] == [
        "clean",
        "noise_20db",
        "noise_10db",
        "noise_5db",
        "noise_0db",
        "zoom",
        "music",
        "keyword30",
    ]
    for name in payload["audio_classes"]:
        cells = [cell for cell in payload["cells"] if cell["class"] == name]
        assert len(cells) == 2 * 3 * 2
        assert {cell["chunk_seconds"] for cell in cells} == {10, 30}
        assert {cell["no_speech_label"] for cell in cells} == {"0.6", "0.95", "off (1.0)"}
    assert (output_dir / "summary.md").is_file()
    after = _tree_hashes(repo)
    assert after == before, "measure_presets.py must not modify tracked source files"


def test_gui_presets_are_provisional_and_apply(qapp, tmp_path):
    window = _make_window(qapp, tmp_path)
    try:
        names = {
            window.preset_combo.itemText(index)
            for index in range(window.preset_combo.count())
        }
        assert {"Clear speech", "Zoom / noisy speech", "Music"} <= names
        assert "provisional" in window.preset_combo.toolTip().casefold()
        for name in ("Clear speech", "Zoom / noisy speech", "Music"):
            preset = gui.PRESETS[name]
            window.preset_combo.setCurrentText(name)
            qapp.processEvents()
            assert window.no_speech_spin.value() == pytest.approx(
                preset["no_speech_threshold"]
            )
            assert window.vad_checkbox.isChecked() is preset["vad_filter"]
            assert window.chunk_seconds_spin.value() == preset["chunk_seconds"]
    finally:
        window.close()
        qapp.processEvents()

# ------------------------------------------- every occurrence (C4 continuation)
def test_matcher_returns_every_non_overlapping_occurrence():
    # 95% is the strict threshold used for these assertions.
    matcher = KeywordMatcher(["bóng em"], threshold=0.95)
    assert matcher.threshold == pytest.approx(0.95)
    matches = matcher.find_matches("bóng em " * 30)
    assert len(matches) == 30
    assert all(match.keyword == "bóng em" for match in matches)
    starts = [match.start for match in matches]
    assert starts == sorted(starts)
    for previous, current in zip(matches, matches[1:]):
        assert previous.end < current.start
    assert matches[0].matched_text.strip() == "bóng em"


def test_gui_counts_every_occurrence_in_one_segment(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev"
    )
    window = _make_window(qapp, tmp_path)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)  # 95% threshold, stated explicitly
        chunk = AudioChunk(
            0, 0, 160000, np.zeros(160000, dtype=np.float32), 16000
        )
        matches = window.feed_transcript("bóng em " * 30, chunk=chunk)
        assert len(matches) == 30
        assert window.stats.overall_counts() == {"bóng em": 30}
        assert len(window.stats) == 30
        assert window.matches_table.rowCount() == 30
        detections = window.stats.detections
        assert all(
            detection.matched_text.strip() == "bóng em"
            for detection in detections
        )
        assert all(
            detection.span_start < detection.span_end
            for detection in detections
        )
        # Rows carry the exact span for highlighting, not one shared best.
        assert len({(d.span_start, d.span_end) for d in detections}) == 30
        assert "30 detections" in window.summary_label.text()
    finally:
        window.close()
        qapp.processEvents()


def test_gui_counts_every_occurrence_across_ten_chunks(
    qapp, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev"
    )
    window = _make_window(qapp, tmp_path)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)  # 95% threshold, stated explicitly
        total = 0
        for index in range(10):
            chunk = AudioChunk(
                index,
                index * 16000,
                (index + 1) * 16000,
                np.zeros(16000, dtype=np.float32),
                16000,
            )
            total += len(
                window.feed_transcript("bóng em trong đêm vắng", chunk=chunk)
            )
        assert total == 10
        assert window.stats.overall_counts() == {"bóng em": 10}
        assert len(window.stats) == 10
        assert window.matches_table.rowCount() == 10
    finally:
        window.close()
        qapp.processEvents()
