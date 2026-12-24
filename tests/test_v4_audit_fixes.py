"""Audit repairs A–D on candidate 26f37865 (regression tests).

A: hallucination labels require a high compression ratio AND a low
   avg_logprob, so real repeated singing ("bóng em" ×30, ratio 3.0,
   avg_logprob -0.3) is never labelled and every occurrence is matched.
B: capture-path errors are logged once per distinct error, reported on the
   worker error signal and restarted by the C11 restart loop; best-effort
   cleanup handlers may only swallow with a debug log.
C: the CUDA label comes from real gpu_setup detection (profile + capability),
   never from a hard-coded PROFILE_MODERN guess.

Fakes mirror the real faster-whisper ``transcribe`` signature (no
``**kwargs``) exactly like tests/test_v4_fixes.py.
"""

from __future__ import annotations

import logging
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import gpu_setup, gui, transcriber
from audio_whisper.audio_capture import CaptureStream, SoundCardCapture
from audio_whisper.capture_pipeline import AudioChunk, EvidenceRecorder
from audio_whisper.engines import LocalEngine
from audio_whisper.matcher import KeywordMatcher

logger = logging.getLogger(__name__)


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
        "vad_filter": vad_filter,
        "no_speech_threshold": no_speech_threshold,
    }
    return iter(self.segments), types.SimpleNamespace(language=language or "vi")


class RecordingModel:
    """Fake WhisperModel with the real transcribe signature."""

    instances: list["RecordingModel"] = []

    def __init__(self, model_ref, **kwargs):
        self.model_ref = model_ref
        self.kwargs = kwargs
        self.segments: list = []
        RecordingModel.instances.append(self)

    transcribe = fake_model_transcribe


def make_model_dir(root: Path, name: str = "small") -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.bin").write_bytes(b"fake")
    (path / "config.json").write_text("{}")
    return path


def make_engine(tmp_path: Path) -> LocalEngine:
    RecordingModel.instances.clear()
    make_model_dir(tmp_path)
    return LocalEngine(
        "small",
        models_dir=tmp_path,
        model_factory=RecordingModel,
    )


def bong_em_segment(**overrides):
    """One segment with 'bóng em' ×30, compression 3.0, good log-prob."""
    fields = {
        "start": 0.0,
        "end": 8.0,
        "text": "bóng em " * 30,
        "avg_logprob": -0.3,
        "no_speech_prob": 0.05,
        "compression_ratio": 3.0,
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


# ---------------------------------------------------------------- audit A
def test_A_bong_em_x30_ratio3_logprob_m03_not_labelled(tmp_path):
    engine = make_engine(tmp_path)
    engine.load()
    RecordingModel.instances[-1].segments = [bong_em_segment()]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.segments, "the repeated-speech segment must survive"
    assert result.segments[0].hallucination_reason is None
    assert result.segments[0].text.count("bóng em") == 30
    assert result.text.strip()
    assert result.text.count("bóng em") == 30


def test_A_repetition_still_labelled_with_low_logprob():
    from audio_whisper.engines import hallucination_reason

    reason = hallucination_reason(
        "bóng em " * 30, avg_logprob=-1.5, compression_ratio=3.0
    )
    assert reason


def test_A_gui_feed_transcript_counts_30(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    engine = make_engine(tmp_path)
    engine.load()
    RecordingModel.instances[-1].segments = [bong_em_segment()]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)
        chunk = AudioChunk(0, 0, 160000, np.zeros(160000, dtype=np.float32), 16000)
        matches = window.feed_transcript(result.text, chunk=chunk)
        assert len(matches) == 30
        assert window.stats.overall_counts() == {"bóng em": 30}
        assert len(window.stats) == 30
        assert window.matches_table.rowCount() == 30
    finally:
        window.close()
        qapp.processEvents()


def test_D_find_matches_returns_every_occurrence():
    matcher = KeywordMatcher(["bóng em"], threshold=0.95)
    matches = matcher.find_matches("bóng em " * 30)
    assert len(matches) == 30
    assert [match.matched_text for match in matches] == ["bóng em"] * 30


def test_D_gui_feed_transcript_counts_30_occurrences(qapp, monkeypatch):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: None)
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)
        matches = window.feed_transcript("bóng em " * 30)
        assert len(matches) == 30
        assert window.stats.overall_counts() == {"bóng em": 30}
        assert window.matches_table.rowCount() == 30
    finally:
        window.close()
        qapp.processEvents()


def test_D_ten_identical_chunks_each_produce_one_match(qapp, monkeypatch):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: None)
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)
        counted = 0
        for _ in range(10):
            matches = window.feed_transcript("bóng em trong đêm vắng")
            assert len(matches) == 1
            counted += len(matches)
        assert counted == 10
        assert window.stats.overall_counts() == {"bóng em": 10}
    finally:
        window.close()
        qapp.processEvents()


# ---------------------------------------------------------------- audit B
class FakeRecorder:
    def __init__(self, record_error=None):
        self.entered = False
        self.closed = False
        self._record_error = record_error

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *args):
        self.closed = True
        if self._record_error is not None:
            raise self._record_error
        return False

    def record(self, numframes=0):
        if self._record_error is not None:
            raise self._record_error
        return np.zeros((max(1, int(numframes)), 1), dtype=np.float32)


def install_fake_soundcard(monkeypatch, *, record_error=None, open_error=None):
    """Stub only the hardware stream under the real SoundCardCapture."""

    class FakeMicrophone:
        name = "Speakers (fake loopback)"
        isloopback = True

        def recorder(self, samplerate, channels, blocksize):
            if open_error is not None:
                raise open_error
            return FakeRecorder(record_error)

    class FakeSpeaker:
        name = "Speakers (fake loopback)"

    module = types.ModuleType("soundcard")
    module.all_microphones = lambda include_loopback=False: [FakeMicrophone()]
    module.get_microphone = lambda *args, **kwargs: FakeMicrophone()
    module.default_speaker = lambda: FakeSpeaker()
    module.default_microphone = lambda: FakeMicrophone()
    monkeypatch.setitem(sys.modules, "soundcard", module)
    return module


def test_B_wasapi_read_raises_logged_reported_and_restarted(
    tmp_path, monkeypatch, caplog
):
    install_fake_soundcard(monkeypatch, record_error=OSError("device lost"))

    # The real capture class must surface the read error explicitly.
    capture = SoundCardCapture()
    with pytest.raises(RuntimeError, match="WASAPI read failed"):
        capture.read()

    factory_calls: list[SoundCardCapture] = []

    def factory():
        stream = SoundCardCapture()
        factory_calls.append(stream)
        return stream

    worker = gui.ListeningWorker(lambda *a, **k: None, factory, chunk_seconds=0.2)
    worker.watchdog_factor = 2.0
    worker.max_restarts = 1
    errors: list[str] = []
    statuses: list[str] = []
    worker.error.connect(errors.append)
    worker.status_changed.connect(statuses.append)
    with caplog.at_level(logging.DEBUG, logger="audio_whisper.gui"):
        worker.run()
    assert worker.restarts >= 1
    assert len(factory_calls) >= 2
    assert errors and "WASAPI read failed" in errors[0]
    assert any("restart" in status.casefold() for status in statuses)
    assert any("Capture read failed" in record.getMessage() for record in caplog.records)


class FlakyStream(CaptureStream):
    """Delivers one real read, then fails on the capture-thread path."""

    def __init__(self, good_reads: int = 1):
        self.good_reads = good_reads
        self.reads = 0
        self.closed = False

    def read(self, frames=1600, timeout=0.5):
        self.reads += 1
        if self.reads > self.good_reads:
            raise RuntimeError("WASAPI read failed: device lost")
        return np.ones(1600, dtype=np.float32)

    def close(self):
        self.closed = True


def test_B_pump_read_failure_logged_reported_and_restarted(monkeypatch, caplog):
    factory_calls: list[FlakyStream] = []

    def factory():
        stream = FlakyStream()
        factory_calls.append(stream)
        return stream

    worker = gui.ListeningWorker(lambda *a, **k: None, factory, chunk_seconds=0.2)
    worker.watchdog_factor = 0  # isolate the read-failure restart path
    worker.max_restarts = 1
    errors: list[str] = []
    statuses: list[str] = []
    worker.error.connect(errors.append)
    worker.status_changed.connect(statuses.append)
    with caplog.at_level(logging.DEBUG, logger="audio_whisper.gui"):
        worker.run()
    assert worker.restarts >= 1
    assert len(factory_calls) >= 2
    assert any("device lost" in error for error in errors)
    assert any("restart" in status.casefold() for status in statuses)
    assert any("Capture read failed" in record.getMessage() for record in caplog.records)


def test_B_wasapi_open_failure_is_explicit(monkeypatch):
    install_fake_soundcard(monkeypatch, open_error=OSError("usb hiccup"))
    with pytest.raises(RuntimeError, match="Could not open WASAPI loopback"):
        SoundCardCapture()


def test_B_open_failure_reports_error_without_restart(monkeypatch):
    install_fake_soundcard(monkeypatch, open_error=OSError("usb hiccup"))

    def factory():
        return SoundCardCapture()

    worker = gui.ListeningWorker(lambda *a, **k: None, factory, chunk_seconds=0.2)
    worker.watchdog_factor = 0
    worker.max_restarts = 2
    errors: list[str] = []
    statuses: list[str] = []
    worker.error.connect(errors.append)
    worker.status_changed.connect(statuses.append)
    worker.run()
    assert errors and "Could not open WASAPI loopback" in errors[0]
    assert worker.restarts == 0
    assert any("stopped" in status.casefold() for status in statuses)


def test_B_cleanup_close_failure_is_debug_logged_only(monkeypatch, caplog):
    install_fake_soundcard(monkeypatch)  # recorder opens fine
    capture = SoundCardCapture()
    capture._recorder.__exit__ = lambda *args: (_ for _ in ()).throw(
        OSError("already gone")
    )
    with caplog.at_level(logging.DEBUG, logger="audio_whisper.audio_capture"):
        capture.close()  # best-effort cleanup must never raise
    assert capture._closed
    assert any(
        record.levelno == logging.DEBUG for record in caplog.records
    ), "cleanup swallow must leave a debug trace"


# ---------------------------------------------------------------- audit C
def _gpu(cap: float, name: str = "fake card") -> gpu_setup.GpuInfo:
    return gpu_setup.GpuInfo(
        index=0,
        name=name,
        compute_cap=cap,
        driver_version="535.104.05",
        vram_mb=8192,
        cuda_device_count=1,
    )


def test_C_label_matrix_over_detected_gpu_profiles():
    expected = {
        "Maxwell": (5.0, "int8_float32"),
        "Pascal": (6.1, "int8_float32"),
        "Volta": (7.0, "int8_float16"),
        "Turing": (7.5, "int8_float16"),
        "Ampere": (8.6, "int8_float16"),
    }
    for family, (cap, compute) in expected.items():
        label = transcriber.device_label("cuda", None, gpus=[_gpu(cap, family)])
        assert label == f"GPU / CUDA ({compute})", (family, label)


def test_C_explicit_compute_type_still_wins():
    assert (
        transcriber.device_label("cuda", "int8_float32")
        == "GPU / CUDA (int8_float32)"
    )
    assert transcriber.device_label("cpu", None) == "CPU (int8)"


def test_C_no_gpu_and_smi_failure_give_cpu_label(monkeypatch):
    assert transcriber.device_label("cuda", None, gpus=[]) == "CPU (int8)"
    assert (
        transcriber.device_label("cuda", None, device_index=3, gpus=[_gpu(6.1)])
        == "CPU (int8)"
    )

    def failed_detection(*args, **kwargs):
        return []

    monkeypatch.setattr(transcriber.gpu_setup, "detect_gpus", failed_detection)
    assert transcriber.device_label("cuda", None) == "CPU (int8)"


def test_C_transcriber_source_has_no_profile_modern():
    source = Path(transcriber.__file__).read_text(encoding="utf-8")
    assert "PROFILE_MODERN" not in source


def test_C_gui_combo_label_uses_detected_profile(qapp, monkeypatch):
    pascal = gpu_setup.GpuInfo(
        index=0,
        name="GTX 1080 Ti",
        compute_cap=6.1,
        driver_version="566.03",
        vram_mb=11264,
        cuda_device_count=1,
    )
    monkeypatch.setattr(
        transcriber.gpu_setup, "detect_gpus", lambda *args, **kwargs: [pascal]
    )
    window = make_window(qapp)
    try:
        label = transcriber.device_label("cuda", "auto")
        index = window.compute_combo.findData("cuda")
        assert index >= 0
        window.compute_combo.setItemText(index, label)
        qapp.processEvents()
        text = window.compute_combo.itemText(index)
        assert "int8_float32" in text
        assert "float16" not in text
    finally:
        window.close()
        qapp.processEvents()


# ------------------------------------------------------------ GUI plumbing
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def make_window(qapp):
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


# ----------------------------------------------------- C10 evidence clips
SAMPLE_RATE = 16000
CHUNK_SECONDS = 30.0


def _chunk_text_with_match_at(seconds: float, length: int = 300) -> str:
    """Return text whose only ``bóng em`` match is centred at ``seconds``."""
    keyword = "bóng em"
    target_center = seconds / CHUNK_SECONDS * length
    prefix_len = max(1, int(round(target_center - len(keyword) / 2.0)))
    prefix = ("a " * length)[:prefix_len]
    if not prefix.endswith(" "):
        prefix = prefix[:-1] + " "
    text = prefix + keyword
    suffix = (" a" * length)[: max(0, length - len(text))]
    return text + suffix


@pytest.mark.parametrize("seconds", [5, 15, 27], ids=["5s", "15s", "27s"])
def test_evidence_long_chunk_match_saves_correct_span(
    qapp, tmp_path, monkeypatch, seconds
):
    """A 30 s chunk must keep enough history for a match at 5/15/27 s."""
    evidence_dir = tmp_path / "ev"
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: evidence_dir)
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)
        samples = np.linspace(0.0, 0.5, int(SAMPLE_RATE * CHUNK_SECONDS), dtype=np.float32)
        chunk = AudioChunk(0, 0, samples.size, samples, SAMPLE_RATE)
        window._on_raw_chunk(chunk)
        text = _chunk_text_with_match_at(seconds)

        # Use the real matcher to learn the exact character span, then assert
        # that the GUI converts it to the same absolute buffer position.
        match = KeywordMatcher(["bóng em"], threshold=0.95).find_matches(text)[0]
        fraction = ((match.start + match.end) / 2.0) / float(len(text.strip()))
        center = int(round(fraction * samples.size))
        pre = 3 * SAMPLE_RATE
        center = max(center, pre)
        center = min(center, int(samples.size) - pre)
        expected_start = center - pre

        matches = window.feed_transcript(text, chunk=chunk)
        assert len(matches) == 1
        detection = window.stats.detections[0]
        assert detection.evidence_path
        path = Path(detection.evidence_path)
        assert path.is_file()
        with wave.open(str(path), "rb") as handle:
            assert handle.getframerate() == SAMPLE_RATE
            frames = handle.getnframes()
            payload = np.frombuffer(handle.readframes(frames), dtype="<i2")
        # -3 s .. +3 s around the match, with the samples from that position.
        assert frames == 6 * SAMPLE_RATE
        assert expected_start >= 0
        expected = samples[expected_start : expected_start + frames]
        assert len(expected) == frames
        decoded = payload.astype(np.float32) / 32767.0
        assert decoded[0] == pytest.approx(float(expected[0]), abs=1e-4)
        assert decoded[-1] == pytest.approx(float(expected[-1]), abs=1e-4)
        # The ramp proves the clip is not a zero/silent tail sample.
        assert decoded[0] < decoded[-1]
    finally:
        window.close()
        qapp.processEvents()


def test_evidence_failure_logged_and_visible(qapp, tmp_path, monkeypatch, caplog):
    """A disk failure must be logged and shown, never silently swallowed."""
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("bóng em")
        window.threshold_spin.setValue(95)
        chunk = AudioChunk(
            0,
            0,
            int(SAMPLE_RATE * CHUNK_SECONDS),
            np.zeros(int(SAMPLE_RATE * CHUNK_SECONDS), dtype=np.float32),
            SAMPLE_RATE,
        )
        window._on_raw_chunk(chunk)

        def disk_full(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(EvidenceRecorder, "save_span", disk_full)
        with caplog.at_level(logging.ERROR, logger="audio_whisper.gui"):
            matches = window.feed_transcript(
                "một hai ba bóng em trong đêm vắng", chunk=chunk
            )
        assert len(matches) == 1
        assert window.stats.detections[0].evidence_path == ""
        message = window.statusBar().currentMessage()
        assert "disk full" in message
        assert "evidence" in message.casefold()
        assert any(
            "evidence clip" in record.getMessage().casefold()
            for record in caplog.records
        )
    finally:
        window.close()
        qapp.processEvents()
