"""Part B: gapless capture, spill queue, overlap merge, raw transcript GUI."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from audio_whisper.capture_pipeline import (
    AudioChunk,
    ChunkSpool,
    ContinuousCapture,
    RawAudioRecorder,
    RawTranscriptEntry,
    TranscribeParams,
    TranscriptMerger,
    TranscriptionWorker,
    format_behind,
)
from audio_whisper.engines import SegmentResult, TranscriptionResult, WordResult


def make_chunk(chunk_id: int, start: float, end: float, rate: int = 100):
    samples = np.zeros(max(1, int(round((end - start) * rate))), dtype=np.float32)
    return AudioChunk(chunk_id, int(start * rate), int(end * rate), samples, rate)


def result_with_words(words, text=None):
    word_objs = tuple(
        WordResult(word=word, start=start, end=end) for word, start, end in words
    )
    return TranscriptionResult(
        text=text if text is not None else " ".join(item[0] for item in words),
        segments=(
            SegmentResult(
                start=words[0][1] if words else 0.0,
                end=words[-1][2] if words else 0.0,
                text=text if text is not None else " ".join(w[0] for w in words),
                avg_logprob=-0.4,
                no_speech_prob=0.01,
                compression_ratio=1.2,
                words=word_objs,
            ),
        ),
    )


# ------------------------------------------------------------------ continuity
def test_every_sample_index_is_covered_no_gaps(tmp_path):
    spool = ChunkSpool(tmp_path)
    capture = ContinuousCapture(
        sample_rate=100, chunk_seconds=10, overlap_seconds=1.5, spool=spool
    )
    emitted = []
    for _ in range(25):
        emitted.extend(capture.feed(np.ones(100, dtype=np.float32)))
    emitted.extend(capture.finish())
    coverage = np.zeros(capture.total_samples, dtype=np.int32)
    for chunk in emitted:
        coverage[chunk.start_sample : chunk.end_sample] += 1
    assert capture.total_samples == 2500
    assert coverage.min() >= 1, "every sample must be in at least one chunk"
    assert spool.pushed == len(emitted)
    starts = [chunk.start_sample for chunk in emitted]
    assert starts == sorted(starts)
    # Overlap is real, not a gap.
    assert emitted[1].start_sample < emitted[0].end_sample
    spool.close()


def test_spool_spills_to_disk_and_never_drops(tmp_path):
    spool = ChunkSpool(tmp_path)
    for index in range(5):
        spool.push(make_chunk(index, index, index + 1))
    assert spool.pending_chunks() == 5
    assert len(list(tmp_path.glob("*.npy"))) == 5
    ids = [spool.pop().chunk_id for _ in range(5)]  # type: ignore[union-attr]
    assert ids == [0, 1, 2, 3, 4]
    assert spool.pending_chunks() == 0
    assert not list(tmp_path.glob("*.npy"))
    spool.close()


class SlowModel:
    def __init__(self, delay: float = 0.01):
        self.delay = delay
        self.calls: list[int] = []
        self.lock = threading.Lock()

    def transcribe(self, samples, params=None):
        time.sleep(self.delay)
        chunk_id = int(round(float(np.asarray(samples).reshape(-1)[0])))
        with self.lock:
            self.calls.append(chunk_id)
        return result_with_words([("kw", 0.0, 0.2)])


def test_slow_model_makes_backlog_grow_without_loss(tmp_path):
    rate = 100
    spool = ChunkSpool(tmp_path)
    chunk_samples = 10  # 0.1 s chunks at 100 Hz
    for index in range(20):
        samples = np.full(chunk_samples, float(index), dtype=np.float32)
        start = index * chunk_samples
        spool.push(AudioChunk(index, start, start + chunk_samples, samples, rate))
    # 0.3 s for 0.1 s of audio: a 3x-slower-than-real-time fake model.
    model = SlowModel(delay=0.3)
    stop = threading.Event()
    processed: list[int] = []
    worker = TranscriptionWorker(
        model,
        spool,
        stop_event=stop,
        on_result=lambda chunk, _result: processed.append(chunk.chunk_id),
    )
    assert spool.pending_chunks() == 20, "queue grows instead of dropping"
    worker.start()
    deadline = time.monotonic() + 15
    while spool.pending_chunks() and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    worker.join(3)
    assert sorted(processed) == list(range(20)), "no chunk may be dropped"
    assert sorted(model.calls) == list(range(20))
    spool.close()


# --------------------------------------------------------------- merge / dedup
def test_overlap_dedup_only_same_word_within_300ms():
    merger = TranscriptMerger()
    first = make_chunk(0, 0, 10)
    merger.add_result(
        first,
        result_with_words([("kw", 9.0, 9.2), ("kw", 9.5, 9.7)]),
    )
    second = make_chunk(1, 8.5, 18.5)
    # 0.6 s relative == 9.1 s absolute: duplicate of 9.0.
    # 2.0 s relative == 10.5 s absolute: genuine repeat, kept.
    new = merger.add_result(
        second,
        result_with_words([("kw", 0.6, 0.8), ("kw", 2.0, 2.2), ("new", 3.0, 3.2)]),
    )
    words = [word for segment in merger.segments for word in segment.words]
    assert [word.word for word in words].count("kw") == 3
    assert any(word.word == "new" for word in words)
    assert [segment.start for segment in new] == sorted(
        segment.start for segment in new
    )
    assert new[0].start >= first.start_seconds


def test_boundary_word_at_10s_cut_appears_once():
    merger = TranscriptMerger()
    merger.add_result(make_chunk(0, 0, 10), result_with_words([("biên", 9.98, 10.0)]))
    merger.add_result(make_chunk(1, 8.5, 18.5), result_with_words([("biên", 1.48, 1.50)]))
    text = merger.transcript
    assert text.count("biên") == 1


def test_boundary_word_at_30s_api_cut_appears_once():
    merger = TranscriptMerger()
    merger.add_result(make_chunk(0, 0, 30), result_with_words([("mốc", 29.9, 30.0)]))
    merger.add_result(make_chunk(1, 28.5, 58.5), result_with_words([("mốc", 1.4, 1.5)]))
    assert merger.transcript.count("mốc") == 1


def test_repeated_words_inside_one_chunk_are_kept():
    merger = TranscriptMerger()
    merger.add_result(
        make_chunk(0, 0, 10),
        result_with_words([("dinh", 1.0, 1.2), ("dinh", 1.5, 1.7), ("dinh", 2.0, 2.2)]),
    )
    assert merger.transcript.count("dinh") == 3


# ------------------------------------------------------------ raw transcript
def test_raw_entry_format_has_every_metric_and_zero_segment_rms():
    merger = TranscriptMerger()
    chunk = AudioChunk(3, 3000, 4000, np.full(1000, 0.5, dtype=np.float32), 100)
    merger.add_result(chunk, result_with_words([("xin chào", 1.0, 1.4)]))
    merged_line = merger.raw_entries[0].format()
    assert "chunk 0003" in merged_line
    assert "31.000" in merged_line and "31.400" in merged_line
    assert "avg_logprob=-0.400" in merged_line
    assert "no_speech_prob=0.010" in merged_line
    assert "compression_ratio=1.200" in merged_line
    empty = make_chunk(4, 40, 50)
    merger.add_result(empty, TranscriptionResult(text=""))
    zero_line = merger.raw_entries[-1].format()
    assert "0 segments" in zero_line
    assert "rms=0.0000" in zero_line
    assert "chunk 0004" in zero_line


def test_format_behind_is_explicit():
    text = format_behind(12.34, 4)
    assert "12.3 s" in text
    assert "4 chunks waiting" in text
    assert "smaller model" in text and "int8" in text


# ------------------------------------------------------------------- params
def test_transcribe_params_defaults_and_light_vad_opt_in():
    params = TranscribeParams()
    kwargs = params.kwargs()
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["vad_filter"] is False
    assert kwargs["word_timestamps"] is True
    assert kwargs["no_speech_threshold"] == pytest.approx(0.6)
    assert kwargs["log_prob_threshold"] == pytest.approx(-1.0)
    assert kwargs["compression_ratio_threshold"] == pytest.approx(2.4)
    light = params.with_overrides(vad_filter=True).kwargs()
    assert light["vad_parameters"]["min_silence_duration_ms"] == 450
    assert light["vad_parameters"]["speech_pad_ms"] == 200


# --------------------------------------------------------- worker / API retry
class FlakyModel:
    def __init__(self, fail_once: set[int] | None = None):
        self.fail_once = fail_once or set()
        self.attempts: dict[int, int] = {}
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def transcribe(self, samples, params=None):
        chunk_id = int(round(float(np.asarray(samples).reshape(-1)[0])))
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.attempts[chunk_id] = self.attempts.get(chunk_id, 0) + 1
            attempt = self.attempts[chunk_id]
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        if chunk_id in self.fail_once and attempt == 1:
            raise RuntimeError("temporary API failure")
        return result_with_words([("kw", 0.0, 0.2)])


def test_api_parallel_is_bounded_reassembled_in_order_and_retries(tmp_path):
    rate = 100
    spool = ChunkSpool(tmp_path)
    for index in range(6):
        samples = np.full(100, float(index), dtype=np.float32)
        spool.push(AudioChunk(index, index * rate, (index + 1) * rate, samples, rate))
    model = FlakyModel(fail_once={2})
    stop = threading.Event()
    stop.set()  # drain what is already queued, then exit
    processed: list[int] = []
    statuses: list[str] = []
    errors: list[str] = []
    worker = TranscriptionWorker(
        model,
        spool,
        parallel=3,
        api_mode=True,
        max_retries=2,
        stop_event=stop,
        on_result=lambda chunk, _result: processed.append(chunk.chunk_id),
        on_status=statuses.append,
        on_error=errors.append,
    )
    worker.run()
    assert processed == [0, 1, 2, 3, 4, 5], "results are reassembled in order"
    assert not errors
    assert 1 < model.max_active <= 3, "parallelism is bounded"
    assert model.attempts[2] == 2
    assert any("retry" in status for status in statuses)
    spool.close()


# ---------------------------------------------------------------- raw audio
def test_raw_audio_wav_rotation_contains_sample_indices(tmp_path):
    recorder = RawAudioRecorder(tmp_path, sample_rate=100, max_files=2)
    paths = [
        recorder.write_chunk(
            AudioChunk(index, index * 100, (index + 1) * 100, np.zeros(100, np.float32), 100)
        )
        for index in range(3)
    ]
    assert len(recorder.files) == 2
    assert not paths[0].exists()
    assert paths[-1].exists()
    assert "2-200-300" in paths[-1].name


# ------------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_gui_raw_transcript_highlights_without_filtering(qapp, tmp_path):
    from audio_whisper import gui

    window = gui.MainWindow(transcriber_factory=lambda *args: object())
    try:
        window.keyword_input.setPlainText("xin chào")
        entry = RawTranscriptEntry(
            chunk_id=7,
            start=70.0,
            end=73.5,
            text="xin chào các bạn, đây là bản tin",
            avg_logprob=-0.5,
            no_speech_prob=0.02,
            compression_ratio=1.4,
        )
        window.append_raw_entry(entry)
        plain = window.raw_log_text()
        assert "chunk 0007" in plain
        assert "xin chào các bạn, đây là bản tin" in plain, (
            "non-keyword words must not be filtered out"
        )
        assert "avg_logprob=-0.500" in plain
        assert "compression_ratio=1.400" in plain
        assert "background-color" in window.raw_log_view.toHtml()
        window.auto_scroll_checkbox.setChecked(False)
        window.auto_scroll_checkbox.setChecked(True)
        log = window.save_raw_log(tmp_path / "raw.log")
        assert log is not None and "chunk 0007" in log.read_text(encoding="utf-8")
        window.set_behind(12.5, 4)
        assert "12.5 s" in window.behind_label.text()
        assert "4 chunks waiting" in window.behind_label.text()
        assert window.chunk_seconds_spin.value() == 10
        assert window.api_chunk_seconds_spin.value() == 30
        assert window.api_parallel_spin.value() == 3
        assert window.chunk_seconds() == 10
        assert window.chunk_seconds(api_mode=True) == 30
        assert window.api_parallel() == 3
        assert window.no_speech_spin.value() == pytest.approx(0.6)
        assert window.log_prob_spin.value() == pytest.approx(-1.0)
        window.no_speech_spin.setValue(0.75)
        window.log_prob_spin.setValue(-1.25)
        window.set_raw_audio_directory(tmp_path)
        chunk = AudioChunk(0, 0, 100, np.full(100, 0.1, dtype=np.float32), 100)
        wav = window.write_raw_chunk(chunk)
        assert wav is not None and wav.exists()
        assert "0-0-100" in wav.name
        assert window._raw_recorder is not None
        assert window._raw_recorder.files == [wav]
    finally:
        window.close()
        qapp.processEvents()


# ------------------------------------------------------------- recall script
def test_recall_script_help_models_and_not_measured(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "recall_test.py"
    help_run = subprocess.run(
        [sys.executable, str(script), "--help"], capture_output=True, text=True
    )
    assert help_run.returncode == 0
    assert "--models" in help_run.stdout
    out = tmp_path / "recall.json"
    run = subprocess.run(
        [sys.executable, str(script), "--models", "tiny", "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0
    combined = run.stdout + run.stderr
    assert "NOT MEASURED" in combined
    assert out.exists()
    assert "NOT MEASURED" in out.read_text(encoding="utf-8")
