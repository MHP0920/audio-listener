"""PyQt6 GUI for audio-whisper.

Mission E runtime wiring: detections for both the ``loopback`` and ``mic``
streams go through ``runtime.MissionERuntime.score_transcript``; the Runtime
consumes ``feedback`` (per-name thresholds and approved aliases), ``multihyp``
(learned confusion costs when enabled), ``calibration`` (persisted
probability thresholds when enabled), ``cascade`` (grey-zone escalation) and
``two_streams`` (source labels and cross-stream de-duplication).
"""

from __future__ import annotations

import logging
import json
import os
import re
import html
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from collections import deque
from typing import Callable, Iterable

import numpy as np

from PyQt6.QtCore import QSize, QThread, QTimer, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

try:  # optional: the statistics tab falls back to a label without it
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure

    _MATPLOTLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by the no-matplotlib test venv
    FigureCanvas = None  # type: ignore[assignment,misc]
    Figure = None  # type: ignore[assignment,misc]
    _MATPLOTLIB_AVAILABLE = False

from .alerter import DEFAULT_BELL_PATH, Alerter
from . import gpu_setup
from . import runtime as mission_e_runtime
from .audio_capture import (
    DEFAULT_DEVICE_LABEL,
    DEFAULT_MIC_LABEL,
    TARGET_SAMPLE_RATE,
    AudioChunker,
    AudioDevice,
    CaptureStream,
    create_capture,
    list_devices,
)
from . import models
from .engines import (
    BoundedSegmentQueue,
    DEFAULT_GROQ_MODEL,
    GROQ_STATIC_MODELS,
    GroqEngine,
    LocalEngine,
    OpenAICompatEngine,
    build_initial_prompt,
)
from .matcher import (
    DEFAULT_THRESHOLD,
    VERDICT_CONFIRMED,
    VERDICT_IGNORED,
    VERDICT_POSSIBLE,
    KeywordMatch,
    KeywordMatcher,
    MatchDecision,
    keyword_texts,
    normalize,
    parse_keyword_specs,
    verdict_for,
)
from .capture_pipeline import (
    ChunkTiming,
    ContinuousCapture,
    EvidenceRecorder,
    RawAudioRecorder,
    RawTranscriptEntry,
    StreamingCapturePipeline,
    TranscribeParams,
    TranscriptMerger,
    default_evidence_dir,
    default_raw_audio_dir,
    format_behind,
    parse_temperature,
)
from .state import ListeningState, ListeningStateMachine, StateUpdate, format_bytes
from .stats import StatsTracker
from .transcriber import (
    DEFAULT_MODEL,
    DEVICE_CHOICES,
    MODEL_CHOICES,
    Transcriber,
    TranscriberError,
    device_label,
)
from .virtual_audio import (
    DEFAULT_CARD_NAME,
    VB_CABLE_URL,
    VirtualAudioError,
    VirtualCardManager,
    windows_guidance,
)
from . import presets as preset_models
from . import verify_stt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = PROJECT_ROOT / "docs" / "screenshots"


def default_quota_path() -> Path:
    """Per-user file where third-party STT quota counters are persisted."""
    evidence = default_evidence_dir()
    if evidence is not None:
        return Path(evidence).parent / "verify-quota.json"
    return default_raw_audio_dir().parent / "verify-quota.json"

# C8: measured on synthetic CPU audio with faster-whisper tiny (see
# docs/MEASUREMENTS_v4.md).  These are deliberately provisional: they were not
# measured on Windows, a GTX 1080 Ti or large-v3-turbo, and no preset is claimed
# to "always catch" noisy speech.
PRESETS = {
    "Clear speech": {
        "vad_filter": False,
        "no_speech_threshold": 0.6,
        "chunk_seconds": 10,
        "note": "Clear speech: VAD off, no_speech 0.60, 10 s chunks.",
    },
    "Zoom / noisy speech": {
        "vad_filter": True,
        "no_speech_threshold": 0.95,
        "chunk_seconds": 10,
        "note": "Zoom/noisy speech: VAD on, no_speech 0.95, 10 s chunks.",
    },
    "Music": {
        "vad_filter": True,
        "no_speech_threshold": 0.6,
        "chunk_seconds": 10,
        "note": "Music: VAD on, no_speech 0.60, 10 s chunks.",
    },
}
PRESET_SOURCE = (
    "Presets are provisional: derived from synthetic CPU measurements "
    "(faster-whisper tiny) in docs/MEASUREMENTS_v4.md; NOT measured on "
    "Windows/GTX 1080 Ti/large-v3-turbo. No preset guarantees noisy-speech "
    "recall. v5 presets add PhoWhisper/VietLyrics model defaults; their "
    "accuracy on the user's hardware is NOT LIVE VERIFIED."
)
for _preset_name in preset_models.PRESET_NAMES:
    _v5_config = preset_models.preset_gui_config(_preset_name)
    if _v5_config is not None:
        PRESETS[_preset_name] = _v5_config


logger = logging.getLogger(__name__)


def is_permanent_worker_error(error: object) -> bool:
    """True when retrying the same chunk can never succeed.

    Missing libraries/DLLs, model-load failures and "not installed" errors are
    permanent: the worker must stop and report once instead of looping over
    every chunk.  Transient network/decoder errors return False.
    """
    if isinstance(error, (ImportError, ModuleNotFoundError)):
        return True
    lowered = str(error or "").casefold()
    permanent_markers = (
        "no module named",
        "modulenotfounderror",
        "importerror",
        "cannot import name",
        "is not installed",
        "not installed",
        "is not found or cannot be loaded",
        "cannot open shared object file",
        "library not loaded",
        "dll load failed",
        "could not load model",
        "failed to load model",
        "model load failed",
        "error loading model",
        "unable to load model",
        "winerror 126",
    )
    if any(marker in lowered for marker in permanent_markers):
        return True
    if ("cublas" in lowered or "cudnn" in lowered) and "not found" in lowered:
        return True
    return False


def is_gpu_library_error(message: object) -> bool:
    lowered = str(message or "").casefold()
    return any(
        marker in lowered
        for marker in (
            "cublas",
            "cudnn",
            "is not found or cannot be loaded",
            "cannot open shared object file",
            "library not loaded",
        )
    )


def default_config_path() -> Path:
    """Optional tiny JSON settings file; ``AUDIO_WHISPER_CONFIG`` overrides."""
    env = os.environ.get("AUDIO_WHISPER_CONFIG")
    if env:
        return Path(env).expanduser()
    try:
        evidence = default_evidence_dir()
    except Exception:
        evidence = None
    if evidence:
        return Path(evidence).parent / "config.json"
    return Path.home() / ".local" / "share" / "audio-whisper" / "config.json"


def load_saved_config(path: str | Path | None = None) -> dict:
    target = Path(path) if path is not None else default_config_path()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


class WorkerWatchdogError(RuntimeError):
    """The capture source delivered no audio for too long."""


class CaptureRestartError(RuntimeError):
    """A capture-stream failure the C11-style restart loop may retry.

    Raised when the capture thread's ``read()`` fails.  Like
    :class:`WorkerWatchdogError` it is reported on the worker ``error`` signal
    and the capture session is restarted (bounded by ``max_restarts``) instead
    of silently killing the worker.
    """


class ListeningWorker(QThread):
    """Capture + transcribe loop.  All heavy work stays off the GUI thread.

    The worker owns the honest v2 state transitions: LOADING (model), then
    OPENING_DEVICE (audio device), then LISTENING only after the first audio
    chunk actually arrives.  Failures are emitted through ``error`` and never
    leave the GUI claiming to be listening.
    """

    transcript_ready = pyqtSignal(str)
    chunk_ready = pyqtSignal(object)
    tentative_ready = pyqtSignal(str)
    timing_ready = pyqtSignal(object)
    raw_entry = pyqtSignal(object)
    raw_chunk = pyqtSignal(object)
    behind_changed = pyqtSignal(float, int)
    error = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    state_changed = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    rtf_changed = pyqtSignal(float)
    emit_error_after_stop = False
    suppress_stopped_on_error = False

    def __init__(
        self,
        transcriber,
        capture_factory: Callable[[], CaptureStream],
        chunk_seconds: float = 4.0,
        parent: QWidget | None = None,
        *,
        model_name: str | None = None,
        prepare: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._transcriber = transcriber
        self._capture_factory = capture_factory
        self._chunk_seconds = chunk_seconds
        self._model_name = model_name
        self._prepare = prepare
        self._stop = False
        self.save_raw_audio = False
        self.no_speech_threshold = 0.6
        self.log_prob_threshold = -1.0
        self.api_mode = False
        self.api_parallel_value = 3
        self.transcribe_params: TranscribeParams | None = None
        self.language: str | None = None
        # v5 runtime options (set from the GUI settings; all default to the
        # previous fixed-chunk / no-denoise behaviour).
        self.streaming_mode = False
        self.streaming_buffer_seconds = 30.0
        self.streaming_update_interval = 1.5
        self.streaming_clock = time.monotonic
        self.denoise_enabled = False
        self.denoise_backend = "deepfilternet"
        self._denoiser = None
        self._stream_samples_seen = 0
        self._stream_chunk_id = 0
        # C11 watchdog: a source that delivers no samples for this many chunk
        # durations is treated as silent/hung and restarted with a clear error.
        self.watchdog_factor = 5.0
        self.max_restarts = 2
        self.restarts = 0
        self.timings: deque[ChunkTiming] = deque(maxlen=200)
        self.last_behind_seconds = 0.0
        self._in_progress_seconds = 0.0
        self._last_audio_at = 0.0
        self._permanent_error_emitted = False
        self._denoise_unavailable_reported = False
        self._error_lock = threading.Lock()

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------- lifecycle
    def _prepare_backend(self) -> None:
        """Load the model before the device is opened (honest Loading state)."""
        prepare = self._prepare
        if prepare is None and hasattr(self._transcriber, "load"):
            if not getattr(self._transcriber, "loaded", False):
                prepare = self._transcriber.load  # type: ignore[assignment]
        if prepare is not None:
            self.state_changed.emit(ListeningState.LOADING.value)
            prepare()

    def _make_segmenter(self):
        if hasattr(self._transcriber, "push") and hasattr(self._transcriber, "flush"):
            return self._transcriber
        return AudioChunker(chunk_seconds=self._chunk_seconds)

    def _effective_params(self) -> TranscribeParams:
        if self.transcribe_params is not None:
            return self.transcribe_params
        return TranscribeParams(
            language=self.language or "vi",
            word_timestamps=True,
            vad_filter=False,
            no_speech_threshold=self.no_speech_threshold,
            log_prob_threshold=self.log_prob_threshold,
        )

    def run(self) -> None:  # noqa: D401 - QThread entry point
        self.status_changed.emit("Starting capture…")
        failed = False
        merger = TranscriptMerger()
        try:
            self._prepare_backend()
            while True:
                try:
                    self._run_capture_session(merger)
                    break
                except (WorkerWatchdogError, CaptureRestartError) as exc:
                    self.restarts += 1
                    if not self._stop or self.emit_error_after_stop:
                        self.error.emit(str(exc))
                    if self._stop or self.restarts > self.max_restarts:
                        failed = True
                        break
                    self.status_changed.emit(
                        "Capture failed; restarting the audio worker…"
                    )
        except Exception as exc:  # surfaced in the status bar
            failed = True
            if not self._stop or self.emit_error_after_stop:
                self.error.emit(str(exc))
        finally:
            if not (failed and self.suppress_stopped_on_error):
                self.status_changed.emit("Stopped")

    def _run_capture_session(self, merger: TranscriptMerger) -> None:
        if self.streaming_mode:
            self._run_streaming_session(merger)
            return
        params = self._effective_params()
        pipeline = None
        try:
            with self._capture_factory() as capture:
                self.state_changed.emit(ListeningState.OPENING_DEVICE.value)
                # Gapless capture: a producer thread keeps reading while this
                # thread transcribes.  Chunks spill to disk and are never
                # dropped, so a slow model makes the backlog grow instead of
                # losing words.
                chunk_seconds = max(1.0, float(self._chunk_seconds))
                pipeline = ContinuousCapture(
                    source=None,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=min(1.5, chunk_seconds * 0.15),
                )
                self._last_audio_at = time.monotonic()
                announced = False
                try:
                    first = capture.read(1600, timeout=0.5)
                except Exception as exc:
                    # Audit repair B: a failing first read is reported and the
                    # session is restarted by the C11 restart loop, never
                    # swallowed.
                    logger.warning("Capture read failed: %s", exc)
                    raise CaptureRestartError(f"Audio capture failed: {exc}") from exc
                if first is not None and first.size:
                    pipeline.feed(first)
                    self._last_audio_at = time.monotonic()
                    self.state_changed.emit(ListeningState.LISTENING.value)
                    self.status_changed.emit("Listening…")
                    announced = True
                stop_event = threading.Event()
                capture_errors: list[Exception] = []
                reported_capture_errors: set[str] = set()

                def _pump() -> None:
                    try:
                        while not self._stop and not stop_event.is_set():
                            data = capture.read(1600, timeout=0.5)
                            if data is not None and data.size:
                                pipeline.feed(data)
                                self._last_audio_at = time.monotonic()
                        pipeline.finish()
                    except Exception as exc:
                        # Audit repair B: log once per distinct error; the
                        # error is reported on the worker error signal and the
                        # C11 restart loop restarts the capture session.
                        key = f"{type(exc).__name__}: {exc}"
                        if key not in reported_capture_errors:
                            reported_capture_errors.add(key)
                            logger.warning("Capture read failed: %s", exc)
                        capture_errors.append(exc)

                pump = threading.Thread(target=_pump, name="aw-capture")
                pump.start()
                executor = None
                pending = None
                if self.api_mode and self.api_parallel_value > 1:
                    from concurrent.futures import ThreadPoolExecutor

                    executor = ThreadPoolExecutor(
                        max_workers=max(1, self.api_parallel_value)
                    )
                    pending = deque()
                try:
                    while not self._stop:
                        self._check_watchdog(pipeline, chunk_seconds)
                        if not announced and pipeline.total_samples:
                            self.state_changed.emit(ListeningState.LISTENING.value)
                            self.status_changed.emit("Listening…")
                            announced = True
                        if executor is not None and pending is not None:
                            while (
                                len(pending) < max(1, self.api_parallel_value)
                                and pipeline.spool.pending_chunks()
                            ):
                                next_chunk = pipeline.spool.pop_timeout(0)
                                if next_chunk is None:
                                    break
                                self.raw_chunk.emit(next_chunk)
                                started = time.monotonic()
                                pending.append(
                                    (
                                        next_chunk,
                                        executor.submit(
                                            self._infer_chunk, next_chunk, params
                                        ),
                                        started,
                                    )
                                )
                            if not pending:
                                if (
                                    not pump.is_alive()
                                    and pipeline.spool.pending_chunks() == 0
                                ):
                                    break
                                self._emit_behind(pipeline)
                                continue
                            chunk, future, started = pending.popleft()
                            self._in_progress_seconds = chunk.duration
                            result = future.result()
                            ended = time.monotonic()
                            self._in_progress_seconds = 0.0
                            if result is not None:
                                self._apply_chunk(chunk, result, merger)
                            self._record_timing(chunk, started, ended)
                        else:
                            chunk = pipeline.spool.pop_timeout(0.1)
                            if chunk is None:
                                if (
                                    not pump.is_alive()
                                    and pipeline.spool.pending_chunks() == 0
                                ):
                                    break
                                self._emit_behind(pipeline)
                                continue
                            self.raw_chunk.emit(chunk)
                            self._in_progress_seconds = chunk.duration
                            started = time.monotonic()
                            self._transcribe_chunk(chunk, merger, params)
                            ended = time.monotonic()
                            self._in_progress_seconds = 0.0
                            self._record_timing(chunk, started, ended)
                        self._emit_behind(pipeline)
                finally:
                    if executor is not None:
                        executor.shutdown(wait=True)
                    stop_event.set()
                    pump.join(timeout=1.5)
                if capture_errors and not self._stop:
                    raise CaptureRestartError(
                        f"Audio capture failed: {capture_errors[0]}"
                    )
        finally:
            if pipeline is not None:
                pipeline.spool.close()

    def _check_watchdog(self, pipeline: ContinuousCapture, chunk_seconds: float) -> None:
        if self._stop or self.watchdog_factor <= 0:
            return
        silent_for = time.monotonic() - self._last_audio_at
        limit = max(1.0, self.watchdog_factor * chunk_seconds)
        if silent_for > limit:
            raise WorkerWatchdogError(
                f"Audio watchdog: worker silent for {silent_for:.1f} s "
                f"(limit {limit:.1f} s); restarting capture"
            )

    def _emit_behind(self, pipeline: ContinuousCapture) -> None:
        pending_seconds = (
            pipeline.spool.pending_seconds
            + self._in_progress_seconds
            + pipeline.fill_seconds
        )
        self.last_behind_seconds = pending_seconds
        self.behind_changed.emit(
            pending_seconds,
            pipeline.spool.pending_chunks() + (1 if self._in_progress_seconds else 0),
        )

    def _record_timing(
        self, chunk, started: float, ended: float, shown: float | None = None
    ) -> None:
        captured = float(getattr(chunk, "captured_at", 0.0) or self._last_audio_at)
        timing = ChunkTiming(
            chunk_id=int(chunk.chunk_id),
            t_last_sample=captured,
            t_enqueued=float(getattr(chunk, "enqueued_at", 0.0) or started),
            t_transcribe_start=started,
            t_transcribe_end=ended,
            t_shown=time.monotonic() if shown is None else shown,
        )
        self.timings.append(timing)
        self.timing_ready.emit(timing)

    def _transcribe_chunk(
        self, chunk, merger: TranscriptMerger, params: TranscribeParams | None = None
    ) -> None:
        """Transcribe one chunk, merge it in order and emit raw lines."""
        result = self._infer_chunk(chunk, params)
        if result is not None:
            self._apply_chunk(chunk, result, merger)

    def _apply_denoise(self, samples):
        """Optionally denoise before ASR; the module is imported only if ON."""
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not self.denoise_enabled:
            return data
        from . import denoise as denoise_module

        if self._denoiser is None:
            # Never submit a chunk to DeepFilterNet when its optional module is
            # missing; an explicit injected denoiser (tests/plugins) still runs.
            if not denoise_module.denoise_available():
                self.denoise_enabled = False
                if not self._denoise_unavailable_reported:
                    self._denoise_unavailable_reported = True
                    self.status_changed.emit(
                        f"{denoise_module.DENOISE_INSTALL_HINT} Denoise turned OFF."
                    )
                return data
            self._denoiser = denoise_module.load_denoiser(
                True, backend=self.denoise_backend
            )
        return denoise_module.apply_denoise(
            data, enabled=True, denoiser=self._denoiser
        )

    def _emit_chunk_error(self, chunk, exc: Exception) -> bool:
        message = f"Chunk {getattr(chunk, 'chunk_id', 0)} failed: {exc}"
        permanent = is_permanent_worker_error(exc)
        if permanent:
            with self._error_lock:
                if self._permanent_error_emitted:
                    return True
                self._permanent_error_emitted = True
            self._stop = True
        self.error.emit(message)
        return permanent

    def _infer_chunk(self, chunk, params: TranscribeParams | None = None):
        if self._permanent_error_emitted:
            return None
        params = params or self._effective_params()
        try:
            samples = self._apply_denoise(chunk.samples)
            return self._transcriber.transcribe(samples, params=params)
        except Exception as exc:
            self._emit_chunk_error(chunk, exc)
            return None

    def _run_streaming_session(self, merger: TranscriptMerger) -> None:
        """Read audio and commit only the agreed LocalAgreement-2 prefix."""
        params = self._effective_params()
        chunk_seconds = max(1.0, float(self._chunk_seconds))

        def _transcribe(samples):
            return self._transcriber.transcribe(
                self._apply_denoise(samples), params=params
            )

        with self._capture_factory() as capture:
            self.state_changed.emit(ListeningState.OPENING_DEVICE.value)
            pipeline = StreamingCapturePipeline(
                _transcribe,
                buffer_seconds=min(30.0, float(self.streaming_buffer_seconds)),
                update_interval=float(self.streaming_update_interval),
                sample_rate=TARGET_SAMPLE_RATE,
                clock=self.streaming_clock,
            )
            self._last_audio_at = time.monotonic()
            announced = False
            try:
                while not self._stop:
                    self._check_watchdog(pipeline, chunk_seconds)
                    try:
                        data = capture.read(1600, timeout=0.5)
                    except Exception as exc:
                        logger.warning("Capture read failed: %s", exc)
                        raise CaptureRestartError(
                            f"Audio capture failed: {exc}"
                        ) from exc
                    if data is None or not np.asarray(data).size:
                        # Silence/timeout is not end-of-session; the watchdog
                        # restarts a genuinely dead source.  Fixed-chunk mode
                        # also keeps listening through silence.
                        continue
                    if not announced:
                        self.state_changed.emit(ListeningState.LISTENING.value)
                        self.status_changed.emit("Listening…")
                        announced = True
                    self._last_audio_at = time.monotonic()
                    for update in pipeline.feed(np.asarray(data, dtype=np.float32)):
                        self._apply_streaming_update(update, pipeline, merger)
                final = pipeline.finish()
                if final is not None:
                    self._apply_streaming_update(final, pipeline, merger)
            finally:
                if not announced and pipeline.samples_fed:
                    self.state_changed.emit(ListeningState.LISTENING.value)

    def _apply_streaming_update(self, update, pipeline, merger) -> None:
        """Commit agreed text exactly once and never count the tentative tail."""
        if update.tentative and not update.final:
            self.tentative_ready.emit(update.tentative)
        text = str(update.committed_new or "").strip()
        if not text:
            return
        from .engines import SegmentResult, TranscriptionResult

        samples = pipeline.current_buffer()
        if samples.size == 0:
            samples = np.zeros(1600, dtype=np.float32)
        start = self._stream_samples_seen
        end = start + int(samples.size)
        self._stream_samples_seen = end
        from .capture_pipeline import AudioChunk

        chunk = AudioChunk(
            self._stream_chunk_id,
            start,
            end,
            np.asarray(samples, dtype=np.float32),
            TARGET_SAMPLE_RATE,
            captured_at=self._last_audio_at,
        )
        self._stream_chunk_id += 1
        duration = max(0.0, samples.size / float(TARGET_SAMPLE_RATE))
        result = TranscriptionResult(
            text=text,
            segments=(SegmentResult(0.0, duration, text=text),),
        )
        self._apply_chunk(chunk, result, merger)

    def _apply_chunk(self, chunk, result, merger: TranscriptMerger) -> None:
        before = len(merger.raw_entries)
        new_segments = merger.add_result(chunk, result)
        for entry in merger.raw_entries[before:]:
            self.raw_entry.emit(entry)
        display_text = " ".join(
            segment.text for segment in new_segments if not segment.hallucination_reason
        ).strip()
        match_text = display_text
        rtf = getattr(result, "rtf", None)
        if rtf is None:
            rtf = getattr(self._transcriber, "rtf", None)
        if rtf is not None:
            self.rtf_changed.emit(float(rtf))
        # The chunk_ready signal carries the same display text and is the
        # single append path (see _on_chunk_ready).  Emitting transcript_ready
        # here as well made every Transcript line appear twice (item 6).
        self.chunk_ready.emit((chunk, display_text, match_text))

    def _transcribe(self, utterance: np.ndarray) -> None:
        merge_previous = hasattr(self._transcriber, "reset_stream") and hasattr(
            self._transcriber, "push"
        )
        result = self._transcriber.transcribe(
            utterance,
            params=self._effective_params(),
            merge_previous=merge_previous,
        )
        if hasattr(result, "text"):
            text = str(getattr(result, "text", "")).strip()
            rtf = getattr(result, "rtf", None)
            if rtf is None:
                rtf = getattr(self._transcriber, "rtf", None)
        else:
            segments = list(result or [])
            text = " ".join(
                str(getattr(segment, "text", "")).strip() for segment in segments
            ).strip()
            rtf = getattr(self._transcriber, "rtf", None)
        if rtf is not None:
            self.rtf_changed.emit(float(rtf))
        if text:
            self.transcript_ready.emit(text)


class ModelInstallWorker(QThread):
    """Explicit model downloader with byte progress and cancellation."""

    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        model_name: str,
        models_dir: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_name = model_name
        self.models_dir = models_dir
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            path = models.install_model(
                self.model_name,
                root=self.models_dir,
                progress=lambda done, total: self.progress.emit(
                    int(done), int(total)
                ),
                cancel=self._cancel_event,
            )
        except models.DownloadCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.finished_ok.emit(str(path))


class GpuCheckDialog(QDialog):
    """Read-only GPU diagnosis: card, CC, VRAM, driver, profile, compute, libs."""

    def __init__(self, report: gpu_setup.GpuReport | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check GPU / CUDA")
        self.setMinimumSize(760, 520)
        self.report = report or gpu_setup.collect_report()
        layout = QVBoxLayout(self)
        self.report_view = QPlainTextEdit()
        self.report_view.setObjectName("gpu_report_view")
        self.report_view.setReadOnly(True)
        self.report_view.setPlainText(gpu_setup.format_report(self.report))
        layout.addWidget(self.report_view, 1)
        row = QHBoxLayout()
        self.copy_button = QPushButton("Copy install command")
        self.copy_button.setObjectName("gpu_copy_button")
        self.copy_button.clicked.connect(self._copy_install)
        self.refresh_button = QPushButton("Re-check")
        self.refresh_button.setObjectName("gpu_refresh_button")
        self.refresh_button.clicked.connect(self.refresh)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        row.addWidget(self.copy_button)
        row.addWidget(self.refresh_button)
        row.addStretch(1)
        row.addWidget(close_button)
        layout.addLayout(row)

    def _copy_install(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText("pip install -r requirements-gpu.txt")

    def refresh(self) -> None:
        self.report = gpu_setup.collect_report()
        self.report_view.setPlainText(gpu_setup.format_report(self.report))


class AliasReviewDialog(QDialog):
    """Review aliases proposed from user feedback and approve/reject them."""

    _STATUS_LABELS = {
        "pending": "Chờ duyệt",
        "approved": "Đã duyệt",
        "rejected": "Đã từ chối",
    }

    def __init__(self, runtime, parent=None) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.setWindowTitle("Approve alias / Duyệt alias")
        # Must stay readable at 1366x768: never smaller than 720x420 so the
        # wrapped info label and the button row are not clipped.
        self.resize(720, 420)
        self.setMinimumSize(720, 420)
        layout = QVBoxLayout(self)
        self.info_label = QLabel(
            "Candidate aliases come from Correct feedback on non-exact matches. "
            "Approved aliases are applied to the next match. Local only."
        )
        self.info_label.setWordWrap(True)
        self.info_label.setMinimumHeight(40)
        layout.addWidget(self.info_label)
        self.subtitle_label = QLabel("Đang chờ duyệt: 0")
        self.subtitle_label.setObjectName("alias_review_subtitle")
        layout.addWidget(self.subtitle_label)
        self.table = QTableWidget(0, 4)
        self.table.setObjectName("alias_review_table")
        self.table.setHorizontalHeaderLabels(
            ["Keyword", "Alias", "Status", "Evidence count"]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(60)
        for column in (0, 1, 2):
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.approve_button = QPushButton("Approve alias")
        self.approve_button.setObjectName("alias_approve_button")
        self.reject_button = QPushButton("Reject alias")
        self.reject_button.setObjectName("alias_reject_button")
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("alias_refresh_button")
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        buttons.addWidget(self.approve_button)
        buttons.addWidget(self.reject_button)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)
        self.approve_button.clicked.connect(self.approve_selected)
        self.reject_button.clicked.connect(self.reject_selected)
        self.refresh_button.clicked.connect(self.refresh)
        self.pending: list[dict[str, object]] = []
        self.refresh()

    def _evidence_count(self, keyword: str, alias: str) -> int:
        """Correct-feedback rows whose matched text produced this alias."""
        rows = self.runtime.feedback.feedback_rows(keyword)
        return sum(
            1
            for row in rows
            if str(row.get("matched_text", "")) == alias
            and int(row.get("correct", 0)) == 1
        )

    def refresh(self) -> list[dict[str, object]]:
        self.pending = list(self.runtime.pending_aliases())
        self.subtitle_label.setText(
            f"Đang chờ duyệt: {len(self.pending)}"
        )
        self.table.setRowCount(0)
        for item in self.pending:
            row = self.table.rowCount()
            self.table.insertRow(row)
            keyword = str(item.get("keyword", ""))
            alias = str(item.get("alias", ""))
            status = str(item.get("status", "pending"))
            values = [
                keyword,
                alias,
                self._STATUS_LABELS.get(status, status),
                self._evidence_count(keyword, alias),
            ]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(str(value)))
        if self.pending and self.table.currentRow() < 0:
            self.table.selectRow(0)
        return self.pending

    def _selected(self) -> tuple[str, str] | None:
        if not self.pending:
            return None
        row = self.table.currentRow()
        if row < 0 or row >= len(self.pending):
            row = 0
        item = self.pending[row]
        return str(item.get("keyword", "")), str(item.get("alias", ""))

    def approve_selected(self) -> bool:
        selected = self._selected()
        if selected is None:
            return False
        changed = self.runtime.approve_alias(selected[0], selected[1])
        self.refresh()
        return bool(changed)

    def reject_selected(self) -> bool:
        selected = self._selected()
        if selected is None:
            return False
        changed = self.runtime.reject_alias(selected[0], selected[1])
        self.refresh()
        return bool(changed)


class CompactSplitter(QSplitter):
    """Vertical splitter with a compact hint for the outer scroll area.

    The three transcript panes keep real minimum heights, but their individual
    size hints must not make the tab content reserve hundreds of pixels before
    the outer QScrollArea can shrink it at 1366x768.
    """

    def sizeHint(self):  # noqa: N802 - Qt API
        hint = super().sizeHint()
        return QSize(hint.width(), max(self.minimumHeight(), 340))


class MainWindow(QMainWindow):
    """Main application window."""

    worker_class = ListeningWorker

    def __init__(
        self,
        alerter: Alerter | None = None,
        stats: StatsTracker | None = None,
        transcriber_factory: Callable[[str, str, str], Transcriber] | None = None,
        parent: QWidget | None = None,
        *,
        runtime: mission_e_runtime.MissionERuntime | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("audio-whisper — Vietnamese keyword alerts")
        self.resize(1220, 820)

        self.alerter = alerter or Alerter(DEFAULT_BELL_PATH)
        self.stats = stats or StatsTracker()
        self._using_custom_factory = transcriber_factory is not None
        self._transcriber_factory = transcriber_factory or (
            lambda model, device, language: Transcriber(
                model_name=model, device=device, language=language
            )
        )
        self._owns_runtime = runtime is None
        if runtime is None:
            runtime = mission_e_runtime.MissionERuntime(stats=self.stats)
        else:
            runtime.attach_stats(self.stats)
        self.runtime = runtime
        self.mission_e = runtime
        self.feedback_store = runtime.feedback
        self.matcher = (
            runtime.matcher if runtime.matcher is not None else runtime.build_matcher()
        )
        self._capture_source = "loopback"
        self._match_row_meta: list[dict[str, object]] = []
        self._alias_dialog: AliasReviewDialog | None = None
        self.discord_notifier = None
        self.worker: ListeningWorker | None = None
        self.model_install_worker: ModelInstallWorker | None = None
        self.engine = None
        self._raw_lines: list[str] = []
        self._raw_recorder: RawAudioRecorder | None = None
        self._raw_audio_dir: str | None = None
        self._evidence_recorder: EvidenceRecorder | None = None
        self._evidence_history_seconds = 0.0
        self._evidence_by_row: dict[int, str] = {}
        self._match_context = ""
        self._last_timing: ChunkTiming | None = None
        self._gpu_dialog: GpuCheckDialog | None = None
        self._auto_selection: models.ModelSelection | None = None
        self._active_model: str | None = None
        self._active_device: str | None = None
        self._active_compute: str | None = None
        self._error_dialog_due = False
        self._error_dialog_messages: set[str] = set()
        self._cpu_fallback_due = False
        self._cpu_fallback_offered = False
        self._denoise_available = True
        self._denoise_unavailable_reported = False
        self._ignore_worker_state = False
        self.state_machine = ListeningStateMachine()
        self.state_machine.add_listener(self._on_state_update)
        self.virtual_manager = VirtualCardManager()
        self._virtual_status = None
        self._quota_store = verify_stt.QuotaStore(default_quota_path())
        self._verifier_http_post = None
        self._discord_urls: list[str] = []
        self._discord_post = None
        self._discord_start_worker = True
        self._streaming_clock = time.monotonic
        self._build_ui()
        self._refresh_devices()
        self._refresh_charts()
        self._refresh_recommendation()
        self._refresh_model_status()
        self._refresh_virtual_status()
        self.usage_timer = QTimer(self)
        self.usage_timer.setInterval(5000)
        self.usage_timer.timeout.connect(
            lambda: self._refresh_groq_usage(self.engine)
        )
        self._on_engine_mode_changed()
        self._load_saved_keys()
        self._discord_apply_timer = QTimer(self)
        self._discord_apply_timer.setSingleShot(True)
        self._discord_apply_timer.timeout.connect(self._apply_discord_settings)
        self._apply_discord_settings()
        self._update_verify_status()
        self.model_combo.currentIndexChanged.connect(self._refresh_model_status)
        self.model_combo.editTextChanged.connect(
            lambda _text: self._refresh_model_status()
        )
        self.compute_combo.currentIndexChanged.connect(self._on_compute_changed)
        self._configure_denoise_availability()
        self.statusBar().showMessage("Ready — microphone is off")
        self._apply_saved_config(load_saved_config())

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._build_live_tab(), "Live transcription")
        self.tabs.addTab(self._build_charts_tab(), "Statistics")

    def _build_live_tab(self) -> QWidget:
        # The live page is taller than a 1366x768 screen.  Scroll the whole
        # page instead of letting the layouts squeeze panels into each other.
        page = QWidget()
        outer_scroll = QScrollArea()
        outer_scroll.setObjectName("live_tab_scroll")
        outer_scroll.setWidgetResizable(True)
        outer_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        outer_scroll.setWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("settings_tabs")
        for title, builder in (
            ("Settings", self._build_engine_tab),
            ("Virtual sound card", self._build_virtual_tab),
        ):
            tab_scroll = QScrollArea()
            tab_scroll.setWidgetResizable(True)
            tab_scroll.setWidget(builder())
            self.settings_tabs.addTab(tab_scroll, title)
        self.settings_tabs.setMinimumHeight(270)
        self.settings_tabs.setMaximumHeight(270)

        settings = QGroupBox("Keywords && audio")
        form = QFormLayout(settings)

        self.keyword_input = QPlainTextEdit()
        self.keyword_input.setObjectName("keyword_input")
        self.keyword_input.setPlaceholderText(
            "xin chào, khẩn cấp\n"
            "Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2"
        )
        self.keyword_input.setToolTip(
            "Mỗi dòng một từ khóa, hoặc phân cách bằng dấu phẩy.\n"
            "Cú pháp mở rộng cho một mục trên mỗi dòng:\n"
            "  <từ khóa> | alias: <bí danh 1>; <bí danh 2> | partial=N\n"
            "partial=N: N adjacent syllables of the keyword suffice "
            "(chỉ cần N âm tiết liền kề khớp); partial=0 disables partial matching.\n"
            "Không có dấu | thì hành vi giữ nguyên như trước."
        )
        self.keyword_input.setMaximumHeight(68)
        form.addRow("Keywords:", self.keyword_input)

        self.device_combo = QComboBox()
        self.device_combo.setObjectName("device_combo")
        self.device_combo.setMinimumWidth(360)
        self.refresh_devices_button = QPushButton("Refresh devices")
        self.refresh_devices_button.clicked.connect(self._refresh_devices)
        device_row = QHBoxLayout()
        device_row.addWidget(self.device_combo, 1)
        device_row.addWidget(self.refresh_devices_button)
        form.addRow("Audio device:", device_row)

        self.mic_checkbox = QCheckBox("Capture microphone (off by default)")
        self.mic_checkbox.setObjectName("mic_checkbox")
        self.mic_checkbox.setChecked(False)
        self.mic_checkbox.toggled.connect(self._on_mic_toggled)
        form.addRow("", self.mic_checkbox)

        self.model_combo = QComboBox()
        self.model_combo.setObjectName("model_combo")
        self.model_combo.setEditable(True)
        for label, model in MODEL_CHOICES:
            self.model_combo.addItem(label, model)
        self.model_combo.setCurrentIndex(0)
        form.addRow("Whisper model:", self.model_combo)

        self.compute_combo = QComboBox()
        self.compute_combo.setObjectName("compute_combo")
        for label, value in DEVICE_CHOICES:
            self.compute_combo.addItem(label, value)
        self.compute_combo.setCurrentIndex(0)
        form.addRow("Compute device:", self.compute_combo)

        self.compute_type_combo = QComboBox()
        self.compute_type_combo.setObjectName("compute_type_combo")
        self.compute_type_combo.addItem("Auto (from GPU)", gpu_setup.AUTO)
        for compute_type in (
            "int8_float16",
            "int8_float32",
            "int8",
            "float32",
            "float16",
            "bfloat16",
            "int8_bfloat16",
        ):
            self.compute_type_combo.addItem(compute_type, compute_type)
        self.compute_type_combo.setCurrentIndex(0)
        form.addRow("Compute type:", self.compute_type_combo)

        gpu_row = QHBoxLayout()
        self.device_index_spin = QSpinBox()
        self.device_index_spin.setObjectName("device_index_spin")
        self.device_index_spin.setRange(0, 15)
        self.device_index_spin.setValue(0)
        self.device_index_spin.setPrefix("GPU ")
        self.check_gpu_button = QPushButton("Check GPU…")
        self.check_gpu_button.setObjectName("check_gpu_button")
        self.check_gpu_button.clicked.connect(self.check_gpu)
        gpu_row.addWidget(self.device_index_spin)
        gpu_row.addWidget(self.check_gpu_button)
        gpu_row.addStretch(1)
        form.addRow("GPU index:", gpu_row)

        self.chunk_seconds_spin = QSpinBox()
        self.chunk_seconds_spin.setObjectName("chunk_seconds_spin")
        self.chunk_seconds_spin.setRange(1, 60)
        self.chunk_seconds_spin.setValue(10)
        self.chunk_seconds_spin.setSuffix(" s")
        self.api_chunk_seconds_spin = QSpinBox()
        self.api_chunk_seconds_spin.setObjectName("api_chunk_seconds_spin")
        self.api_chunk_seconds_spin.setRange(1, 120)
        self.api_chunk_seconds_spin.setValue(30)
        self.api_chunk_seconds_spin.setSuffix(" s")
        self.api_parallel_spin = QSpinBox()
        self.api_parallel_spin.setObjectName("api_parallel_spin")
        self.api_parallel_spin.setRange(1, 8)
        self.api_parallel_spin.setValue(3)
        chunk_row = QHBoxLayout()
        chunk_row.addWidget(QLabel("Local"))
        chunk_row.addWidget(self.chunk_seconds_spin)
        chunk_row.addWidget(QLabel("API"))
        chunk_row.addWidget(self.api_chunk_seconds_spin)
        chunk_row.addWidget(QLabel("parallel"))
        chunk_row.addWidget(self.api_parallel_spin)
        chunk_row.addStretch(1)
        form.addRow("Chunk / overlap:", chunk_row)

        # C7: advanced settings are collapsible and collapsed by default, so
        # the live tab stays usable on small screens while every control is
        # still reachable inside the surrounding QScrollArea.
        self.advanced_group = QGroupBox("Advanced settings")
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        advanced_group_layout = QVBoxLayout(self.advanced_group)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setObjectName("advanced_toggle")
        self.advanced_toggle.setText("Show advanced settings")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        advanced_group_layout.addWidget(self.advanced_toggle)
        self.advanced_content = QWidget()
        self.advanced_content.setObjectName("advanced_content")
        advanced_form = QFormLayout(self.advanced_content)
        self.advanced_content.setVisible(False)

        def _set_advanced_visible(checked: bool) -> None:
            self.advanced_content.setVisible(bool(checked))
            self.advanced_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
            self.advanced_toggle.setText(
                "Hide advanced settings" if checked else "Show advanced settings"
            )
            scroll = getattr(self, "settings_scroll", None)
            if scroll is not None:
                # Expanded advanced fields (preset, thresholds, VAD,
                # temperature, compute type, GPU index, chunk) need a taller
                # viewport than the compact collapsed header.
                scroll.setMinimumHeight(760 if checked else 270)
                scroll.setMaximumHeight(760 if checked else 270)

        self.advanced_toggle.toggled.connect(_set_advanced_visible)
        self.advanced_group.toggled.connect(_set_advanced_visible)

        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("preset_combo")
        self.preset_combo.addItem("Custom")
        for preset_name in PRESETS:
            self.preset_combo.addItem(preset_name)
        self.preset_combo.setToolTip(PRESET_SOURCE)
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        advanced_form.addRow("Preset:", self.preset_combo)

        self.preset_note_label = QLabel(PRESET_SOURCE)
        self.preset_note_label.setObjectName("preset_note_label")
        self.preset_note_label.setWordWrap(True)
        advanced_form.addRow("", self.preset_note_label)

        self.no_speech_spin = QDoubleSpinBox()
        self.no_speech_spin.setObjectName("no_speech_spin")
        self.no_speech_spin.setRange(0.0, 1.0)
        self.no_speech_spin.setSingleStep(0.05)
        self.no_speech_spin.setDecimals(2)
        self.no_speech_spin.setValue(0.6)
        advanced_form.addRow("no_speech threshold:", self.no_speech_spin)

        self.log_prob_spin = QDoubleSpinBox()
        self.log_prob_spin.setObjectName("log_prob_spin")
        self.log_prob_spin.setRange(-5.0, 0.0)
        self.log_prob_spin.setSingleStep(0.05)
        self.log_prob_spin.setDecimals(2)
        self.log_prob_spin.setValue(-1.0)
        advanced_form.addRow("log_prob threshold:", self.log_prob_spin)

        self.compression_ratio_spin = QDoubleSpinBox()
        self.compression_ratio_spin.setObjectName("compression_ratio_spin")
        self.compression_ratio_spin.setRange(1.0, 5.0)
        self.compression_ratio_spin.setSingleStep(0.1)
        self.compression_ratio_spin.setDecimals(2)
        self.compression_ratio_spin.setValue(2.4)
        advanced_form.addRow(
            "compression_ratio threshold:", self.compression_ratio_spin
        )

        self.temperature_input = QLineEdit("0.0,0.2,0.4,0.6,0.8,1.0")
        self.temperature_input.setObjectName("temperature_input")
        advanced_form.addRow("Temperature fallback:", self.temperature_input)

        self.beam_size_spin = QSpinBox()
        self.beam_size_spin.setObjectName("beam_size_spin")
        self.beam_size_spin.setRange(1, 10)
        self.beam_size_spin.setValue(2)
        advanced_form.addRow("Beam size:", self.beam_size_spin)

        self.vad_checkbox = QCheckBox("Use VAD (off by default)")
        self.vad_checkbox.setObjectName("vad_checkbox")
        self.vad_checkbox.setChecked(False)
        advanced_form.addRow("", self.vad_checkbox)

        self.hotwords_checkbox = QCheckBox(
            "Use hotwords (off; phantom-output risk)"
        )
        self.hotwords_checkbox.setObjectName("hotwords_checkbox")
        self.hotwords_checkbox.setChecked(False)
        self.hotwords_input = QLineEdit()
        self.hotwords_input.setObjectName("hotwords_input")
        self.hotwords_input.setPlaceholderText("optional hotword list")
        hotwords_row = QHBoxLayout()
        hotwords_row.addWidget(self.hotwords_checkbox)
        hotwords_row.addWidget(self.hotwords_input, 1)
        advanced_form.addRow("Hotwords:", hotwords_row)

        advanced_group_layout.addWidget(self.advanced_content)
        # The collapsed header stays visible in the compact top row; expanding
        # it opens the tall advanced pane below without pushing it offscreen.
        form.insertRow(0, self.advanced_group)

        self.auto_select_checkbox = QCheckBox(
            "Auto-select model && compute for this device"
        )
        self.auto_select_checkbox.setObjectName("auto_select_checkbox")
        self.auto_select_checkbox.setChecked(True)
        self.auto_select_checkbox.toggled.connect(self._on_auto_select_toggled)
        self.apply_recommendation_button = QPushButton("Apply recommended")
        self.apply_recommendation_button.setObjectName(
            "apply_recommendation_button"
        )
        self.apply_recommendation_button.clicked.connect(
            self._apply_recommendation
        )
        auto_row = QHBoxLayout()
        auto_row.addWidget(self.auto_select_checkbox, 1)
        auto_row.addWidget(self.apply_recommendation_button)
        form.addRow("Device default:", auto_row)
        self.recommendation_label = QLabel("Detecting device…")
        self.recommendation_label.setObjectName("recommendation_label")
        self.recommendation_label.setWordWrap(True)
        form.addRow("", self.recommendation_label)

        self.install_model_button = QPushButton("Install model (offline)")
        self.install_model_button.setObjectName("install_model_button")
        self.install_model_button.clicked.connect(self._install_model)
        self.model_status_label = QLabel("Checking model…")
        self.model_status_label.setObjectName("model_status_label")
        self.model_status_label.setWordWrap(True)
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_status_label, 1)
        model_row.addWidget(self.install_model_button)
        form.addRow("Offline model:", model_row)

        self.language_input = QLineEdit("vi")
        self.language_input.setObjectName("language_input")
        self.language_input.setMaximumWidth(80)
        form.addRow("Language:", self.language_input)

        self.threshold_spin = QSpinBox()
        self.threshold_spin.setObjectName("threshold_spin")
        self.threshold_spin.setRange(0, 100)
        self.threshold_spin.setValue(int(round(DEFAULT_THRESHOLD * 100)))
        self.threshold_spin.setSuffix(" %")
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(0, 100)
        self.threshold_slider.setValue(int(round(DEFAULT_THRESHOLD * 100)))
        self.threshold_spin.valueChanged.connect(self.threshold_slider.setValue)
        self.threshold_slider.valueChanged.connect(self.threshold_spin.setValue)
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(self.threshold_slider, 1)
        threshold_row.addWidget(self.threshold_spin)
        form.addRow("Match threshold:", threshold_row)

        self.settings_scroll = QScrollArea()
        self.settings_scroll.setObjectName("settings_scroll")
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setWidget(settings)
        self.settings_scroll.setMinimumHeight(270)
        self.settings_scroll.setMaximumHeight(270)
        # Engine settings and Keywords & audio share the top row so the three
        # transcript panes still fit at 1366x768.
        top_row = QHBoxLayout()
        top_row.addWidget(self.settings_tabs, 1)
        top_row.addWidget(self.settings_scroll, 1)
        layout.addLayout(top_row)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("progress_label")
        self.progress_label.setWordWrap(True)
        self.progress_label.setVisible(False)
        layout.addWidget(self.progress_label)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("progress_bar")
        self.progress_bar.setVisible(False)
        self.cancel_button = QPushButton("Cancel download")
        self.cancel_button.setObjectName("cancel_button")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._cancel_install)
        progress_row.addWidget(self.progress_bar, 1)
        progress_row.addWidget(self.cancel_button)
        layout.addLayout(progress_row)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start listening")
        self.start_button.setObjectName("start_button")
        self.start_button.clicked.connect(self.start_listening)
        self.stop_button = QPushButton("Stop listening")
        self.stop_button.setObjectName("stop_button")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_listening)
        self.mute_button = QPushButton("Stop / Mute bell")
        self.mute_button.setObjectName("mute_button")
        self.mute_button.setCheckable(True)
        self.mute_button.toggled.connect(self._on_mute_toggled)
        self.export_button = QPushButton("Export CSV")
        self.export_button.setObjectName("export_button")
        self.export_button.clicked.connect(self.export_csv)
        self.export_full_button = QPushButton("Export CSV (source)")
        self.export_full_button.setObjectName("export_full_button")
        self.export_full_button.clicked.connect(
            lambda: self.export_csv(include_source=True)
        )
        self.clear_button = QPushButton("Clear statistics")
        self.clear_button.clicked.connect(self.clear_statistics)
        for button in (
            self.start_button,
            self.stop_button,
            self.mute_button,
            self.export_button,
            self.export_full_button,
            self.clear_button,
        ):
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)

        splitter = CompactSplitter(Qt.Orientation.Vertical)
        self.live_splitter = splitter

        transcript_box = QGroupBox("Transcript")
        self.transcript_box = transcript_box
        transcript_box.setMinimumHeight(90)
        transcript_layout = QVBoxLayout(transcript_box)
        self.transcript_view = QPlainTextEdit()
        self.transcript_view.setObjectName("transcript_view")
        self.transcript_view.setMinimumHeight(55)
        self.transcript_view.setReadOnly(True)
        self.transcript_view.setPlaceholderText(
            "Bản ghi lời nói sẽ xuất hiện ở đây…"
        )
        transcript_layout.addWidget(self.transcript_view)
        splitter.addWidget(transcript_box)

        raw_box = QGroupBox(
            "Raw transcript — every model segment (keywords highlighted, never filtered)"
        )
        self.raw_box = raw_box
        raw_box.setMinimumHeight(120)
        raw_layout = QVBoxLayout(raw_box)
        self.raw_log_view = QTextEdit()
        self.raw_log_view.setObjectName("raw_log_view")
        self.raw_log_view.setReadOnly(True)
        self.raw_log_view.setMinimumHeight(30)
        self.raw_log_view.setPlaceholderText(
            "Chunk id | absolute time | text | avg_logprob | no_speech_prob | "
            "compression_ratio"
        )
        raw_layout.addWidget(self.raw_log_view)
        raw_controls = QHBoxLayout()
        self.auto_scroll_checkbox = QCheckBox("Auto-scroll raw log")
        self.auto_scroll_checkbox.setObjectName("auto_scroll_checkbox")
        self.auto_scroll_checkbox.setChecked(True)
        self.save_log_button = QPushButton("Save raw log…")
        self.save_log_button.setObjectName("save_log_button")
        self.save_log_button.clicked.connect(self.save_raw_log)
        raw_controls.addWidget(self.auto_scroll_checkbox)
        raw_controls.addWidget(self.save_log_button)
        raw_controls.addStretch(1)
        raw_layout.addLayout(raw_controls)

        # The raw-audio controls get their own wrapping row; the folder path is
        # long and must not clip at 1366 px.
        raw_audio_controls = QHBoxLayout()
        self.save_raw_audio_checkbox = QCheckBox("Save raw audio (debug)")
        self.save_raw_audio_checkbox.setObjectName("save_raw_audio_checkbox")
        self.save_raw_audio_checkbox.setChecked(False)
        self.save_raw_audio_checkbox.toggled.connect(
            self._on_save_raw_audio_toggled
        )
        self.raw_audio_label = QLabel("No raw-audio folder selected")
        self.raw_audio_label.setObjectName("raw_audio_label")
        self.raw_audio_label.setWordWrap(True)
        self.open_raw_audio_button = QPushButton("Open folder")
        self.open_raw_audio_button.setObjectName("open_raw_audio_button")
        self.open_raw_audio_button.setEnabled(False)
        self.open_raw_audio_button.clicked.connect(self._open_raw_audio_folder)
        raw_audio_controls.addWidget(self.save_raw_audio_checkbox)
        raw_audio_controls.addWidget(self.raw_audio_label, 1)
        raw_audio_controls.addWidget(self.open_raw_audio_button)
        raw_layout.addLayout(raw_audio_controls)
        splitter.addWidget(raw_box)

        matches_box = QGroupBox("Keyword matches")
        self.matches_box = matches_box
        # The matches box must show >=4 whole match rows — including the
        # Correct/Incorrect buttons in the Feedback column — without clipping
        # at 1366x768.
        matches_box.setMinimumHeight(220)
        matches_layout = QVBoxLayout(matches_box)
        self.matches_table = QTableWidget(0, 13)
        self.matches_table.setObjectName("matches_table")
        self.matches_table.setHorizontalHeaderLabels(
            [
                "Time",
                "Keyword",
                "Similarity",
                "Text",
                "Matched span",
                "Evidence",
                "Session",
                "Level",
                "Sources",
                "Source",
                "Feedback",
                "Match kind",
                "Matched syllables",
            ]
        )
        self.matches_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.matches_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        header = self.matches_table.horizontalHeader()
        header.setMinimumSectionSize(60)
        # Every column gets an explicit policy so no column — notably the
        # Feedback column with its Correct/Incorrect buttons — is left at a
        # default width that elides its content ("Incorrect" -> "ncorrec").
        for column in (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.matches_table.resizeColumnsToContents()
        # The table itself must be tall enough for the header plus >=4 whole
        # rows, so the Feedback buttons of four matches stay fully visible.
        row_height = self.matches_table.verticalHeader().defaultSectionSize()
        self.matches_table.setMinimumHeight(
            header.sizeHint().height() + 4 * row_height
        )
        matches_layout.addWidget(self.matches_table)
        evidence_controls = QHBoxLayout()
        self.play_evidence_button = QPushButton("Play selected evidence")
        self.play_evidence_button.setObjectName("play_evidence_button")
        self.play_evidence_button.clicked.connect(self._play_selected_evidence)
        self.open_evidence_button = QPushButton("Open evidence folder")
        self.open_evidence_button.setObjectName("open_evidence_button")
        self.open_evidence_button.clicked.connect(self._open_evidence_folder)
        self.approve_alias_button = QPushButton("Approve alias…")
        self.approve_alias_button.setObjectName("approve_alias_button")
        self.approve_alias_button.clicked.connect(self._show_alias_review)
        self.play_button = self.play_evidence_button
        self.open_folder_button = self.open_evidence_button
        evidence_controls.addWidget(self.play_evidence_button)
        evidence_controls.addWidget(self.open_evidence_button)
        evidence_controls.addWidget(self.approve_alias_button)
        evidence_controls.addStretch(1)
        matches_layout.addLayout(evidence_controls)
        splitter.addWidget(matches_box)
        splitter.setChildrenCollapsible(False)
        splitter.setMinimumHeight(340)
        splitter.setSizes([90, 120, 130])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 1)
        layout.addWidget(splitter, 1)

        status_row = QHBoxLayout()
        self.behind_label = QLabel("Not running behind")
        self.behind_label.setObjectName("behind_label")
        self.behind_label.setWordWrap(True)
        status_row.addWidget(self.behind_label, 1)
        self.timing_label = QLabel("Per-chunk latency: —")
        self.timing_label.setObjectName("timing_label")
        self.timing_label.setWordWrap(True)
        status_row.addWidget(self.timing_label, 1)
        layout.addLayout(status_row)

        self.rtf_label = QLabel("RTF: — (start listening to measure)")
        self.rtf_label.setObjectName("rtf_label")
        layout.addWidget(self.rtf_label)

        self.tentative_label = QLabel("Tentative (streaming, never counted): —")
        self.tentative_label.setObjectName("tentative_label")
        self.tentative_label.setWordWrap(True)
        layout.addWidget(self.tentative_label)

        self.summary_label = QLabel("No detections yet.")
        self.summary_label.setObjectName("summary_label")
        layout.addWidget(self.summary_label)
        self.live_scroll = outer_scroll
        return outer_scroll

    def _build_engine_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)

        self.engine_mode_combo = QComboBox()
        self.engine_mode_combo.setObjectName("engine_mode_combo")
        self.engine_mode_combo.addItem("Local (faster-whisper)", "local")
        self.engine_mode_combo.addItem("API (Groq / OpenAI-compatible)", "api")
        self.engine_mode_combo.currentIndexChanged.connect(
            self._on_engine_mode_changed
        )
        form.addRow("Engine mode:", self.engine_mode_combo)

        self.api_provider_combo = QComboBox()
        self.api_provider_combo.setObjectName("api_provider_combo")
        self.api_provider_combo.addItem("Groq (multi-key rotation)", "groq")
        self.api_provider_combo.addItem("OpenAI-compatible endpoint", "openai")
        self.api_provider_combo.currentIndexChanged.connect(
            self._on_engine_mode_changed
        )
        form.addRow("API provider:", self.api_provider_combo)

        self.groq_keys_input = QLineEdit()
        self.groq_keys_input.setObjectName("groq_keys_input")
        self.groq_keys_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.groq_keys_input.setPlaceholderText(
            "gsk_key1, gsk_key2 … (masked; stored in keyring or a 0600 file)"
        )
        form.addRow("Groq API keys:", self.groq_keys_input)

        self.groq_model_combo = QComboBox()
        self.groq_model_combo.setObjectName("groq_model_combo")
        self.groq_model_combo.setEditable(True)
        for model_name in GROQ_STATIC_MODELS:
            self.groq_model_combo.addItem(model_name, model_name)
        self.groq_model_combo.setCurrentText(DEFAULT_GROQ_MODEL)
        form.addRow("Groq model:", self.groq_model_combo)

        groq_buttons = QHBoxLayout()
        self.fetch_groq_models_button = QPushButton("Fetch live model list")
        self.fetch_groq_models_button.setObjectName("fetch_groq_models_button")
        self.fetch_groq_models_button.clicked.connect(self._fetch_groq_models)
        self.save_keys_button = QPushButton("Save keys securely")
        self.save_keys_button.setObjectName("save_keys_button")
        self.save_keys_button.clicked.connect(self._save_api_keys)
        groq_buttons.addWidget(self.fetch_groq_models_button)
        groq_buttons.addWidget(self.save_keys_button)
        groq_buttons.addStretch(1)
        form.addRow("", groq_buttons)

        self.openai_base_input = QLineEdit()
        self.openai_base_input.setObjectName("openai_base_input")
        self.openai_base_input.setPlaceholderText(
            "https://api.openai.com  or  http://localhost:8000"
        )
        form.addRow("OpenAI base URL:", self.openai_base_input)

        self.openai_key_input = QLineEdit()
        self.openai_key_input.setObjectName("openai_key_input")
        self.openai_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("OpenAI API key:", self.openai_key_input)

        self.openai_model_input = QLineEdit("whisper-1")
        self.openai_model_input.setObjectName("openai_model_input")
        form.addRow("OpenAI model:", self.openai_model_input)

        self.groq_usage_label = QLabel("No Groq session yet.")
        self.groq_usage_label.setObjectName("groq_usage_label")
        self.groq_usage_label.setWordWrap(True)
        self.groq_usage_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("Key usage:", self.groq_usage_label)

        self.settings_hint_label = QLabel(
            "Local mode never downloads while listening: install or bundle the "
            "model first. API keys are masked here and never written to logs."
        )
        self.settings_hint_label.setObjectName("settings_hint_label")
        self.settings_hint_label.setWordWrap(True)
        form.addRow("", self.settings_hint_label)
        form.addRow(self._build_verification_group())
        form.addRow(self._build_runtime_group())
        form.addRow(self._build_discord_group())
        return page

    # ------------------------------------------- v5 verification settings
    def _build_verification_group(self) -> QWidget:
        group = QGroupBox("Third-party STT verification (optional, default OFF)")
        group.setObjectName("verify_group")
        layout = QVBoxLayout(group)
        warning = QLabel(
            "Privacy: when a local match is only “có thể”, enabling this sends a "
            "short clip (~10 s) around that match to the providers you tick. "
            "OFF by default. Keys are echoed masked and never written to logs."
        )
        warning.setObjectName("verify_privacy_label")
        warning.setWordWrap(True)
        layout.addWidget(warning)
        self.verify_consent_checkbox = QCheckBox(
            "I consent to sending short audio clips to the enabled STT providers"
        )
        self.verify_consent_checkbox.setObjectName("verify_consent_checkbox")
        self.verify_consent_checkbox.setChecked(False)
        layout.addWidget(self.verify_consent_checkbox)

        def add_provider(name: str, label: str, placeholder: str) -> None:
            row = QHBoxLayout()
            enable = QCheckBox(label)
            enable.setObjectName(f"verify_{name}_checkbox")
            enable.setChecked(False)
            key = QLineEdit()
            key.setObjectName(f"verify_{name}_key_input")
            key.setEchoMode(QLineEdit.EchoMode.Password)
            key.setPlaceholderText(placeholder)
            row.addWidget(enable)
            row.addWidget(key, 1)
            layout.addLayout(row)
            setattr(self, f"verify_{name}_checkbox", enable)
            setattr(self, f"verify_{name}_key_input", key)

        add_provider("groq", "Groq (whisper-large-v3, OpenAI-compatible)", "gsk_… (masked)")
        add_provider("google", "Google Speech-to-Text (vi-VN)", "Google API key (masked)")
        add_provider("azure", "Azure Speech (vi-VN, phrase list)", "Azure subscription key (masked)")
        region_row = QHBoxLayout()
        region_row.addWidget(QLabel("Azure region:"))
        self.verify_azure_region_input = QLineEdit("southeastasia")
        self.verify_azure_region_input.setObjectName("verify_azure_region_input")
        region_row.addWidget(self.verify_azure_region_input, 1)
        layout.addLayout(region_row)

        thresholds = QHBoxLayout()
        thresholds.addWidget(QLabel("grey low"))
        self.verify_grey_low_spin = QDoubleSpinBox()
        self.verify_grey_low_spin.setObjectName("verify_grey_low_spin")
        thresholds.addWidget(self.verify_grey_low_spin)
        thresholds.addWidget(QLabel("possible"))
        self.verify_possible_spin = QDoubleSpinBox()
        self.verify_possible_spin.setObjectName("verify_possible_spin")
        thresholds.addWidget(self.verify_possible_spin)
        thresholds.addWidget(QLabel("confirm"))
        self.verify_confirm_spin = QDoubleSpinBox()
        self.verify_confirm_spin.setObjectName("verify_confirm_spin")
        thresholds.addWidget(self.verify_confirm_spin)
        for spin, value in (
            (self.verify_grey_low_spin, 0.60),
            (self.verify_possible_spin, 0.60),
            (self.verify_confirm_spin, 0.85),
        ):
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setDecimals(2)
            spin.setValue(value)
        layout.addLayout(thresholds)

        weights = QHBoxLayout()
        self.verify_weight_spins: dict[str, QDoubleSpinBox] = {}
        for name, default in (
            ("local", 1.0),
            ("groq", 1.0),
            ("google", 1.0),
            ("azure", 1.0),
        ):
            weights.addWidget(QLabel(name))
            spin = QDoubleSpinBox()
            spin.setObjectName(f"verify_{name}_weight_spin")
            spin.setRange(0.0, 5.0)
            spin.setSingleStep(0.1)
            spin.setDecimals(1)
            spin.setValue(default)
            weights.addWidget(spin)
            self.verify_weight_spins[name] = spin
        layout.addLayout(weights)

        quota = QHBoxLayout()
        quota.addWidget(QLabel("quota/day"))
        self.verify_daily_seconds_spin = QDoubleSpinBox()
        self.verify_daily_seconds_spin.setObjectName("verify_daily_seconds_spin")
        self.verify_daily_seconds_spin.setRange(0.0, 1_000_000.0)
        self.verify_daily_seconds_spin.setDecimals(0)
        self.verify_daily_seconds_spin.setSuffix(" s")
        self.verify_daily_seconds_spin.setValue(0.0)
        self.verify_daily_seconds_spin.setToolTip(
            "0 = no local cap (provider 429 limits still apply). Set the audio "
            "seconds from your provider's free tier."
        )
        quota.addWidget(self.verify_daily_seconds_spin)
        quota.addWidget(QLabel("/month"))
        self.verify_monthly_seconds_spin = QDoubleSpinBox()
        self.verify_monthly_seconds_spin.setObjectName("verify_monthly_seconds_spin")
        self.verify_monthly_seconds_spin.setRange(0.0, 10_000_000.0)
        self.verify_monthly_seconds_spin.setDecimals(0)
        self.verify_monthly_seconds_spin.setSuffix(" s")
        self.verify_monthly_seconds_spin.setValue(0.0)
        quota.addWidget(self.verify_monthly_seconds_spin)
        quota.addWidget(QLabel("/min"))
        self.verify_rpm_spin = QSpinBox()
        self.verify_rpm_spin.setObjectName("verify_rpm_spin")
        self.verify_rpm_spin.setRange(0, 600)
        self.verify_rpm_spin.setValue(0)
        quota.addWidget(self.verify_rpm_spin)
        layout.addLayout(quota)

        self.verify_status_label = QLabel("Verification OFF (default).")
        self.verify_status_label.setObjectName("verify_status_label")
        self.verify_status_label.setWordWrap(True)
        layout.addWidget(self.verify_status_label)
        self.verify_consent_checkbox.toggled.connect(self._update_verify_status)
        for name in ("groq", "google", "azure"):
            getattr(self, f"verify_{name}_checkbox").toggled.connect(
                self._update_verify_status
            )
        return group

    def _build_runtime_group(self) -> QWidget:
        group = QGroupBox("Streaming & denoise (v5)")
        group.setObjectName("runtime_group")
        layout = QVBoxLayout(group)
        self.streaming_mode_combo = QComboBox()
        self.streaming_mode_combo.setObjectName("streaming_mode_combo")
        self.streaming_mode_combo.addItem("Fixed chunks (default)", "fixed")
        self.streaming_mode_combo.addItem(
            "Streaming LocalAgreement-2 (<=30 s buffer, 1.5 s update)", "streaming"
        )
        layout.addWidget(self.streaming_mode_combo)
        cadence = QHBoxLayout()
        cadence.addWidget(QLabel("buffer"))
        self.streaming_buffer_spin = QDoubleSpinBox()
        self.streaming_buffer_spin.setObjectName("streaming_buffer_spin")
        self.streaming_buffer_spin.setRange(5.0, 30.0)
        self.streaming_buffer_spin.setValue(30.0)
        self.streaming_buffer_spin.setSuffix(" s")
        cadence.addWidget(self.streaming_buffer_spin)
        cadence.addWidget(QLabel("update"))
        self.streaming_interval_spin = QDoubleSpinBox()
        self.streaming_interval_spin.setObjectName("streaming_interval_spin")
        self.streaming_interval_spin.setRange(1.0, 2.0)
        self.streaming_interval_spin.setSingleStep(0.1)
        self.streaming_interval_spin.setValue(1.5)
        self.streaming_interval_spin.setSuffix(" s")
        cadence.addWidget(self.streaming_interval_spin)
        cadence.addStretch(1)
        layout.addLayout(cadence)
        self.denoise_checkbox = QCheckBox(
            "Denoise speech before ASR (DeepFilterNet; off by default, lazily imported)"
        )
        self.denoise_checkbox.setObjectName("denoise_checkbox")
        self.denoise_checkbox.setChecked(False)
        layout.addWidget(self.denoise_checkbox)
        self.denoise_status_label = QLabel(
            "Denoise OFF — the audio_whisper.denoise module is not imported."
        )
        self.denoise_status_label.setObjectName("denoise_status_label")
        self.denoise_status_label.setWordWrap(True)
        self.denoise_checkbox.toggled.connect(self._on_denoise_toggled)
        layout.addWidget(self.denoise_status_label)
        return group

    def _denoise_unavailable_hint(self) -> str:
        return (
            "Denoise is unavailable: optional DeepFilterNet ('df') is not installed. "
            "Install with: pip install deepfilternet (optional; pulls torch; not bundled)."
        )

    def _on_denoise_toggled(self, checked: bool) -> None:
        if checked and not self._denoise_available:
            # Disabled in the UI; keep the worker-side guard authoritative even
            # if a caller flips the checkbox programmatically.
            self._report_denoise_unavailable_once()
            return
        self.denoise_status_label.setText(
            "Denoise ON — imported lazily when the worker starts."
            if checked
            else "Denoise OFF — the audio_whisper.denoise module is not imported."
        )

    def _report_denoise_unavailable_once(self, *, saved: bool = False) -> None:
        hint = self._denoise_unavailable_hint()
        self.denoise_status_label.setText(hint)
        self.denoise_checkbox.setToolTip(hint)
        if self._denoise_unavailable_reported:
            return
        self._denoise_unavailable_reported = True
        prefix = "Saved setting denoise=on was turned OFF. " if saved else ""
        self.statusBar().showMessage(prefix + hint)

    def _configure_denoise_availability(self) -> bool:
        try:
            from . import denoise as denoise_module

            available = bool(denoise_module.denoise_available())
        except Exception:
            available = False
        self._denoise_available = available
        if not available:
            self.denoise_checkbox.blockSignals(True)
            self.denoise_checkbox.setChecked(False)
            self.denoise_checkbox.blockSignals(False)
            self.denoise_checkbox.setEnabled(False)
            hint = self._denoise_unavailable_hint()
            self.denoise_checkbox.setToolTip(hint)
            self.denoise_status_label.setText(hint)
        else:
            self.denoise_checkbox.setEnabled(True)
            self.denoise_checkbox.setToolTip(
                "Optional DeepFilterNet speech denoiser; off by default, lazily imported."
            )
            self.denoise_status_label.setText(
                "Denoise ON — imported lazily when the worker starts."
                if self.denoise_checkbox.isChecked()
                else "Denoise OFF — the audio_whisper.denoise module is not imported."
            )
        return available

    def _apply_saved_config(self, settings) -> None:
        if not isinstance(settings, dict):
            return
        if settings.get("denoise"):
            if self._denoise_available:
                self.denoise_checkbox.setChecked(True)
            else:
                self.denoise_checkbox.blockSignals(True)
                self.denoise_checkbox.setChecked(False)
                self.denoise_checkbox.blockSignals(False)
                self._report_denoise_unavailable_once(saved=True)

    def _build_discord_group(self) -> QWidget:
        group = QGroupBox("Discord alerts (webhook)")
        group.setObjectName("discord_group")
        layout = QVBoxLayout(group)
        self.discord_urls_input = QPlainTextEdit()
        self.discord_urls_input.setObjectName("discord_urls_input")
        self.discord_urls_input.setMaximumHeight(56)
        self.discord_urls_input.setPlaceholderText(
            "One webhook URL per line (masked below; never logged)"
        )
        layout.addWidget(self.discord_urls_input)
        self.discord_send_possible_checkbox = QCheckBox(
            "Send/alert “có thể” grey-zone matches (off = only “xác nhận”)"
        )
        self.discord_send_possible_checkbox.setObjectName(
            "discord_send_possible_checkbox"
        )
        self.discord_send_possible_checkbox.setChecked(False)
        layout.addWidget(self.discord_send_possible_checkbox)
        self.discord_attach_wav_checkbox = QCheckBox(
            "Attach evidence WAV (<= 8 MB)"
        )
        self.discord_attach_wav_checkbox.setObjectName("discord_attach_wav_checkbox")
        self.discord_attach_wav_checkbox.setChecked(False)
        layout.addWidget(self.discord_attach_wav_checkbox)
        buttons = QHBoxLayout()
        self.discord_apply_button = QPushButton("Apply webhooks")
        self.discord_apply_button.setObjectName("discord_apply_button")
        self.discord_test_button = QPushButton("Gửi thử")
        self.discord_test_button.setObjectName("discord_test_button")
        buttons.addWidget(self.discord_apply_button)
        buttons.addWidget(self.discord_test_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.discord_masked_label = QLabel("No webhook configured — alerts stay local.")
        self.discord_masked_label.setObjectName("discord_masked_label")
        self.discord_masked_label.setWordWrap(True)
        layout.addWidget(self.discord_masked_label)
        self.discord_status_label = QLabel("")
        self.discord_status_label.setObjectName("discord_status_label")
        self.discord_status_label.setWordWrap(True)
        layout.addWidget(self.discord_status_label)
        self.discord_apply_button.clicked.connect(self._apply_discord_settings)
        self.discord_test_button.clicked.connect(self._send_discord_test)
        self.discord_send_possible_checkbox.toggled.connect(
            lambda _checked: self._apply_discord_settings()
        )
        self.discord_urls_input.textChanged.connect(self._schedule_discord_apply)
        return group

    def streaming_mode(self) -> bool:
        return (self.streaming_mode_combo.currentData() or "fixed") == "streaming"

    def send_possible_enabled(self) -> bool:
        """One switch gates grey-zone alerts for bell, stats, CSV and Discord."""
        return bool(self.discord_send_possible_checkbox.isChecked())

    def _quota_policy(self):
        return verify_stt.QuotaPolicy(
            monthly_seconds=float(self.verify_monthly_seconds_spin.value()),
            daily_seconds=float(self.verify_daily_seconds_spin.value()),
            requests_per_minute=int(self.verify_rpm_spin.value()),
        )

    def verification_config(self):
        quota = self._quota_policy()
        providers = {}
        for name in ("groq", "google", "azure"):
            region = (
                self.verify_azure_region_input.text().strip()
                if name == "azure"
                else ""
            )
            providers[name] = verify_stt.ProviderConfig(
                name=name,
                enabled=getattr(self, f"verify_{name}_checkbox").isChecked(),
                api_key=getattr(self, f"verify_{name}_key_input").text().strip(),
                region=region,
                weight=float(self.verify_weight_spins[name].value()),
                quota=quota,
            )
        consent = bool(self.verify_consent_checkbox.isChecked())
        return verify_stt.VerificationConfig(
            enabled=consent,
            consent=consent,
            grey_low=float(self.verify_grey_low_spin.value()),
            grey_high=float(self.verify_confirm_spin.value()),
            providers=providers,
            weights={
                name: float(spin.value())
                for name, spin in self.verify_weight_spins.items()
            },
            timeout=verify_stt.DEFAULT_TIMEOUT,
        )

    def _verification_active(self) -> bool:
        config = self.verification_config()
        return bool(
            config.enabled
            and config.consent
            and any(item.usable for item in config.providers.values())
        )

    def _update_verify_status(self) -> None:
        label = getattr(self, "verify_status_label", None)
        if label is None:
            return
        config = self.verification_config()
        usable = [item.name for item in config.providers.values() if item.usable]
        if not config.consent:
            label.setText("Verification OFF (consent not given — default).")
        elif not usable:
            label.setText(
                "Consent given, but no provider is enabled with a key: "
                "verification stays inactive."
            )
        else:
            label.setText(
                "Verification ON for “có thể” matches via "
                + ", ".join(usable)
                + f". Quota counters: {default_quota_path()}"
            )

    def _schedule_discord_apply(self) -> None:
        timer = getattr(self, "_discord_apply_timer", None)
        if timer is not None:
            timer.start(400)

    def _apply_discord_settings(self):
        """(Re)build the notifier from the GUI webhook list; mask what we show."""
        from .discord_notify import mask_webhook_url

        raw = self.discord_urls_input.toPlainText().strip()
        urls = [line.strip() for line in raw.splitlines() if line.strip()]
        self._discord_urls = urls
        if urls:
            self.discord_masked_label.setText(
                "Masked webhooks:\n"
                + "\n".join(mask_webhook_url(url) for url in urls)
            )
        else:
            self.discord_masked_label.setText(
                "No webhook configured — alerts stay local."
            )
        notifier = self.set_discord_webhooks(
            urls,
            send_possible=self.send_possible_enabled(),
            post=self._discord_post,
            start_worker=self._discord_start_worker,
        )
        self.discord_status_label.setText(
            "Notifier active." if notifier is not None else "Notifier off."
        )
        self._update_verify_status()
        return notifier

    def _send_discord_test(self) -> bool:
        notifier = self.discord_notifier
        if notifier is None:
            self.discord_status_label.setText(
                "No webhook configured — add one and click Apply webhooks."
            )
            return False
        queued = notifier.send_test()
        self.discord_status_label.setText(
            "Test notification queued." if queued else "Test notification failed."
        )
        return bool(queued)

    def _configure_worker(self, worker) -> None:
        """Apply the GUI runtime settings to a freshly built worker."""
        worker.streaming_mode = self.streaming_mode()
        worker.streaming_buffer_seconds = min(
            30.0, float(self.streaming_buffer_spin.value())
        )
        worker.streaming_update_interval = max(
            0.5, min(2.0, float(self.streaming_interval_spin.value()))
        )
        worker.streaming_clock = getattr(self, "_streaming_clock", time.monotonic)
        worker.denoise_enabled = bool(self.denoise_checkbox.isChecked())
        worker.denoise_backend = "deepfilternet"
        if not worker.denoise_enabled:
            worker._denoiser = None

    def _build_virtual_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.virtual_status_label = QLabel("Checking virtual sound card…")
        self.virtual_status_label.setObjectName("virtual_status_label")
        self.virtual_status_label.setWordWrap(True)
        layout.addWidget(self.virtual_status_label)

        buttons = QHBoxLayout()
        self.create_virtual_button = QPushButton("Create virtual sound card")
        self.create_virtual_button.setObjectName("create_virtual_button")
        self.create_virtual_button.clicked.connect(self._create_virtual_card)
        self.remove_virtual_button = QPushButton("Remove virtual sound card")
        self.remove_virtual_button.setObjectName("remove_virtual_button")
        self.remove_virtual_button.clicked.connect(self._remove_virtual_card)
        self.refresh_virtual_button = QPushButton("Refresh")
        self.refresh_virtual_button.setObjectName("refresh_virtual_button")
        self.refresh_virtual_button.clicked.connect(self._refresh_virtual_status)
        buttons.addWidget(self.create_virtual_button)
        buttons.addWidget(self.remove_virtual_button)
        buttons.addWidget(self.refresh_virtual_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.passthrough_checkbox = QCheckBox(
            "Monitor passthrough (hear the virtual sink; off by default)"
        )
        self.passthrough_checkbox.setObjectName("passthrough_checkbox")
        self.passthrough_checkbox.setChecked(False)
        self.passthrough_checkbox.setEnabled(False)
        self.passthrough_checkbox.toggled.connect(self._on_passthrough_toggled)
        layout.addWidget(self.passthrough_checkbox)

        self.virtual_guidance_label = QLabel("")
        self.virtual_guidance_label.setObjectName("virtual_guidance_label")
        self.virtual_guidance_label.setWordWrap(True)
        self.virtual_guidance_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.virtual_guidance_label, 1)
        return page

    def _build_charts_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        if _MATPLOTLIB_AVAILABLE:
            self.figure = Figure(figsize=(11, 4.2), tight_layout=True)
            self.charts_canvas = FigureCanvas(self.figure)
            self.charts_canvas.setObjectName("charts_canvas")
        else:
            # Charts are a convenience, not a hard dependency: keep the tab
            # usable and explain how to enable the plots.
            self.figure = None
            self.charts_canvas = QLabel(
                "Charts need the optional matplotlib extra:\n"
                "    pip install 'audio-whisper[charts]'\n\n"
                "Transcription, keyword alerts and the statistics table keep "
                "working without it."
            )
            self.charts_canvas.setObjectName("charts_canvas")
            self.charts_canvas.setWordWrap(True)
            self.charts_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.charts_canvas, 1)
        refresh = QPushButton("Refresh charts")
        refresh.clicked.connect(self._refresh_charts)
        row = QHBoxLayout()
        row.addWidget(refresh)
        row.addStretch(1)
        layout.addLayout(row)
        return page

    # -------------------------------------------------------------- devices
    def _refresh_devices(self) -> None:
        mic = self.mic_checkbox.isChecked()
        current = self.device_combo.currentData() if self.device_combo.count() else None
        try:
            devices = list_devices(include_microphones=mic)
        except Exception as exc:
            logger.warning("Could not list audio devices: %s", exc)
            devices = []
        if not devices:
            devices = [
                AudioDevice(
                    id=None,
                    name=DEFAULT_MIC_LABEL if mic else DEFAULT_DEVICE_LABEL,
                    kind="microphone" if mic else "loopback",
                    is_default=True,
                )
            ]
        else:
            devices[0] = AudioDevice(
                id=None,
                name=DEFAULT_MIC_LABEL if mic else DEFAULT_DEVICE_LABEL,
                kind="microphone" if mic else "loopback",
                is_default=True,
            )
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for device in devices:
            self.device_combo.addItem(device.label, device.id)
        if current is not None:
            index = self.device_combo.findData(current)
            if index >= 0:
                self.device_combo.setCurrentIndex(index)
        else:
            self.device_combo.setCurrentIndex(0)
        self.device_combo.blockSignals(False)
        self.statusBar().showMessage(
            f"{self.device_combo.count()} device(s) — "
            + ("microphone enabled" if mic else "microphone off; loopback only")
        )

    def _on_mic_toggled(self, checked: bool) -> None:
        self._refresh_devices()
        self.statusBar().showMessage(
            "Microphone capture ON" if checked else "Microphone capture OFF"
        )

    def _on_mute_toggled(self, checked: bool) -> None:
        if checked:
            self.alerter.stop(mute=True)
            self.statusBar().showMessage("Alerts muted — bell stopped")
        else:
            self.alerter.unmute()
            self.statusBar().showMessage("Alerts unmuted")

    # ------------------------------------------------------------ listening
    def threshold_value(self) -> float:
        return max(1, self.threshold_spin.value()) / 100.0

    def current_model(self) -> str:
        data = self.model_combo.currentData()
        text = self.model_combo.currentText().strip()
        index = self.model_combo.currentIndex()
        selected_text = self.model_combo.itemText(index) if index >= 0 else ""
        if data and text and text == selected_text:
            return str(data)
        # The combo is editable: a typed local CT2 path must be what both the
        # offline status row and the engine use.
        return text or (str(data) if data else DEFAULT_MODEL)

    def _transcribe_params(self, language: str) -> TranscribeParams:
        """Collect exactly the values shown in the GUI into one object."""
        hotwords = self.hotwords_input.text().strip()
        use_hotwords = bool(self.hotwords_checkbox.isChecked())
        if use_hotwords and not hotwords:
            specs = parse_keyword_specs(self.keyword_input.toPlainText())
            proper_names = [
                form
                for spec in specs
                if spec.proper_name
                for form in spec.forms()
            ]
            if proper_names:
                hotwords = ", ".join(proper_names)
        use_hotwords = use_hotwords and bool(hotwords)
        if not use_hotwords:
            hotwords = ""
        return TranscribeParams(
            language=language or "vi",
            beam_size=int(self.beam_size_spin.value()),
            temperature=parse_temperature(self.temperature_input.text()),
            no_speech_threshold=float(self.no_speech_spin.value()),
            log_prob_threshold=float(self.log_prob_spin.value()),
            compression_ratio_threshold=float(self.compression_ratio_spin.value()),
            vad_filter=bool(self.vad_checkbox.isChecked()),
            word_timestamps=True,
            hotwords=hotwords,
            use_hotwords=use_hotwords,
        )

    # ----------------------------------------------------- device defaults
    def _refresh_recommendation(self) -> None:
        try:
            selection = models.select_default_model(models.detect_device())
        except Exception as exc:
            logger.debug("Device detection failed; showing default recommendation: %s", exc)
            selection = models.select_default_model(models.DeviceInfo())
        self._auto_selection = selection
        self.recommendation_label.setText(
            f"Recommended: {selection.model} · {selection.compute_type} · "
            f"{selection.device}. {selection.reason}"
        )
        # Auto-select must be honest at startup too: the visible combos show
        # exactly what will be used, not the old manual default.
        if self.auto_select_checkbox.isChecked():
            self._apply_recommendation(selection, announce=False)

    def _on_compute_changed(self, _index: int) -> None:
        """Re-apply the per-device default when the compute target changes."""
        if self.auto_select_checkbox.isChecked():
            self._refresh_recommendation()

    def _requested_compute_type(self) -> str:
        data = self.compute_type_combo.currentData()
        text = str(data or gpu_setup.AUTO).strip().lower()
        return text or gpu_setup.AUTO

    def _compute_type_choice(self, device: str) -> str:
        requested = self._requested_compute_type()
        if requested == gpu_setup.AUTO and not str(device).startswith("cuda"):
            return "int8"
        return requested

    def _set_compute_type_widget(self, compute_type: str | None) -> None:
        if compute_type is None or self.auto_select_checkbox.isChecked():
            index = self.compute_type_combo.findData(gpu_setup.AUTO)
        else:
            index = self.compute_type_combo.findData(compute_type)
        if index >= 0:
            self.compute_type_combo.blockSignals(True)
            self.compute_type_combo.setCurrentIndex(index)
            self.compute_type_combo.blockSignals(False)

    def gpu_report(self, device_index: int | None = None) -> gpu_setup.GpuReport:
        """Build the same report the Check GPU dialog shows (testable)."""
        index = self.device_index_spin.value() if device_index is None else device_index
        return gpu_setup.collect_report(
            int(index), requested=self._requested_compute_type()
        )

    def check_gpu(self) -> None:
        """Open the non-modal Check GPU dialog."""
        self._gpu_dialog = GpuCheckDialog(self.gpu_report(), self)
        self._gpu_dialog.show()

    def _select_model(self, name: str) -> None:
        spec = models.get_spec(name)
        repo = spec.repo_id if spec else name
        candidates = [repo]
        if spec is not None:
            candidates.extend([spec.name, spec.display])
        index = -1
        for candidate in candidates:
            index = self.model_combo.findData(candidate)
            if index >= 0:
                break
            index = self.model_combo.findText(candidate)
            if index >= 0:
                break
        if index < 0:
            label = spec.display if spec else name
            self.model_combo.addItem(label, repo)
            index = self.model_combo.count() - 1
        self.model_combo.setCurrentIndex(index)

    def _on_auto_select_toggled(self, checked: bool) -> None:
        """Ticking Auto-select immediately applies the per-device default."""
        if not checked:
            self.statusBar().showMessage(
                "Auto-select off — the manual model/compute choice is used"
            )
            return
        self._apply_recommendation()

    def _apply_recommendation(
        self,
        selection: models.ModelSelection | None = None,
        *,
        announce: bool = True,
    ) -> None:
        selection = selection or self._auto_selection or models.select_default_model(
            models.detect_device()
        )
        self._auto_selection = selection
        self._select_model(selection.model)
        index = self.compute_combo.findData(selection.device)
        if index >= 0:
            self.compute_combo.blockSignals(True)
            self.compute_combo.setCurrentIndex(index)
            self.compute_combo.blockSignals(False)
        self._set_compute_type_widget(selection.compute_type)
        cuda_index = self.compute_combo.findData("cuda")
        if cuda_index >= 0:
            self.compute_combo.setItemText(
                cuda_index, device_label("cuda", selection.compute_type)
            )
        self._refresh_model_status()
        if announce:
            self.statusBar().showMessage(
                f"Applied {selection.model} ({selection.compute_type}) on "
                f"{selection.device}"
            )

    def _startup_selection(self) -> tuple[str, str, str]:
        if self.auto_select_checkbox.isChecked():
            selection = self._auto_selection or models.select_default_model(
                models.detect_device()
            )
            self._auto_selection = selection
            self._select_model(selection.model)
            index = self.compute_combo.findData(selection.device)
            if index >= 0:
                self.compute_combo.setCurrentIndex(index)
            return selection.model, selection.device, selection.compute_type
        device = str(self.compute_combo.currentData() or "cpu")
        compute = self._compute_type_choice(device)
        return self.current_model(), device, compute

    # ------------------------------------------------------- API settings
    def _on_engine_mode_changed(self) -> None:
        api = (self.engine_mode_combo.currentData() or "local") == "api"
        provider = self.api_provider_combo.currentData() or "groq"
        groq = api and provider == "groq"
        openai = api and provider != "groq"
        for widget in (
            self.api_provider_combo,
            self.groq_keys_input,
            self.groq_model_combo,
            self.fetch_groq_models_button,
            self.save_keys_button,
        ):
            widget.setEnabled(groq)
        for widget in (
            self.openai_base_input,
            self.openai_key_input,
            self.openai_model_input,
        ):
            widget.setEnabled(openai)
        self.api_provider_combo.setEnabled(api)
        # In API mode the local model/compute/offline controls cannot affect
        # the engine, so make that visible instead of leaving stale controls.
        for widget in (
            self.model_combo,
            self.compute_combo,
            self.compute_type_combo,
            self.device_index_spin,
            self.auto_select_checkbox,
            self.apply_recommendation_button,
            self.install_model_button,
            self.model_status_label,
            self.recommendation_label,
        ):
            widget.setEnabled(not api)
        self._refresh_model_status()

    def _groq_keys(self) -> list[str]:
        return [
            key
            for key in re.split(r"[\s,;]+", self.groq_keys_input.text().strip())
            if key
        ]

    def _save_api_keys(self) -> None:
        keys = self._groq_keys()
        if not keys:
            self.statusBar().showMessage("No Groq keys entered")
            return
        try:
            from .engines import KeyStore

            KeyStore().save_groq_keys(keys)
        except Exception as exc:
            self.statusBar().showMessage(f"Could not save keys: {exc}")
            return
        self.groq_keys_input.setText(", ".join(keys))
        self.groq_keys_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.statusBar().showMessage(
            f"Saved {len(keys)} Groq key(s) securely (masked in the GUI)"
        )

    def _fetch_groq_models(self) -> None:
        keys = self._groq_keys()
        if not keys:
            self.statusBar().showMessage("Enter at least one Groq key first")
            return
        try:
            engine = GroqEngine(keys, model=self.groq_model_combo.currentText())
            models_list = engine.list_models()
        except Exception as exc:
            self.statusBar().showMessage(f"Could not fetch Groq models: {exc}")
            return
        current = self.groq_model_combo.currentText()
        self.groq_model_combo.clear()
        for name in models_list:
            self.groq_model_combo.addItem(name, name)
        index = self.groq_model_combo.findText(current)
        if index >= 0:
            self.groq_model_combo.setCurrentIndex(index)
        self.statusBar().showMessage(
            f"Groq model list: {', '.join(models_list)}"
        )

    def _load_saved_keys(self) -> None:
        try:
            from .engines import KeyStore

            keys = KeyStore().load_groq_keys()
        except Exception as exc:
            logger.warning("Could not load saved keys: %s", exc)
            return
        if keys:
            self.groq_keys_input.setText(", ".join(keys))
            self.groq_keys_input.setEchoMode(QLineEdit.EchoMode.Password)

    def _refresh_groq_usage(self, engine=None) -> None:  # noqa: ANN001
        if engine is None:
            engine = self.engine
        pool = getattr(engine, "key_pool", None)
        if pool is None:
            self.groq_usage_label.setText(
                "No Groq session yet (local mode or not started)."
            )
            return
        rows = pool.summary()
        if not rows:
            self.groq_usage_label.setText("No Groq keys configured.")
            return
        lines = []
        for row in rows:
            state = "disabled" if row["disabled"] else "ready"
            cooldown = float(row["cooldown_seconds"] or 0.0)
            if cooldown > 0:
                state = f"cooldown {cooldown:.0f}s"
            reason = f" — {row['reason']}" if row["reason"] else ""
            lines.append(
                f"{row['masked']}: uses {row['uses']}, ok {row['successes']}, "
                f"fail {row['failures']}, {state}{reason}"
            )
        self.groq_usage_label.setText(" | ".join(lines))

    def _start_engine_usage_timer(self) -> None:
        if getattr(self.engine, "key_pool", None) is not None:
            self.usage_timer.start()
            self._refresh_groq_usage(self.engine)

    def _stop_engine_usage_timer(self) -> None:
        self.usage_timer.stop()

    # ------------------------------------------------------ virtual audio
    def _refresh_virtual_status(self) -> None:
        try:
            status = self.virtual_manager.status()
        except Exception as exc:
            self._virtual_status = None
            self.virtual_status_label.setText(f"Virtual audio check failed: {exc}")
            return
        self._virtual_status = status
        self.virtual_status_label.setText(status.message)
        guidance = status.guidance
        if not guidance and status.backend.startswith("wasapi"):
            guidance = windows_guidance()
        self.virtual_guidance_label.setText(guidance)
        linux = status.backend.startswith(("pulse", "pipewire"))
        self.create_virtual_button.setEnabled(
            bool(linux and status.supported and not status.created)
        )
        self.remove_virtual_button.setEnabled(bool(linux and status.created))
        self.passthrough_checkbox.blockSignals(True)
        self.passthrough_checkbox.setChecked(bool(status.passthrough))
        self.passthrough_checkbox.setEnabled(bool(linux and status.created))
        self.passthrough_checkbox.blockSignals(False)

    def _create_virtual_card(self) -> None:
        try:
            card = self.virtual_manager.create()
        except Exception as exc:
            self.virtual_status_label.setText(f"Could not create virtual card: {exc}")
            self.statusBar().showMessage(f"Virtual sound card error: {exc}")
            return
        self.statusBar().showMessage(
            f"Created {card.sink_name}; select {card.monitor_source} as the "
            "audio device"
        )
        self._refresh_virtual_status()

    def _remove_virtual_card(self) -> None:
        try:
            removed = self.virtual_manager.remove()
        except Exception as exc:
            self.virtual_status_label.setText(f"Could not remove virtual card: {exc}")
            return
        self.statusBar().showMessage(
            "Virtual sound card removed" if removed else "No virtual card to remove"
        )
        self._refresh_virtual_status()

    def _on_passthrough_toggled(self, checked: bool) -> None:
        try:
            self.virtual_manager.set_passthrough(bool(checked))
        except Exception as exc:
            self.passthrough_checkbox.blockSignals(True)
            self.passthrough_checkbox.setChecked(not checked)
            self.passthrough_checkbox.blockSignals(False)
            self.statusBar().showMessage(f"Passthrough error: {exc}")
            return
        self.statusBar().showMessage(
            "Monitor passthrough ON (you will hear the virtual sink)"
            if checked
            else "Monitor passthrough OFF (silent capture)"
        )

    # ------------------------------------------------------ model install
    def _install_in_progress(self) -> bool:
        worker = self.model_install_worker
        if worker is not None and worker.isRunning():
            return True
        return self.state_machine.state is ListeningState.DOWNLOADING

    def _refresh_model_status(self) -> None:
        if not hasattr(self, "model_status_label"):
            return
        api = (self.engine_mode_combo.currentData() or "local") == "api"
        if api:
            self.model_status_label.setText(
                "Local models are not used while the API engine is selected."
            )
            self.install_model_button.setEnabled(False)
            return
        if self._install_in_progress():
            self.install_model_button.setText("Downloading…")
            self.install_model_button.setEnabled(False)
            return
        name = self.current_model()
        location = models.resolve_model(name)
        if location.installed:
            self.model_status_label.setText(
                f"{name}: Installed (offline-ready) — {location.source}: "
                f"{location.local_path}"
            )
            self.install_model_button.setText("Reinstall model")
            self.install_model_button.setEnabled(True)
            return
        spec = models.get_spec(name)
        if spec is None:
            self.model_status_label.setText(
                f"{name}: Not installed. Install a known model or type a local "
                "CT2 path."
            )
            self.install_model_button.setEnabled(False)
            return
        if not spec.ct2:
            self.model_status_label.setText(
                f"{name}: PhoWhisper needs a one-time CT2 conversion; see README."
            )
            self.install_model_button.setEnabled(False)
            return
        self.model_status_label.setText(
            f"{name}: Not installed (~{spec.approx_gib:.1f} GiB). "
            "Listening will not download silently."
        )
        self.install_model_button.setEnabled(True)
        self.install_model_button.setText("Install model (offline)")

    def _install_model(self) -> None:
        if (
            self.model_install_worker is not None
            and self.model_install_worker.isRunning()
        ):
            return
        name = self.current_model()
        if models.resolve_model(name).installed:
            self._refresh_model_status()
            self.statusBar().showMessage(f"{name} is already available offline")
            return
        spec = models.get_spec(name)
        if spec is None or not spec.ct2:
            self._refresh_model_status()
            return
        self.state_machine.begin_download(name)
        worker = ModelInstallWorker(name, parent=self)
        worker.progress.connect(self._on_install_progress)
        worker.finished_ok.connect(self._on_install_finished)
        worker.failed.connect(self._on_install_failed)
        worker.cancelled.connect(self._on_install_cancelled)
        worker.finished.connect(self._on_install_worker_finished)
        self.model_install_worker = worker
        self.install_model_button.setText("Downloading…")
        self.install_model_button.setEnabled(False)
        worker.start()

    def _on_install_progress(self, done: int, total: int) -> None:
        self.state_machine.update_progress(done, total)

    def _on_install_finished(self, path: str) -> None:
        self.state_machine.downloading_finished()
        self.state_machine.stop()
        self._refresh_model_status()
        self.statusBar().showMessage(f"Model installed for offline use: {path}")

    def _on_install_failed(self, message: str) -> None:
        self.state_machine.fail(message)
        self._refresh_model_status()
        self._on_error(message)

    def _on_install_cancelled(self) -> None:
        self.state_machine.cancelled()
        self._refresh_model_status()
        self.statusBar().showMessage("Model download cancelled")

    def _on_install_worker_finished(self) -> None:
        self.model_install_worker = None
        # Always restore the button, including cancel/error paths.
        self._refresh_model_status()

    def _cancel_install(self) -> None:
        self.state_machine.cancel()
        if self.model_install_worker is not None:
            self.model_install_worker.cancel()
        self.statusBar().showMessage("Cancelling model download…")

    # ------------------------------------------------------- state machine
    def _on_state_update(self, update: StateUpdate) -> None:
        state = update.state
        if state is ListeningState.DOWNLOADING:
            self.progress_label.setText(
                f"{update.message} — {format_bytes(update.bytes_done)} / "
                f"{format_bytes(update.bytes_total)}"
                + (f" ({update.percent}%)" if update.percent is not None else "")
            )
            self.progress_label.setVisible(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(
                0, 0 if not update.bytes_total else update.bytes_total
            )
            if update.bytes_total:
                self.progress_bar.setValue(update.bytes_done)
            self.cancel_button.setVisible(True)
        elif state is ListeningState.LOADING:
            self.progress_label.setText(update.message)
            self.progress_label.setVisible(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            self.cancel_button.setVisible(False)
        elif state is ListeningState.OPENING_DEVICE:
            self.progress_label.setText(update.message)
            self.progress_label.setVisible(True)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 0)
            self.cancel_button.setVisible(False)
        elif state is ListeningState.LISTENING:
            self.progress_label.setVisible(False)
            self.progress_bar.setVisible(False)
            self.cancel_button.setVisible(False)
        elif state is ListeningState.ERROR:
            self.progress_label.setText(update.message)
            self.progress_label.setVisible(True)
            self.progress_bar.setVisible(False)
            self.cancel_button.setVisible(False)
        else:
            self.progress_label.setVisible(False)
            self.progress_bar.setVisible(False)
            self.cancel_button.setVisible(False)
        self._sync_listening_buttons(state=state)

    def _worker_is_running(self) -> bool:
        worker = self.worker
        if worker is None:
            return False
        checker = getattr(worker, "isRunning", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                return False
        # Lightweight test doubles without isRunning count as active.
        return True

    def _sync_listening_buttons(self, state: ListeningState | None = None) -> None:
        current = state if state is not None else self.state_machine.state
        if current is ListeningState.DOWNLOADING:
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            return
        if self._worker_is_running():
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            return
        busy = current in (
            ListeningState.LOADING,
            ListeningState.OPENING_DEVICE,
            ListeningState.STOPPING,
        )
        self.start_button.setEnabled(not busy)
        self.stop_button.setEnabled(False)

    def _on_worker_state(self, state_name: str) -> None:
        if self.worker is None or self._ignore_worker_state:
            return
        try:
            state = ListeningState(state_name)
        except ValueError:
            try:
                state = ListeningState[str(state_name)]
            except KeyError:
                return
        if state is ListeningState.LOADING:
            self.state_machine.begin_loading(self._active_model)
        elif state is ListeningState.OPENING_DEVICE:
            if self.state_machine.state not in (
                ListeningState.LOADING,
                ListeningState.OPENING_DEVICE,
            ):
                self.state_machine.begin_loading(self._active_model)
            self.state_machine.device_opened()
        elif state is ListeningState.LISTENING:
            if self.state_machine.state is ListeningState.IDLE:
                self.state_machine.begin_loading(self._active_model)
                self.state_machine.device_opened()
            self.state_machine.first_chunk()

    def _on_rtf(self, rtf: float) -> None:
        if rtf <= 0:
            self.rtf_label.setText("RTF: measuring…")
        elif rtf > 1.0:
            self.rtf_label.setText(
                f"RTF {rtf:.2f} — behind real-time ({rtf:.1f}× audio time)"
            )
        else:
            self.rtf_label.setText(f"RTF {rtf:.2f} — {1.0 / rtf:.1f}× real-time")

    # -------------------------------------------------------- worker setup
    def _make_capture(self, device: str | None, mic: bool) -> CaptureStream:
        return create_capture(device=device, mic=mic)

    def _device_for_start(self, mic: bool) -> str | None:
        return self.device_combo.currentData()

    def _build_api_engine(self, language: str, keywords: list[str]):
        prompt = (
            self.hotwords_input.text().strip()
            if self.hotwords_checkbox.isChecked()
            else ""
        )
        provider = self.api_provider_combo.currentData() or "groq"
        if provider == "groq":
            keys = self._groq_keys()
            if not keys:
                raise ValueError("Enter at least one Groq API key")
            model = (
                self.groq_model_combo.currentText().strip() or DEFAULT_GROQ_MODEL
            )
            return (
                GroqEngine(
                    keys,
                    model=model,
                    language=language,
                    prompt=prompt,
                ),
                model,
            )
        base = self.openai_base_input.text().strip()
        key = self.openai_key_input.text().strip()
        model = self.openai_model_input.text().strip() or "whisper-1"
        if not base or not key:
            raise ValueError("Enter the OpenAI-compatible base URL and API key")
        return (
            OpenAICompatEngine(
                base_url=base,
                api_key=key,
                model=model,
                language=language,
                prompt=prompt,
            ),
            model,
        )

    def _set_running(self, message: str | None = None) -> None:
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(self.worker is not None)
        if message:
            self.statusBar().showMessage(message)

    def _set_idle(self, message: str | None = None) -> None:
        running = self._worker_is_running()
        busy = self.state_machine.state in (
            ListeningState.DOWNLOADING,
            ListeningState.LOADING,
            ListeningState.OPENING_DEVICE,
            ListeningState.STOPPING,
        )
        self.start_button.setEnabled(not running and not busy)
        self.stop_button.setEnabled(False)
        if message:
            self.statusBar().showMessage(message)

    def start_listening(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self._error_dialog_messages.clear()
        self._error_dialog_due = False
        self._cpu_fallback_due = False
        self._ignore_worker_state = False
        specs = parse_keyword_specs(self.keyword_input.toPlainText())
        keywords = keyword_texts(specs)
        if not keywords:
            self.statusBar().showMessage("Enter at least one keyword first")
            return
        self.runtime.configure(specs, threshold=self.threshold_value())
        self.matcher = self.runtime.matcher
        self._match_context = ""
        mic = self.mic_checkbox.isChecked()
        self._capture_source = "mic" if mic else "loopback"
        capture_device = self._device_for_start(mic)
        language = self.language_input.text().strip() or "vi"
        mode = self.engine_mode_combo.currentData() or "local"
        chunk_seconds = (
            self.chunk_seconds(api_mode=True)
            if mode == "api"
            else self.chunk_seconds()
        )
        # Keep at least one whole chunk in flight plus the -3 s/+3 s clip.
        self._evidence_history_seconds = 2.0 * chunk_seconds + 8.0
        if self._evidence_recorder is not None:
            self._evidence_recorder.ensure_history_seconds(
                self._evidence_history_seconds
            )
        model, compute_device, compute = self._startup_selection()
        self._active_model = str(model)
        self._active_device = str(compute_device)
        self._active_compute = str(compute)
        selection = self._auto_selection if self.auto_select_checkbox.isChecked() else None

        try:
            if mode == "api":
                engine, display_model = self._build_api_engine(language, keywords)
                prepare = None
            elif self._using_custom_factory:
                engine = self._transcriber_factory(str(model), str(compute), language)
                prepare = getattr(engine, "load", None)
                display_model = str(model)
            else:
                location = models.resolve_model(model)
                if not location.installed:
                    raise ValueError(
                        f"Model '{location.name}' is not installed locally. "
                        "Click 'Install model (offline)' in Settings or run: "
                        f"python3 -m audio_whisper.models install {location.name}"
                    )
                engine = LocalEngine(
                    model,
                    device=compute_device,
                    compute_type=compute,
                    language=language,
                    keywords=keywords,
                    fallback_chain=(
                        selection.fallback_chain if selection is not None else ()
                    ),
                    device_index=self.device_index_spin.value(),
                    word_timestamps=True,
                )
                prepare = engine.load
                display_model = model
        except Exception as exc:
            self._on_error(str(exc))
            return

        resolved_device = capture_device
        self.engine = engine
        self._active_model = display_model

        def capture_factory() -> CaptureStream:
            return self._make_capture(resolved_device, mic)

        self.stats.start_session()
        self.state_machine.begin_loading(display_model)
        self.rtf_label.setText("RTF: measuring…")
        self.worker = self.worker_class(
            engine,
            capture_factory,
            chunk_seconds=chunk_seconds,
            parent=self,
            model_name=display_model,
            prepare=prepare,
        )
        self.worker.save_raw_audio = bool(
            self.save_raw_audio_checkbox.isChecked()
            and self._raw_recorder is not None
        )
        self.worker.transcribe_params = self._transcribe_params(language)
        self.worker.language = language
        self.worker.no_speech_threshold = float(self.no_speech_spin.value())
        self.worker.log_prob_threshold = float(self.log_prob_spin.value())
        self.worker.api_mode = mode == "api"
        self.worker.api_parallel_value = self.api_parallel()
        self._configure_worker(self.worker)
        self.worker.transcript_ready.connect(self._append_transcript)
        self.worker.chunk_ready.connect(self._on_chunk_ready)
        self.worker.tentative_ready.connect(self._on_tentative)
        self.worker.timing_ready.connect(self._on_chunk_timing)
        self.worker.raw_entry.connect(self.append_raw_entry)
        self.worker.raw_chunk.connect(self._on_raw_chunk)
        self.worker.behind_changed.connect(self.set_behind)
        self.worker.error.connect(self._on_error)
        self.worker.status_changed.connect(self.statusBar().showMessage)
        self.worker.state_changed.connect(self._on_worker_state)
        self.worker.rtf_changed.connect(self._on_rtf)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()
        self._start_engine_usage_timer()
        self._set_running("Starting capture…")

    def stop_listening(self) -> None:
        if self.worker is not None:
            self.worker.stop()
        self._stop_engine_usage_timer()
        self.alerter.stop()
        self.state_machine.stop()
        self.statusBar().showMessage("Stopping…")
        self.stop_button.setEnabled(False)

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.engine = None
        if self._evidence_recorder is not None:
            self._evidence_recorder.flush_all()
        self._stop_engine_usage_timer()
        if self.state_machine.state is not ListeningState.IDLE:
            self.state_machine.stop()
        self._set_idle()

    def _on_error(self, message: str) -> None:
        text = str(message)
        self._error_dialog_due = False
        self._cpu_fallback_due = False
        is_chunk_error = text.startswith("Chunk ")
        permanent = is_permanent_worker_error(text)
        if is_chunk_error and not permanent:
            # A transient chunk failure keeps the worker and UI listening:
            # non-blocking status bar + transcript line, never a modal dialog.
            self.statusBar().showMessage(text)
            self.transcript_view.appendPlainText(f"[ERROR] {text}")
            self._sync_listening_buttons()
            return
        if text in self._error_dialog_messages:
            return
        self._error_dialog_messages.add(text)
        self._error_dialog_due = True
        self._ignore_worker_state = True
        self._stop_engine_usage_timer()
        if self.worker is not None:
            try:
                self.worker.stop()
            except Exception:
                pass
        self.state_machine.fail(text)
        self.statusBar().showMessage(text)
        self.transcript_view.appendPlainText(f"[ERROR] {text}")
        self._set_idle()
        if is_gpu_library_error(text) and not self._cpu_fallback_offered:
            self._cpu_fallback_offered = True
            self._cpu_fallback_due = True

    # -------------------------------------------------------------- results
    def _on_chunk_ready(self, payload) -> None:
        chunk, display_text, match_text = payload
        if display_text:
            self._append_transcript(display_text)
        source = getattr(self, "_capture_source", "loopback") or "loopback"
        if source not in ("loopback", "mic"):
            source = "loopback"
        self.feed_transcript(match_text, chunk=chunk, source=source)

    def _on_chunk_timing(self, timing: ChunkTiming) -> None:
        self._last_timing = timing
        self.timing_label.setText(
            "Per-chunk latency: " + timing.format()
        )

    def set_chunk_timing(self, timing: ChunkTiming) -> None:
        """Public alias used by tests and worker signal wiring."""
        self._on_chunk_timing(timing)

    def feed_transcript(
        self,
        text: str,
        chunk=None,
        *,
        source: str | None = None,
        timestamp: float | None = None,
    ) -> list:
        """Display a transcript and process matches through the single runtime.

        The Mission E runtime owns the shared KeywordMatcher/Cascade,
        calibration thresholds, per-name feedback thresholds, approved aliases
        and the two-stream de-duplicator.  Every detection returned by
        ``runtime.score_transcript`` carries its ``loopback`` / ``mic`` label;
        only new counted detections ring the bell / go to Discord / increment
        statistics.  ``bỏ qua`` rows stay visible in the matches table.
        """
        clean = str(text).strip()
        if not clean:
            return []
        if chunk is None:
            self._append_transcript(clean)
        source_label = source or getattr(self, "_capture_source", "loopback") or "loopback"
        if source_label not in ("loopback", "mic"):
            source_label = "loopback"
        specs = parse_keyword_specs(self.keyword_input.toPlainText())
        possible_threshold = float(self.verify_possible_spin.value())
        confirm_threshold = float(self.verify_confirm_spin.value())
        candidate_floor = min(
            possible_threshold, float(self.verify_grey_low_spin.value())
        )
        self.runtime.configure(
            specs,
            threshold=self.threshold_value(),
            confirm_threshold=confirm_threshold,
            possible_threshold=possible_threshold,
            grey_low=possible_threshold,
            grey_high=confirm_threshold,
            candidate_floor=candidate_floor,
        )
        self.matcher = self.runtime.matcher
        context = self._match_context
        search_text = (context + " " + clean).strip() if context else clean
        context_len = len(context) + 1 if context else 0
        verify_callback = None
        if chunk is not None:
            def verify_callback(match, decision):  # noqa: ANN001 - runtime callback
                return self._verify_grey_match(chunk, match, decision)

        def evidence_resolver(match, shown_text, span_start, span_end, keyword):  # noqa: ANN001
            return self._save_match_evidence(
                chunk, shown_text, span_start, span_end, keyword
            )

        call_started = time.monotonic()
        audio_end_ref = 0.0
        if chunk is not None:
            captured = float(getattr(chunk, "captured_at", 0.0) or 0.0)
            if captured > 0 and 0.0 <= time.monotonic() - captured < 3600.0:
                audio_end_ref = captured
        detections = self.runtime.score_transcript(
            search_text,
            source_label,
            timestamp=timestamp,
            chunk=chunk,
            sample_rate=(
                int(getattr(chunk, "sample_rate", 16000))
                if chunk is not None
                else 16000
            ),
            display_text=clean,
            skip_before=context_len,
            verify_callback=verify_callback,
            count_possible=self.send_possible_enabled(),
            evidence_resolver=evidence_resolver,
            session=self.stats.session,
        )
        for detection in detections:
            stats_detection = detection.stats_detection
            if not detection.is_new:
                if stats_detection is not None:
                    self._update_match_row_source(
                        detection.stream_detection, stats_detection
                    )
                continue
            if stats_detection is None:
                stats_detection = self.stats.preview(
                    detection.keyword,
                    detection.similarity,
                    clean,
                    matched_text=detection.matched_text,
                    level=detection.level,
                    sources={"local": detection.similarity},
                    source=detection.source,
                )
            if detection.counted:
                evidence_path = stats_detection.evidence_path
                dispatch_now = time.monotonic()
                dispatch_latency = float(
                    getattr(detection, "end_to_end_latency_s", 0.0) or 0.0
                )
                if audio_end_ref > 0:
                    dispatch_latency = max(
                        dispatch_latency, max(0.0, dispatch_now - audio_end_ref)
                    )
                else:
                    dispatch_latency = max(
                        dispatch_latency, max(0.0, dispatch_now - call_started)
                    )
                updated = self.stats.update_detection(
                    stats_detection,
                    end_to_end_latency_s=round(dispatch_latency, 6),
                )
                detection.stats_detection = updated
                stats_detection = updated
                self.alerter.alert_async(
                    detection.keyword, clean, detection.similarity
                )
                attach_wav = bool(self.discord_attach_wav_checkbox.isChecked())
                wav_path = (
                    str(evidence_path) if evidence_path and attach_wav else ""
                )
                if self.discord_notifier is not None:
                    try:
                        from .discord_notify import DiscordMatch

                        self.discord_notifier.enqueue(
                            DiscordMatch(
                                keyword=detection.keyword,
                                sentence=clean,
                                sources=dict(stats_detection.sources),
                                level=detection.level,
                                wav_path=wav_path,
                            )
                        )
                    except Exception as exc:
                        logger.warning("Discord enqueue failed: %s", exc)
            self._add_match_row(stats_detection, runtime_detection=detection)
        words = search_text.split()
        self._match_context = " ".join(words[-12:]) if words else ""
        self._update_summary()
        self._refresh_charts()
        return detections

    def _on_tentative(self, text: str) -> None:
        """Show the un-agreed streaming tail; it is matched but never counted."""
        clean = str(text).strip()
        if not clean:
            return
        self.runtime.configure(
            parse_keyword_specs(self.keyword_input.toPlainText()),
            threshold=self.threshold_value(),
        )
        self.matcher = self.runtime.matcher
        hits = list(
            dict.fromkeys(match.keyword for match in self.matcher.find_matches(clean))
        )
        suffix = f" — matches: {', '.join(hits)}" if hits else ""
        self.tentative_label.setText(
            "Tentative (streaming, never counted): " + clean[:200] + suffix
        )

    def _match_phrases(self, match) -> list[str]:
        phrases: list[str] = []

        def add(value) -> None:
            text = str(value or "").strip()
            if text and text not in phrases:
                phrases.append(text)

        add(match.keyword)
        spec = next(
            (item for item in self.matcher.specs if item.text == match.keyword),
            None,
        )
        if spec is not None:
            for alias in spec.aliases:
                add(alias)
        add(match.matched_alias)
        add(match.run_syllables)
        return phrases

    def _verify_grey_match(self, chunk, match, decision):
        """Ask the enabled third-party STT providers about one grey-zone hit."""
        config = self.verification_config()
        if not config.enabled or not config.consent:
            return None
        if not any(item.usable for item in config.providers.values()):
            return None
        phrases = self._match_phrases(match)
        if not phrases:
            return None
        length = max(1, len(match.text or ""))
        if match.start >= 0:
            fraction = ((match.start + match.end) / 2.0) / float(length)
        else:
            fraction = 0.5
        center = max(0.0, min(1.0, fraction)) * float(chunk.duration)
        try:
            verifier = verify_stt.ThirdPartyVerifier(
                config,
                quota_store=self._quota_store,
                http_post=self._verifier_http_post,
            )
            return verifier.verify(
                chunk.samples,
                sample_rate=chunk.sample_rate,
                local_score=float(decision.score),
                threshold=float(config.grey_high or self.verify_confirm_spin.value()),
                phrases=phrases,
                center_seconds=center,
            )
        except Exception as exc:  # never let verification break local alerts
            logger.warning(
                "third-party verification setup failed for %r: %s",
                match.keyword,
                exc,
            )
            return None

    def set_discord_webhooks(
        self,
        webhooks,
        *,
        send_possible: bool = False,
        post=None,
        start_worker: bool = True,
    ):
        from .discord_notify import DiscordNotifier

        if self.discord_notifier is not None:
            self.discord_notifier.close()
        self.discord_notifier = (
            DiscordNotifier(
                webhooks,
                send_possible=send_possible,
                post=post,
                start_worker=start_worker,
            )
            if webhooks
            else None
        )
        return self.discord_notifier

    def download_preset_model(self, key: str, *, fetch=None, converter=None, progress=None, cancel=None, destination=None):
        target = Path(destination) if destination is not None else models.models_root() / key
        return preset_models.install_preset_model(key, target, fetch=fetch, converter=converter, progress=progress, cancel=cancel)

    def _save_match_evidence(self, chunk, clean: str, span_start: int, span_end: int, keyword: str):
        if chunk is None:
            return None
        try:
            recorder = self._ensure_evidence_recorder()
            if recorder is None:
                return None
            length = max(1, len(clean))
            fraction = ((span_start + span_end) / 2.0) / float(length)
            sample_count = max(1, int(chunk.samples.size))
            # ``chunk.start_sample`` is an absolute buffer index, so the
            # requested clip is not relative to the (possibly trimmed) window.
            center = int(chunk.start_sample) + int(round(fraction * sample_count))
            # A match near the end of the newest chunk can map a few samples
            # past the buffered end (the transcript is slightly shorter than
            # the audio).  Slide the 6 s window back so it stays inside the
            # buffer instead of being queued forever for a chunk that already
            # ended; the window still contains the matched samples.
            pre = int(round(recorder.pre_seconds * recorder.sample_rate))
            post = int(round(recorder.post_seconds * recorder.sample_rate))
            if recorder.buffer_end_sample - recorder.buffer_start_sample >= pre + post:
                center = max(center, recorder.buffer_start_sample + pre)
                center = min(center, recorder.buffer_end_sample - post)
            return recorder.request_match(center, label=keyword, chunk_id=chunk.chunk_id)
        except Exception as exc:
            logger.exception(
                "Could not save evidence clip for keyword %r: %s", keyword, exc
            )
            self.statusBar().showMessage(
                f"Evidence clip failed for '{keyword}': {exc}"
            )
            return None

    def _ensure_evidence_recorder(self) -> EvidenceRecorder | None:
        if self._evidence_recorder is None:
            self._evidence_recorder = EvidenceRecorder(
                default_evidence_dir(),
                history_seconds=self._evidence_history_seconds or None,
            )
        return self._evidence_recorder

    def _on_raw_chunk(self, chunk) -> None:
        try:
            recorder = self._ensure_evidence_recorder()
            if recorder is not None:
                recorder.append_chunk(chunk)
            if self.save_raw_audio_checkbox.isChecked():
                self.write_raw_chunk(chunk)
        except Exception as exc:
            logger.exception("Evidence buffer failed: %s", exc)
            self.statusBar().showMessage(f"Evidence buffer error: {exc}")

    def _append_transcript(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.transcript_view.appendPlainText(f"[{stamp}] {text}")

    # ------------------------------------------------------- raw transcript
    def append_raw_entry(
        self, entry: RawTranscriptEntry | str, keywords: list[str] | None = None
    ) -> str:
        """Append one unfiltered model line; only keywords are highlighted."""
        text = entry.format() if hasattr(entry, "format") else str(entry)
        self._raw_lines.append(text)
        if keywords is None:
            keywords = keyword_texts(
                parse_keyword_specs(self.keyword_input.toPlainText())
            )
        self.raw_log_view.append(self._highlight_keywords(text, keywords))
        if self.auto_scroll_checkbox.isChecked():
            self.raw_log_view.moveCursor(
                self.raw_log_view.textCursor().MoveOperation.End
            )
            self.raw_log_view.ensureCursorVisible()
        return text

    @staticmethod
    def _highlight_keywords(text: str, keywords: list[str]) -> str:
        escaped = html.escape(text)
        for keyword in sorted(
            (item for item in keywords if item.strip()), key=len, reverse=True
        ):
            pattern = re.compile(re.escape(html.escape(keyword)), re.IGNORECASE)
            escaped = pattern.sub(
                lambda match: (
                    '<span style="background-color:#ffe08a;font-weight:bold">'
                    f"{match.group(0)}</span>"
                ),
                escaped,
            )
        return escaped

    def raw_log_text(self) -> str:
        return self.raw_log_view.toPlainText()

    def save_raw_log(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            chosen, _filter = QFileDialog.getSaveFileName(
                self,
                "Save raw transcript log",
                "audio-whisper-raw.log",
                "Log files (*.log *.txt);;All files (*)",
            )
            if not chosen:
                return None
            path = chosen
        target = Path(path)
        target.write_text("\n".join(self._raw_lines) + "\n", encoding="utf-8")
        self.statusBar().showMessage(f"Raw transcript saved to {target}")
        return target

    def set_behind(self, pending_seconds: float, pending_chunks: int) -> None:
        device = str(
            getattr(self, "_active_device", None)
            or self.compute_combo.currentData()
            or "cpu"
        )
        model = str(getattr(self, "_active_model", None) or self.current_model() or "")
        compute = str(
            getattr(self, "_active_compute", None)
            or self._compute_type_choice(device)
        )
        sources = 2 if self.mic_checkbox.isChecked() else 1
        message = format_behind(pending_seconds, pending_chunks)
        message += (
            f" — device={device}, model={model}, compute={compute}, "
            f"sources={sources}"
        )
        self.behind_label.setText(message)

    def _on_save_raw_audio_toggled(self, checked: bool) -> None:
        if not checked:
            self._raw_recorder = None
            self._raw_audio_dir = None
            self.raw_audio_label.setText("Raw audio off")
            self.open_raw_audio_button.setEnabled(False)
            return
        directory = self._raw_audio_dir or str(default_raw_audio_dir())
        self.set_raw_audio_directory(directory)

    def set_raw_audio_directory(self, directory: str | Path) -> None:
        self._raw_audio_dir = str(directory)
        self._raw_recorder = RawAudioRecorder(
            directory, sample_rate=TARGET_SAMPLE_RATE
        )
        self.raw_audio_label.setText(f"Raw audio: {self._raw_audio_dir}")
        self.open_raw_audio_button.setEnabled(True)

    def _open_raw_audio_folder(self) -> None:
        if not self._raw_audio_dir:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._raw_audio_dir)))

    def write_raw_chunk(self, chunk):
        if self._raw_recorder is None:
            return None
        return self._raw_recorder.write_chunk(chunk)

    def _selected_evidence_path(self) -> str | None:
        rows = self.matches_table.selectionModel()
        selected = rows.selectedRows() if rows is not None else []
        row = selected[0].row() if selected else self.matches_table.currentRow()
        return self._evidence_by_row.get(row) or None

    def _play_selected_evidence(self) -> None:
        path = self._selected_evidence_path()
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _open_evidence_folder(self) -> None:
        recorder = self._ensure_evidence_recorder()
        if recorder is not None:
            recorder.directory.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(recorder.directory)))

    def _apply_preset(self, name: str) -> None:
        preset = PRESETS.get(name)
        if not preset:
            self.preset_note_label.setText(PRESET_SOURCE)
            return
        self.no_speech_spin.setValue(float(preset["no_speech_threshold"]))
        self.vad_checkbox.setChecked(bool(preset["vad_filter"]))
        self.chunk_seconds_spin.setValue(int(preset["chunk_seconds"]))
        model_key = preset.get("model_key")
        if model_key:
            try:
                if name == preset_models.PRESET_ZOOM:
                    device_data = self.device_combo.currentData()
                    device = "cuda" if str(device_data or "").lower().startswith("cuda") else "cpu"
                    ram_mb = int(models.detect_device().ram_mb or 0)
                    card = preset_models.choose_model_for_preset(name, device=device, ram_mb=ram_mb)
                else:
                    card = preset_models.card_for(str(model_key))
                self._select_model(card.repo_id)
            except preset_models.PresetError:
                pass
        self.preset_note_label.setText(f"{preset['note']} Provisional / not verified live.")

    def chunk_seconds(self, api_mode: bool = False) -> float:
        spin = (
            self.api_chunk_seconds_spin if api_mode else self.chunk_seconds_spin
        )
        return float(spin.value())

    def api_parallel(self) -> int:
        return max(1, int(self.api_parallel_spin.value()))

    def _show_alias_review(self):
        dialog = AliasReviewDialog(self.runtime, self)
        self._alias_dialog = dialog
        dialog.show()
        return dialog

    def _on_row_feedback(self, row: int, correct: bool) -> None:
        if row < 0 or row >= len(self._match_row_meta):
            return
        meta = self._match_row_meta[row]
        keyword = str(meta.get("keyword", ""))
        if not keyword:
            return
        matched_text = str(meta.get("matched_text", ""))
        self.runtime.record_feedback(
            keyword,
            correct=bool(correct),
            level=str(meta.get("level", "")),
            score=float(meta.get("score", 0.0) or 0.0),
            matched_text=matched_text,
            source=str(meta.get("source", "")),
        )
        if correct and matched_text and normalize(matched_text) != normalize(keyword):
            self.runtime.propose_alias(
                keyword,
                matched_text,
                evidence=f"correct feedback on matched text {matched_text!r}",
            )
        self.matcher = self.runtime.matcher
        threshold = self.runtime.threshold_for(keyword)
        self.statusBar().showMessage(
            f"Feedback saved for '{keyword}' "
            f"({'Correct' if correct else 'Incorrect'}); per-name threshold "
            f"now {threshold:.2f}"
        )

    def _make_feedback_buttons(self, row: int, meta: dict[str, object]) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(2, 1, 2, 1)
        layout.setSpacing(3)
        correct_button = QPushButton("Correct")
        correct_button.setObjectName(f"correct_button_{row}")
        correct_button.setToolTip("Đúng — tăng/giảm ngưỡng theo tên này (lưu cục bộ)")
        incorrect_button = QPushButton("Incorrect")
        incorrect_button.setObjectName(f"incorrect_button_{row}")
        incorrect_button.setToolTip("Sai — nâng ngưỡng cho tên này (lưu cục bộ)")
        # Pin each button to its sizeHint width so "Correct" / "Incorrect" is
        # never elided inside the Feedback column.
        correct_button.setMinimumWidth(correct_button.sizeHint().width())
        incorrect_button.setMinimumWidth(incorrect_button.sizeHint().width())
        correct_button.clicked.connect(
            lambda _checked=False, r=row: self._on_row_feedback(r, True)
        )
        incorrect_button.clicked.connect(
            lambda _checked=False, r=row: self._on_row_feedback(r, False)
        )
        layout.addWidget(correct_button)
        layout.addWidget(incorrect_button)
        container.setProperty("keyword", meta.get("keyword", ""))
        return container

    @staticmethod
    def _match_display_fields(detection, runtime_detection=None):
        match_type = str(
            getattr(runtime_detection, "match_type", "")
            or getattr(detection, "match_type", "")
            or "full"
        ).strip().lower()
        run_syllables = str(
            getattr(runtime_detection, "run_syllables", "")
            or getattr(detection, "run_syllables", "")
            or ""
        )
        keyword = str(getattr(detection, "keyword", "") or "")
        total = max(1, len(keyword.split()))
        is_partial = match_type.startswith("partial")
        if is_partial:
            matched = len(run_syllables.split()) if run_syllables.strip() else total
            matched = max(1, min(total, matched))
            kind = f"partial {matched}/{total}"
        else:
            matched = total
            kind = f"full {matched}/{total}"
        return is_partial, kind, f"{matched}/{total}", matched, total

    @staticmethod
    def _format_similarity_text(similarity: float, *, is_partial: bool, matched: int, total: int) -> str:
        if is_partial:
            return f"partial {matched}/{total} ({float(similarity):.2f})"
        return f"{float(similarity) * 100:.1f}%"

    def _update_match_row_source(self, stream_detection, stats_detection) -> None:
        for row, meta in enumerate(self._match_row_meta):
            if meta.get("stream_detection") is not stream_detection:
                continue
            source_item = self.matches_table.item(row, 9)
            if source_item is not None:
                source_item.setText(str(getattr(stats_detection, "source", "")))
            similarity_item = self.matches_table.item(row, 2)
            similarity = float(getattr(stats_detection, "similarity", 0.0))
            if similarity_item is not None:
                similarity_item.setText(
                    self._format_similarity_text(
                        similarity,
                        is_partial=bool(meta.get("is_partial")),
                        matched=int(meta.get("matched_syllables", 0) or 0),
                        total=int(meta.get("total_syllables", 0) or 0),
                    )
                )
            meta["source"] = str(getattr(stats_detection, "source", ""))
            meta["similarity"] = similarity
            break

    def _add_match_row(self, detection, *, runtime_detection=None) -> None:  # noqa: ANN001 - Detection
        row = self.matches_table.rowCount()
        self.matches_table.insertRow(row)
        evidence_name = (
            Path(detection.evidence_path).name if detection.evidence_path else ""
        )
        source_label = getattr(detection, "source", "") or ""
        is_partial, kind_text, syllables_text, matched, total = (
            self._match_display_fields(detection, runtime_detection)
        )
        similarity_text = self._format_similarity_text(
            float(detection.similarity),
            is_partial=is_partial,
            matched=matched,
            total=total,
        )
        values = [
            detection.timestamp.split("T")[-1],
            detection.keyword,
            similarity_text,
            detection.text,
            detection.matched_text,
            evidence_name,
            detection.session,
            getattr(detection, "level", "") or "",
            ", ".join(f"{name}={score:.2f}" for name, score in getattr(detection, "sources", ())),
            source_label,
            "",
            kind_text,
            syllables_text,
        ]
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if column in (2, 11, 12):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if column == 4:
                item.setBackground(QColor("yellow"))
            if column == 10:
                continue
            self.matches_table.setItem(row, column, item)
        meta = {
            "keyword": str(detection.keyword),
            "matched_text": str(detection.matched_text),
            "level": str(getattr(detection, "level", "") or ""),
            "score": float(detection.similarity),
            "source": source_label,
            "similarity": float(detection.similarity),
            "stream_detection": getattr(runtime_detection, "stream_detection", None),
            "is_partial": is_partial,
            "match_type": kind_text,
            "matched_syllables": matched,
            "total_syllables": total,
        }
        self._match_row_meta.append(meta)
        self.matches_table.setCellWidget(
            row, 10, self._make_feedback_buttons(row, meta)
        )
        if detection.evidence_path:
            self._evidence_by_row[row] = detection.evidence_path
        # Re-measure every column after each append (column 3 keeps its
        # Stretch policy) so the Feedback buttons never get clipped when the
        # table grows.
        self.matches_table.resizeColumnsToContents()
        self.matches_table.scrollToBottom()

    def _update_summary(self) -> None:
        self.summary_label.setText(self.stats.summary())

    def clear_statistics(self) -> None:
        self.stats.clear()
        self.matches_table.setRowCount(0)
        self._match_row_meta.clear()
        self._evidence_by_row.clear()
        self._match_context = ""
        self.transcript_view.clear()
        self._update_summary()
        self._refresh_charts()

    # --------------------------------------------------------------- charts
    def _refresh_charts(self) -> None:
        if self.figure is None:
            # Optional matplotlib extra is not installed; the fallback label
            # already explains how to enable charts.
            return
        self.figure.clear()
        axes = self.figure.subplots(1, 3)
        overall_ax, session_ax, similarity_ax = axes

        overall = self.stats.overall_counts()
        self._bar_chart(overall_ax, overall, "Keyword frequency — overall")
        session = self.stats.session_counts()
        self._bar_chart(
            session_ax, session, f"Keyword frequency — {self.stats.session}"
        )

        values = self.stats.similarities()
        if values:
            x_values = list(range(1, len(values) + 1))
            similarity_ax.scatter(x_values, values, color="#2563eb", s=28, alpha=0.8)
            similarity_ax.set_ylim(0.0, 1.05)
            similarity_ax.axhline(
                self.threshold_value(),
                color="#dc2626",
                linestyle="--",
                linewidth=1,
                label=f"threshold {self.threshold_value():.0%}",
            )
            similarity_ax.legend(loc="lower right", fontsize=8)
        else:
            self._empty_chart(similarity_ax, "Similarity scores")
        similarity_ax.set_title("Similarity scores", fontsize=10)
        similarity_ax.set_xlabel("Detection")
        similarity_ax.set_ylabel("Similarity")
        similarity_ax.grid(True, alpha=0.25)

        self.charts_canvas.draw()

    @staticmethod
    def _bar_chart(axis, data: dict[str, int], title: str) -> None:  # noqa: ANN001
        axis.set_title(title, fontsize=10)
        axis.tick_params(axis="x", rotation=25, labelsize=8)
        axis.grid(True, axis="y", alpha=0.25)
        if not data:
            axis.text(
                0.5,
                0.5,
                "No detections yet",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="#6b7280",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            return
        keywords = list(data.keys())
        counts = list(data.values())
        axis.bar(keywords, counts, color="#0f766e")
        axis.set_ylabel("Detections")
        axis.yaxis.get_major_locator().set_params(integer=True)

    @staticmethod
    def _empty_chart(axis, title: str) -> None:  # noqa: ANN001
        axis.set_title(title, fontsize=10)
        axis.text(
            0.5,
            0.5,
            "No detections yet",
            ha="center",
            va="center",
            transform=axis.transAxes,
            color="#6b7280",
        )
        axis.set_xticks([])
        axis.set_yticks([])

    # ------------------------------------------------------------------- CSV
    def export_csv(
        self,
        path: str | Path | None = None,
        *,
        include_source: bool = False,
    ) -> Path | None:
        if path is None:
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Export detections to CSV",
                str(Path.home() / "audio-whisper-detections.csv"),
                "CSV files (*.csv)",
            )
            if not selected:
                return None
            path = selected
        destination = self.stats.export_csv(path, include_source=include_source)
        self.statusBar().showMessage(
            f"Exported {len(self.stats)} detections to {destination}"
        )
        return destination

    # ------------------------------------------------------------- utilities
    def save_screenshot(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pixmap = self.grab()
        if not pixmap.save(str(destination)):
            raise RuntimeError(f"Could not save screenshot to {destination}")
        return destination

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)
        if self.model_install_worker is not None:
            self.model_install_worker.cancel()
            self.model_install_worker.wait(3000)
        self.alerter.stop()
        try:
            self.runtime.close()
        except Exception:
            pass
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("audio-whisper")
    app.setOrganizationName("audio-whisper")
    window = MainWindow()
    window.show()
    return app.exec()


__all__ = ["ListeningWorker", "MainWindow", "main"]
