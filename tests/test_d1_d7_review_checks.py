"""Bound automated acceptance checks for the D1-D7 review fix plan.

Every test below exercises the real ``audio_whisper`` classes/modules or the
real packaging files on the Linux guest (offscreen Qt, blocked optional ``df``,
fake frozen directories and fake PyInstaller hook functions).  Windows/GPU-only
behaviour remains NOT_LIVE_VERIFIED; see ``docs/WINDOWS_MANUAL_CHECKLIST.md``.
The function names carry the criterion IDs so the controller can bind a check
covering them (the full map is in ``docs/ACCEPTANCE_TRACEABILITY.md``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import app as app_module
from audio_whisper import denoise, gpu_setup, gui
from audio_whisper.capture_pipeline import AudioChunk
from audio_whisper.state import ListeningState

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REQUIRED_CRITERIA = {
    "ac_global_suite_and_frozen",
    "ac_d1_worker_errors",
    "ac_d2_denoise_availability",
    "ac_d3_gpu_libs",
    "ac_d4_packaging",
    "ac_d5_partial_display",
    "ac_d6_lag_diagnosis",
    "ac_d7_posix_guard",
    "ac_review_traceability",
    "chk_global_1",
    "chk_global_2",
    "chk_global_3",
    "chk_global_4",
    "chk_D1_1",
    "chk_D1_2",
    "chk_D1_3",
    "chk_D1_4",
    "chk_D2_1",
    "chk_D2_2",
    "chk_D2_3",
    "chk_D2_4",
    "chk_D3_1",
    "chk_D3_2",
    "chk_D3_3",
    "chk_D3_4",
    "chk_D4_1",
    "chk_D4_2",
    "chk_D4_3",
    "chk_D4_4",
    "chk_D5_1",
    "chk_D5_2",
    "chk_D5_3",
    "chk_D5_4",
    "chk_D5_5",
    "chk_D6_1",
    "chk_D6_2",
    "chk_D6_3",
    "chk_D7_1",
}


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class SilentAlerter:
    muted = False

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        pass


from PyQt6.QtWidgets import QMessageBox as _RealQMessageBox  # noqa: E402


class RecordingMessageBox:
    warnings: list[str] = []
    questions: list[str] = []
    answer = _RealQMessageBox.StandardButton.Yes
    StandardButton = _RealQMessageBox.StandardButton

    @classmethod
    def reset(cls) -> None:
        cls.warnings = []
        cls.questions = []

    @classmethod
    def warning(cls, parent, title, text):
        cls.warnings.append(str(text))

    @classmethod
    def question(cls, parent, title, text, *args, **kwargs):
        cls.questions.append(str(text))
        return cls.answer


def _chunk(index: int = 0, samples: np.ndarray | None = None) -> AudioChunk:
    if samples is None:
        samples = np.zeros(1600, dtype=np.float32)
    return AudioChunk(index, 0, samples.size, samples, 16000)


def _make_window(qapp, monkeypatch, tmp_path, *, window_cls=gui.MainWindow, config=None):
    config_path = tmp_path / "config.json"
    if config is not None:
        config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(config_path))
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "quota.json")
    return window_cls(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )


def _set_listening(window, qapp) -> None:
    window.state_machine.begin_loading("small")
    window.state_machine.device_opened()
    window.state_machine.first_chunk()
    qapp.processEvents()


class FakeActiveWorker:
    def __init__(self) -> None:
        self.running = True
        self.stop_calls = 0
        self.wait_calls = 0

    def isRunning(self) -> bool:  # noqa: N802 - Qt API
        return self.running

    def stop(self) -> None:
        self.stop_calls += 1

    def wait(self, timeout: int | None = None) -> bool:
        self.wait_calls += 1
        self.running = False
        return True

    def disconnect(self) -> None:
        pass


class RaisingTranscriber:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls = 0

    def transcribe(self, samples, params=None):
        self.calls += 1
        raise self.exc


def _block_df(monkeypatch) -> None:
    denoise.reset_availability_cache()
    monkeypatch.setitem(sys.modules, "df", None)
    monkeypatch.setattr(denoise, "_DF_AVAILABLE", None)


def _patch_find_spec_none(monkeypatch) -> None:
    def missing(name, *args, **kwargs):
        if name == "nvidia":
            return None
        raise ImportError(name)

    monkeypatch.setattr(gpu_setup.importlib.util, "find_spec", missing)


class _SpecEvents:
    def __init__(self) -> None:
        self.dynamic: list[tuple[str, dict]] = []
        self.data: list[tuple[str, dict]] = []
        self.analysis: list[dict] = []
        self.exe: list[dict] = []
        self.collect: list[dict] = []


def _run_spec(spec_path: Path, monkeypatch, *, gpu: str, console: str) -> _SpecEvents:
    """Execute a real PyInstaller spec with stub PyInstaller hook functions.

    The stub only records calls; the spec's own environment switches and
    conditional logic are the real code under test (PyInstaller is not needed
    for unit checks on the Linux guest).
    """
    monkeypatch.setenv("AUDIO_WHISPER_GPU", gpu)
    monkeypatch.setenv("AUDIO_WHISPER_CONSOLE", console)
    events = _SpecEvents()

    hooks = types.ModuleType("PyInstaller.utils.hooks")

    def collect_data_files(package, *args, **kwargs):
        events.data.append((str(package), dict(kwargs)))
        return []

    def collect_dynamic_libs(package, *args, **kwargs):
        events.dynamic.append((str(package), dict(kwargs)))
        return []

    hooks.collect_data_files = collect_data_files
    hooks.collect_dynamic_libs = collect_dynamic_libs
    utils = types.ModuleType("PyInstaller.utils")
    utils.__path__ = []
    utils.hooks = hooks
    pyinstaller = types.ModuleType("PyInstaller")
    pyinstaller.__path__ = []
    pyinstaller.utils = utils
    monkeypatch.setitem(sys.modules, "PyInstaller", pyinstaller)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", utils)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)

    def analysis(*args, **kwargs):
        events.analysis.append(dict(kwargs))
        return types.SimpleNamespace(
            pure=object(), scripts=[], binaries=[], datas=[]
        )

    def pyz(*args, **kwargs):
        return object()

    def exe(*args, **kwargs):
        events.exe.append(dict(kwargs))
        return object()

    def collect(*args, **kwargs):
        events.collect.append(dict(kwargs))
        return object()

    runpy.run_path(
        str(spec_path),
        init_globals={
            "SPECPATH": str(spec_path.parent),
            "Analysis": analysis,
            "PYZ": pyz,
            "EXE": exe,
            "COLLECT": collect,
        },
        run_name="audio_whisper_review_spec",
    )
    return events


# --------------------------------------------------------------------- D1


def test_chk_D1_1_permanent_error_stops_worker_and_reports_once(
    qapp, monkeypatch, tmp_path
):
    for exc in (
        ImportError("No module named 'missing_lib'"),
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"),
    ):
        transcriber = RaisingTranscriber(exc)
        worker = gui.ListeningWorker(transcriber, lambda: None)
        errors: list[str] = []
        worker.error.connect(errors.append)
        assert worker._infer_chunk(_chunk(1)) is None
        assert worker._stop is True, f"permanent error must stop worker: {exc!r}"
        assert len(errors) == 1
        assert worker._infer_chunk(_chunk(2)) is None
        assert len(errors) == 1
        assert transcriber.calls == 1

    RecordingMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", RecordingMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        message = "Chunk 7 failed: ModuleNotFoundError: No module named 'missing_lib'"
        window._on_error(message)
        qapp.processEvents()
        assert fake.stop_calls >= 1
        assert window.state_machine.state is ListeningState.IDLE
        assert len(RecordingMessageBox.warnings) == 1
        assert not window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        window._on_error(message)
        qapp.processEvents()
        assert len(RecordingMessageBox.warnings) == 1
        fake.running = False
        window._on_worker_finished()
        qapp.processEvents()
        assert window.worker is None
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
    finally:
        window.close()
        qapp.processEvents()


def test_chk_D1_2_transient_error_keeps_listening_non_blocking(
    qapp, monkeypatch, tmp_path
):
    transcriber = RaisingTranscriber(RuntimeError("temporary network timeout"))
    worker = gui.ListeningWorker(transcriber, lambda: None)
    errors: list[str] = []
    worker.error.connect(errors.append)
    assert worker._infer_chunk(_chunk(1)) is None
    assert worker._stop is False
    assert len(errors) == 1 and "temporary network timeout" in errors[0]
    assert worker._infer_chunk(_chunk(2)) is None
    assert len(errors) == 2
    assert transcriber.calls == 2

    RecordingMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", RecordingMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        message = "Chunk 3 failed: temporary network timeout"
        window._on_error(message)
        qapp.processEvents()
        assert window.state_machine.state is ListeningState.LISTENING
        assert not window.start_button.isEnabled()
        assert window.stop_button.isEnabled()
        assert message in window.statusBar().currentMessage()
        assert f"[ERROR] {message}" in window.transcript_view.toPlainText()
        assert RecordingMessageBox.warnings == []
        for _ in range(4):
            window._on_error(message)
            qapp.processEvents()
        assert RecordingMessageBox.warnings == []
        assert window.state_machine.state is ListeningState.LISTENING
        assert window.stop_button.isEnabled()
        assert not window.start_button.isEnabled()
        assert fake.stop_calls == 0
    finally:
        window.close()
        qapp.processEvents()


def test_chk_D1_3_start_stop_match_real_worker_no_second_session(
    qapp, monkeypatch, tmp_path
):
    RecordingMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", RecordingMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    window.keyword_input.setPlainText("xin chào")
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        window.start_listening()
        qapp.processEvents()
        assert window.worker is fake, "must not start a second session while worker runs"
        assert not window.start_button.isEnabled()
        assert window.stop_button.isEnabled()
        window._on_error("Chunk 1 failed: temporary timeout")
        qapp.processEvents()
        assert window.worker is fake
        assert not window.start_button.isEnabled()
        assert window.stop_button.isEnabled()
        assert fake.stop_calls == 0
        window.stop_button.click()
        qapp.processEvents()
        assert window.worker is None
        assert fake.stop_calls >= 1
        assert fake.wait_calls >= 1
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()
        window._on_worker_state("LISTENING")
        qapp.processEvents()
        assert not window.stop_button.isEnabled()
        assert window.start_button.isEnabled()
    finally:
        if window.worker is not None:
            window.stop_listening()
        window.close()
        qapp.processEvents()


# --------------------------------------------------------------------- D2


def test_chk_D2_1_startup_probes_df_and_disables_control_with_hint(
    qapp, monkeypatch, tmp_path
):
    denoise.reset_availability_cache()
    monkeypatch.setattr(denoise, "_DF_AVAILABLE", None)
    monkeypatch.setitem(sys.modules, "df", types.ModuleType("df"))
    window_ok = None
    window_blocked = None
    try:
        assert denoise.denoise_available() is True
        window_ok = _make_window(qapp, monkeypatch, tmp_path)
        assert window_ok.denoise_checkbox.isEnabled() is True
        window_ok.close()
        qapp.processEvents()

        monkeypatch.setitem(sys.modules, "df", None)
        monkeypatch.setattr(denoise, "_DF_AVAILABLE", None)
        assert denoise.denoise_available() is False
        window_blocked = _make_window(qapp, monkeypatch, tmp_path)
        assert window_blocked.denoise_checkbox.isEnabled() is False
        assert window_blocked.denoise_checkbox.isChecked() is False
        hint = (
            window_blocked.denoise_checkbox.toolTip()
            + "\n"
            + window_blocked.denoise_status_label.text()
        ).lower()
        assert "pip install deepfilternet" in hint
        assert "torch" in hint
        assert "not installed" in hint or "unavailable" in hint
        assert "not bundled" in hint or "optional" in hint
    finally:
        for window in (window_ok, window_blocked):
            if window is not None:
                window.close()
        qapp.processEvents()
        denoise.reset_availability_cache()


def test_chk_D2_2_chunks_never_reach_denoiser_without_df(monkeypatch):
    _block_df(monkeypatch)
    calls: list[str] = []

    class BoomDenoiser:
        def __init__(self, *args, **kwargs):
            calls.append("constructed")
            raise AssertionError("denoiser must not be constructed without df")

    monkeypatch.setattr(denoise, "DeepFilterNetDenoiser", BoomDenoiser)
    data = np.full(1600, 0.25, dtype=np.float32)
    out = denoise.apply_denoise(data, enabled=True)
    assert np.array_equal(out, data)
    assert calls == []

    def fail_load(*args, **kwargs):
        calls.append("load")
        raise AssertionError("load_denoiser must not be called without df")

    def fail_apply(*args, **kwargs):
        calls.append("apply")
        raise AssertionError("apply_denoise must not be called without df")

    monkeypatch.setattr(denoise, "load_denoiser", fail_load)
    monkeypatch.setattr(denoise, "apply_denoise", fail_apply)

    class RecordingTranscriber:
        def __init__(self) -> None:
            self.samples: list[np.ndarray] = []

        def transcribe(self, samples, params=None):
            self.samples.append(np.asarray(samples, dtype=np.float32).copy())
            return []

    transcriber = RecordingTranscriber()
    worker = gui.ListeningWorker(transcriber, lambda: None)
    worker.denoise_enabled = True
    statuses: list[str] = []
    worker.status_changed.connect(statuses.append)
    errors: list[str] = []
    worker.error.connect(errors.append)
    assert worker._infer_chunk(_chunk(0, data)) == []
    assert calls == []
    assert errors == []
    assert worker.denoise_enabled is False
    assert len(transcriber.samples) == 1
    assert np.array_equal(transcriber.samples[0], data)
    reports = [
        s for s in statuses
        if "denoise" in s.lower() and "pip install deepfilternet" in s.lower()
    ]
    assert len(reports) == 1
    assert worker._infer_chunk(_chunk(1, data)) == []
    assert calls == []
    assert len(transcriber.samples) == 2
    reports = [
        s for s in statuses
        if "denoise" in s.lower() and "pip install deepfilternet" in s.lower()
    ]
    assert len(reports) == 1


def test_chk_D2_3_saved_denoise_on_auto_disabled_reported_once(
    qapp, monkeypatch, tmp_path
):
    _block_df(monkeypatch)
    window = _make_window(
        qapp, monkeypatch, tmp_path, config={"denoise": True}
    )
    try:
        assert window.denoise_checkbox.isChecked() is False
        assert window.denoise_checkbox.isEnabled() is False
        status = window.statusBar().currentMessage().lower()
        assert "denoise" in status
        assert "pip install deepfilternet" in status
        assert "saved setting" in status
        assert "off" in status or "not installed" in status or "unavailable" in status
        assert window._denoise_unavailable_reported is True
        shown: list[str] = []
        window.statusBar().showMessage = lambda message, *a: shown.append(str(message))
        window._apply_saved_config({"denoise": True})
        window._apply_saved_config({"denoise": True})
        assert [m for m in shown if "denoise" in m.lower()] == []
        label = (
            window.denoise_status_label.text()
            + " "
            + window.denoise_checkbox.toolTip()
        ).lower()
        assert "pip install deepfilternet" in label
        assert "not installed" in label or "unavailable" in label
    finally:
        window.close()
        qapp.processEvents()
        denoise.reset_availability_cache()


# --------------------------------------------------------------------- D3


def test_chk_D3_1_spec_and_ps1_optional_gpu_build_behavior(monkeypatch):
    for spec_path in (
        ROOT / "packaging" / "standalone" / "audio-whisper.spec",
        ROOT / "packaging" / "windows" / "audio-whisper.spec",
    ):
        off = _run_spec(spec_path, monkeypatch, gpu="0", console="0")
        assert not any(pkg.startswith("nvidia.") for pkg, _kw in off.dynamic), spec_path
        on = _run_spec(spec_path, monkeypatch, gpu="1", console="0")
        calls = {(pkg, kw.get("destdir")) for pkg, kw in on.dynamic}
        for package in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
            assert (package, ".") in calls, (spec_path, calls)

    ps1 = (
        ROOT / "packaging" / "standalone" / "build_windows.ps1"
    ).read_text(encoding="utf-8")
    assert re.search(r"param\s*\([^)]*\[switch\]\s*\$Gpu", ps1, re.S)
    assert re.search(
        r"\$UseGpu\s*=\s*\$Gpu\s*-or\s*\(\$env:AUDIO_WHISPER_GPU", ps1
    )
    assert 'AUDIO_WHISPER_GPU = "1"' in ps1
    gpu_blocks = re.findall(
        r"if\s*\(\s*\$UseGpu\s*\)\s*\{(.*?)\}\s*else\s*\{(.*?)\}", ps1, re.S
    )
    install_blocks = [
        (yes, no) for yes, no in gpu_blocks if "requirements-gpu.txt" in yes
    ]
    assert install_blocks, "GPU branch must install requirements-gpu.txt"
    yes_block, no_block = install_blocks[0]
    assert "pip install" in yes_block
    assert "requirements-gpu.txt" not in no_block


def test_chk_D3_3_missing_dll_error_lists_searched_dirs_and_remedy(
    tmp_path, monkeypatch
):
    meipass = tmp_path / "meipass"
    exe_dir = tmp_path / "app"
    internal = exe_dir / "_internal"
    for path in (meipass, internal):
        path.mkdir(parents=True)
    monkeypatch.setattr(gpu_setup.sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpu_setup.sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(
        gpu_setup.sys, "executable", str(exe_dir / "audio-whisper.exe")
    )
    _patch_find_spec_none(monkeypatch)

    report = gpu_setup.discover_nvidia_libs("win32")
    assert report.ok is False
    assert report.missing
    for directory in (meipass, exe_dir, internal):
        assert str(directory) in report.message
    assert "requirements-gpu.txt" in report.message
    assert "build_windows.ps1" in report.message or "AUDIO_WHISPER_GPU" in report.message
    assert "CPU" in report.message

    message = gpu_setup.describe_error(
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded"),
        platform="win32",
    )
    assert "cublas64_12.dll" in message
    for directory in (meipass, exe_dir, internal):
        assert str(directory) in message
    assert "requirements-gpu.txt" in message
    assert "CPU" in message


def test_chk_D3_4_gui_offers_cpu_fallback_once_no_chunk_repeat(
    qapp, monkeypatch, tmp_path
):
    RecordingMessageBox.reset()
    monkeypatch.setattr(app_module, "QMessageBox", RecordingMessageBox)
    window = _make_window(qapp, monkeypatch, tmp_path, window_cls=app_module.MainWindow)
    fake = FakeActiveWorker()
    window.worker = fake
    window.auto_select_checkbox.setChecked(False)
    window.compute_combo.setCurrentIndex(window.compute_combo.findData("cuda"))
    window.compute_type_combo.setCurrentIndex(
        window.compute_type_combo.findData("int8_float16")
    )
    _set_listening(window, qapp)
    window._set_running("Listening…")
    try:
        message = (
            "Chunk 1 failed: Library cublas64_12.dll is not found or cannot be loaded"
        )
        window._on_error(message)
        qapp.processEvents()
        assert fake.stop_calls >= 1
        assert len(RecordingMessageBox.warnings) == 1
        assert len(RecordingMessageBox.questions) == 1
        assert "Switch to CPU" in RecordingMessageBox.questions[0]
        assert window.compute_combo.currentData() == "cpu"
        assert window.compute_type_combo.currentData() == "int8"
        assert window.state_machine.state is ListeningState.IDLE
        assert window.transcript_view.toPlainText().count(f"[ERROR] {message}") == 1
        for _ in range(3):
            window._on_error(message)
            qapp.processEvents()
        assert len(RecordingMessageBox.warnings) == 1
        assert len(RecordingMessageBox.questions) == 1
        checklist = (
            ROOT / "docs" / "WINDOWS_MANUAL_CHECKLIST.md"
        ).read_text(encoding="utf-8")
        assert "GPU / CUDA load" in checklist
        assert "NOT_LIVE_VERIFIED" in checklist
    finally:
        window.close()
        qapp.processEvents()


# --------------------------------------------------------------------- D4


def test_chk_D4_3_console_option_specs_and_script(monkeypatch):
    for spec_path in (
        ROOT / "packaging" / "standalone" / "audio-whisper.spec",
        ROOT / "packaging" / "windows" / "audio-whisper.spec",
    ):
        on = _run_spec(spec_path, monkeypatch, gpu="0", console="1")
        off = _run_spec(spec_path, monkeypatch, gpu="0", console="0")
        assert on.exe and on.exe[0].get("console") is True, spec_path
        assert off.exe and off.exe[0].get("console") is False, spec_path
    ps1 = (
        ROOT / "packaging" / "standalone" / "build_windows.ps1"
    ).read_text(encoding="utf-8")
    assert re.search(r"\[switch\]\s*\$Console", ps1)
    assert re.search(
        r'if\s*\(\s*\$UseConsole\s*\)\s*\{\s*\$env:AUDIO_WHISPER_CONSOLE\s*=\s*"1"\s*\}',
        ps1,
    )


# --------------------------------------------------------------------- D5


def test_chk_D5_1_table_partial_kind_syllables_no_100(qapp, monkeypatch, tmp_path):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        window._save_match_evidence = lambda *args, **kwargs: None
        keyword = "vậy là lần cuối đi bên nhau"
        assert len(keyword.split()) == 7
        window.keyword_input.setPlainText(keyword + " | partial=2")
        window._match_context = ""
        matches = window.feed_transcript("bên nhau")
        assert matches
        table = window.matches_table
        assert table.rowCount() == 1
        headers = {
            table.horizontalHeaderItem(column).text().strip(): column
            for column in range(table.columnCount())
            if table.horizontalHeaderItem(column) is not None
        }
        assert {"Match kind", "Matched syllables", "Similarity"} <= set(headers)
        kind = table.item(0, headers["Match kind"]).text()
        syllables = table.item(0, headers["Matched syllables"]).text()
        similarity = table.item(0, headers["Similarity"]).text()
        assert kind == "partial 2/7"
        assert syllables == "2/7"
        assert "100" not in similarity
        assert "2/7" in similarity or "partial" in similarity.lower()
        row_text = " | ".join(
            table.item(0, column).text() if table.item(0, column) else ""
            for column in range(table.columnCount())
        )
        assert "100.0%" not in row_text

        window.keyword_input.setPlainText("đường phố")
        window._match_context = ""
        assert window.feed_transcript("đường phố")
        assert table.rowCount() == 2
        assert table.item(1, headers["Match kind"]).text() == "full 2/2"
        assert table.item(1, headers["Matched syllables"]).text() == "2/2"
    finally:
        window.close()
        qapp.processEvents()


def test_chk_D5_2_tooltip_partial_n_and_matcher_defaults_unchanged(
    qapp, monkeypatch, tmp_path
):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        tooltip = window.keyword_input.toolTip()
        assert "partial=N" in tooltip
        lowered = tooltip.lower()
        assert "adjacent syllables" in lowered or "âm tiết liền kề" in lowered
        assert "partial=0" in lowered
    finally:
        window.close()
        qapp.processEvents()
    from audio_whisper import matcher

    assert matcher.DEFAULT_THRESHOLD == pytest.approx(0.80)
    matcher_obj = matcher.KeywordMatcher(
        ["xin chào"], threshold=matcher.DEFAULT_THRESHOLD
    )
    matches = matcher_obj.find_matches("XIN CHAO")
    assert len(matches) == 1
    assert matches[0].similarity == pytest.approx(1.0)
    manifest = json.loads(
        (ROOT / "eval" / "mission_f" / "frozen_hashes.json").read_text(
            encoding="utf-8"
        )
    )
    expected = manifest["files"]["audio_whisper/matcher.py"]
    actual = hashlib.sha256((ROOT / "audio_whisper" / "matcher.py").read_bytes()).hexdigest()
    assert actual == expected


def test_chk_D5_4_offscreen_gui_partial_display(qapp, monkeypatch, tmp_path):
    from PyQt6.QtGui import QGuiApplication

    assert QGuiApplication.platformName().lower() == "offscreen"
    window = _make_window(qapp, monkeypatch, tmp_path)
    window.show()
    qapp.processEvents()
    try:
        window._save_match_evidence = lambda *args, **kwargs: None
        keyword = "vậy là lần cuối đi bên nhau"
        window.keyword_input.setPlainText(keyword + " | partial=2")
        window._match_context = ""
        assert window.feed_transcript("bên nhau")
        table = window.matches_table
        assert window.isVisible()
        assert table.isVisible()
        assert table.rowCount() == 1
        row_text = " | ".join(
            table.item(0, column).text() if table.item(0, column) else ""
            for column in range(table.columnCount())
        )
        assert "partial 2/7" in row_text
        assert "100.0%" not in row_text
    finally:
        window.close()
        qapp.processEvents()


# --------------------------------------------------------------------- D6


def test_chk_D6_3_behind_message_has_device_model_compute_sources(
    qapp, monkeypatch, tmp_path
):
    window = _make_window(qapp, monkeypatch, tmp_path)
    try:
        window.auto_select_checkbox.setChecked(False)
        window.compute_combo.setCurrentIndex(window.compute_combo.findData("cuda"))
        window.compute_type_combo.setCurrentIndex(
            window.compute_type_combo.findData("int8_float16")
        )
        index = window.model_combo.findData("small")
        if index >= 0:
            window.model_combo.setCurrentIndex(index)
        else:
            window.model_combo.setCurrentText("small")
        window.mic_checkbox.setChecked(True)
        window.set_behind(3.25, 2)
        text = window.behind_label.text()
        assert "running behind" in text.lower()
        assert "device=cuda" in text
        assert "model=" in text and "small" in text
        assert "compute=int8_float16" in text
        assert "sources=2" in text

        window.mic_checkbox.setChecked(False)
        window.compute_combo.setCurrentIndex(window.compute_combo.findData("cpu"))
        window.compute_type_combo.setCurrentIndex(
            window.compute_type_combo.findData("int8")
        )
        window.set_behind(0.5, 1)
        text2 = window.behind_label.text()
        assert "device=cpu" in text2
        assert "compute=int8" in text2
        assert "sources=1" in text2
    finally:
        window.close()
        qapp.processEvents()


# ----------------------------------------------------------------- global


def test_chk_global_1_offscreen_pytest_configuration():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'testpaths = ["tests"]' in pyproject
    conftest = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "QT_QPA_PLATFORM" in conftest and "offscreen" in conftest


def test_chk_global_2_matcher_and_frozen_hashes_gate():
    manifest = json.loads(
        (ROOT / "eval" / "mission_f" / "frozen_hashes.json").read_text(
            encoding="utf-8"
        )
    )
    matcher_path = ROOT / "audio_whisper" / "matcher.py"
    actual = hashlib.sha256(matcher_path.read_bytes()).hexdigest()
    assert actual == manifest["files"]["audio_whisper/matcher.py"]
    from audio_whisper import matcher

    assert matcher.DEFAULT_THRESHOLD == pytest.approx(0.80)
    matcher_obj = matcher.KeywordMatcher(
        ["xin chào"], threshold=matcher.DEFAULT_THRESHOLD
    )
    matches = matcher_obj.find_matches("XIN CHAO")
    assert len(matches) == 1
    assert matches[0].similarity == pytest.approx(1.0)
    assert matcher_obj.find_matches("hoàn toàn khác biệt") == []


def test_chk_global_3_check_frozen_pass():
    result = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "mission_f" / "check_frozen.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["passed"] is True, payload
    assert payload["missing"] == []
    assert payload["extra"] == []
    assert payload["modified"] == []
    assert int(payload["files_checked"]) >= 39


def test_chk_global_4_mission_f_no_recall_fp_regression():
    results = json.loads(
        (ROOT / "eval" / "mission_f" / "results" / "baseline_and_final.json").read_text(
            encoding="utf-8"
        )
    )
    for split in ("dev", "heldout"):
        base = results["baseline"][split]
        final = results["final"][split]
        comparison = results["comparison"][split]
        assert final["fp"] <= base["fp"], (split, final["fp"], base["fp"])
        assert final["fp_per_hour"] <= base["fp_per_hour"], split
        assert final["recall"] >= base["recall"], (split, final["recall"], base["recall"])
        assert final["precision"] >= base["precision"], split
        assert comparison["meets_rule"] is True, split
        assert comparison["fp_per_hour_not_worse"] is True, split


# ----------------------------------------------------- ac_review_traceability


_TRACEABILITY_CITE_RE = re.compile(
    r"(?<![\w/.-])((?:audio_whisper|packaging|docs|tools|eval|tests|\.github|scripts)"
    r"/[A-Za-z0-9_./-]+\.(?:py|spec|ps1|md|yml|json|txt)):(\d+)(?:-(\d+))?"
)
_TRACEABILITY_TEST_RE = re.compile(r"(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z0-9_]+)")
_LIVE_CLAIM_RE = re.compile(r"\b(?:windows|gpu)\b[^\n]{0,60}\bverified\b", re.I)
_ALLOWED_CLAIM_MARKERS = (
    "not_live_verified",
    "not live verified",
    "not verified",
    "unverified",
    "do not claim",
    "don't claim",
    "never claim",
    "not claim",
    "chưa được kiểm chứng",
)
_CHECKLIST_REQUIRED_TOKENS = {
    "build exe": ["build_windows.ps1", "audio-whisper.exe", "--smoke-test"],
    "exe opens": ["Start the app window", "GUI opens"],
    "GPU load": [
        "GPU / CUDA load",
        "cublas64_12.dll",
        "requirements-gpu.txt",
        "NOT_LIVE_VERIFIED",
    ],
    "denoise lock": [
        "Denoise lock",
        "pip install deepfilternet",
        "disabled",
    ],
    "Stop after chunk error": [
        "Stop works after a chunk error",
        "Stop listening",
        "no modal dialog per chunk",
    ],
}


def _parse_traceability_rows(text: str) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        cid = cells[0].strip("` ")
        if not cid or cid == "Criterion" or set(cid) <= set("-: "):
            continue
        rows[cid] = cells
    return rows


def _traceability_row_problems(
    rows: dict[str, list[str]],
    root: Path = ROOT,
    criteria: set[str] = REQUIRED_CRITERIA,
) -> list[str]:
    problems: list[str] = []
    missing = sorted(criteria - set(rows))
    if missing:
        problems.append(f"criteria missing from traceability table: {missing}")
    for cid in sorted(criteria & set(rows)):
        row_text = " | ".join(rows[cid])
        srcs = _TRACEABILITY_CITE_RE.findall(row_text)
        nodes = _TRACEABILITY_TEST_RE.findall(row_text)
        if not srcs:
            problems.append(f"{cid}: no file:line implementation citation")
        if not nodes:
            problems.append(f"{cid}: no test node citation")
        for rel, start_s, end_s in srcs:
            path = root / rel
            if not path.is_file():
                problems.append(f"{cid}: cited file missing: {rel}")
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
            start = int(start_s)
            end = int(end_s) if end_s else start
            if not (1 <= start <= end <= len(lines)):
                problems.append(
                    f"{cid}: cited lines out of range: {rel}:{start_s}-{end_s} "
                    f"(file has {len(lines)})"
                )
        for rel, name in nodes:
            path = root / rel
            if not path.is_file():
                problems.append(f"{cid}: test file missing: {rel}")
                continue
            source = path.read_text(encoding="utf-8")
            if not (
                re.search(rf"^def\s+{re.escape(name)}\s*\(", source, re.M)
                or re.search(rf"^{re.escape(name)}\s*=", source, re.M)
            ):
                problems.append(f"{cid}: test node missing: {rel}::{name}")
    return problems


def _find_live_claim_hits(text: str) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if _LIVE_CLAIM_RE.search(line) and not any(
            marker in line.casefold() for marker in _ALLOWED_CLAIM_MARKERS
        ):
            hits.append((lineno, line.strip()))
    return hits


def _missing_checklist_tokens(checklist: str) -> list[str]:
    problems: list[str] = []
    lowered = checklist.casefold()
    if "NOT_LIVE_VERIFIED" not in checklist:
        problems.append("checklist missing NOT_LIVE_VERIFIED")
    if "```bat" not in checklist:
        problems.append("checklist missing ```bat cmd block")
    for label, tokens in _CHECKLIST_REQUIRED_TOKENS.items():
        for token in tokens:
            if token.casefold() not in lowered:
                problems.append(f"checklist missing {label} token: {token!r}")
    return problems


def _production_data_problems(root: Path = ROOT) -> list[str]:
    """Hard-coded test data or bundled model weights in production artifacts."""
    problems: list[str] = []
    test_keyword = "vậy là lần cuối đi bên nhau"
    for path in sorted((root / "audio_whisper").rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        if test_keyword in content:
            problems.append(f"hard-coded D5 test keyword in {path}")
        if "tests/assets" in content:
            problems.append(f"test asset path in {path}")
        if "sample_en.wav" in content:
            problems.append(f"test asset path in {path}")
    for pattern in ("*.bin", "*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.gguf"):
        for path in root.rglob(pattern):
            if "__pycache__" not in path.parts:
                problems.append(
                    f"model weight files must not be bundled: {path.relative_to(root)}"
                )
    for rel in (
        "packaging/standalone/audio-whisper.spec",
        "packaging/windows/audio-whisper.spec",
    ):
        spec_path = root / rel
        if not spec_path.is_file():
            continue
        spec_text = spec_path.read_text(encoding="utf-8")
        if "model.bin" in spec_text:
            problems.append(f"spec references model.bin: {rel}")
        if "models--" in spec_text:
            problems.append(f"spec references models--: {rel}")
    return problems


def test_ac_review_traceability_docs_checks_claims_checklist_no_hardcoded():
    doc = ROOT / "docs" / "ACCEPTANCE_TRACEABILITY.md"
    assert doc.is_file(), "docs/ACCEPTANCE_TRACEABILITY.md must exist"
    rows = _parse_traceability_rows(doc.read_text(encoding="utf-8"))
    problems = _traceability_row_problems(rows, ROOT)
    assert problems == [], "\n".join(problems)

    # No affirmative live-host verification claim anywhere in the source tree.
    this_file = Path(__file__).resolve()
    scanned = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache", ".git"} for part in path.parts):
            continue
        if path.resolve() == this_file:
            continue
        if path.suffix.lower() not in {
            ".md",
            ".py",
            ".ps1",
            ".spec",
            ".yml",
            ".yaml",
            ".html",
            ".txt",
        }:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        hits = _find_live_claim_hits(content)
        if hits:
            lineno, line = hits[0]
            raise AssertionError(
                "forbidden Windows/GPU verified claim at "
                f"{path.relative_to(ROOT)}:{lineno}: {line}"
            )
    assert scanned > 20

    checklist = (
        ROOT / "docs" / "WINDOWS_MANUAL_CHECKLIST.md"
    ).read_text(encoding="utf-8")
    checklist_problems = _missing_checklist_tokens(checklist)
    assert checklist_problems == [], "\n".join(checklist_problems)

    # No hard-coded test keyword/asset data in production; no bundled weights.
    data_problems = _production_data_problems(ROOT)
    assert data_problems == [], "\n".join(data_problems)
    build_ps1 = (
        ROOT / "packaging" / "standalone" / "build_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "model.bin" in build_ps1


def test_ac_review_traceability_mutation_self_check(tmp_path):
    """The traceability check must reject real breakage, not just pass by default."""
    doc_text = (ROOT / "docs" / "ACCEPTANCE_TRACEABILITY.md").read_text(
        encoding="utf-8"
    )
    rows = _parse_traceability_rows(doc_text)
    assert _traceability_row_problems(rows, ROOT) == []

    missing_row = {
        key: value for key, value in rows.items() if key != "ac_review_traceability"
    }
    assert any(
        "criteria missing from traceability table" in problem
        for problem in _traceability_row_problems(missing_row, ROOT)
    )

    bad_citation = {key: list(value) for key, value in rows.items()}
    bad_citation["ac_review_traceability"][2] = "`docs/DOES_NOT_EXIST.md:1`"
    assert any(
        "cited file missing" in problem
        for problem in _traceability_row_problems(bad_citation, ROOT)
    )

    missing_node = {key: list(value) for key, value in rows.items()}
    missing_node["ac_review_traceability"][3] = "`docs/ACCEPTANCE_TRACEABILITY.md`"
    assert any(
        "no test node citation" in problem
        for problem in _traceability_row_problems(missing_node, ROOT)
    )

    bad_node = {key: list(value) for key, value in rows.items()}
    bad_node["ac_review_traceability"][3] = (
        "`tests/test_d1_d7_review_checks.py::test_node_that_does_not_exist`"
    )
    assert any(
        "test node missing" in problem
        for problem in _traceability_row_problems(bad_node, ROOT)
    )

    assert _find_live_claim_hits("Windows 11 build is verified on this host")
    assert _find_live_claim_hits("GPU-verified output")
    assert not _find_live_claim_hits("Windows/GPU behaviour is NOT_LIVE_VERIFIED")

    checklist = (
        ROOT / "docs" / "WINDOWS_MANUAL_CHECKLIST.md"
    ).read_text(encoding="utf-8")
    assert _missing_checklist_tokens(checklist) == []
    broken_checklist = checklist.replace(
        "Stop works after a chunk error", "removed"
    )
    assert any(
        "Stop after chunk error" in problem
        for problem in _missing_checklist_tokens(broken_checklist)
    )

    fake_root = tmp_path / "fake_source"
    (fake_root / "audio_whisper").mkdir(parents=True)
    assert _production_data_problems(fake_root) == []
    (fake_root / "audio_whisper" / "leak.py").write_text(
        'KEYWORD = "vậy là lần cuối đi bên nhau"\n', encoding="utf-8"
    )
    assert any(
        "hard-coded D5 test keyword" in problem
        for problem in _production_data_problems(fake_root)
    )
    (fake_root / "weights.pt").write_bytes(b"fake")
    assert any(
        "model weight files must not be bundled" in problem
        for problem in _production_data_problems(fake_root)
    )
