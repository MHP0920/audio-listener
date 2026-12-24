"""D3: frozen-aware NVIDIA DLL discovery, clear missing-DLL error, CPU fallback offer."""
from __future__ import annotations

from pathlib import Path

import pytest

from audio_whisper import app as app_module
from audio_whisper import gpu_setup

ROOT = Path(__file__).resolve().parents[1]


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


def _no_find_spec(monkeypatch):
    def missing(name):
        if name == "nvidia":
            return None
        raise ImportError(name)

    monkeypatch.setattr(gpu_setup.importlib.util, "find_spec", missing)


def test_discover_frozen_windows_dlls_beside_exe_and_meipass(tmp_path, monkeypatch):
    meipass = tmp_path / "meipass"
    exe_dir = tmp_path / "app"
    internal = exe_dir / "_internal"
    for path in (meipass, internal):
        path.mkdir(parents=True)
    (meipass / "cublas64_12.dll").write_bytes(b"fake")
    (internal / "cudnn64_9.dll").write_bytes(b"fake")
    monkeypatch.setattr(gpu_setup.sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpu_setup.sys, "_MEIPASS", str(meipass), raising=False)
    monkeypatch.setattr(
        gpu_setup.sys, "executable", str(exe_dir / "audio-whisper.exe")
    )
    _no_find_spec(monkeypatch)
    report = gpu_setup.discover_nvidia_libs("win32")
    assert report.ok, report
    assert "cublas64_12.dll" in report.found
    assert "cudnn64_9.dll" in report.found
    joined = " ".join(report.directories)
    assert str(meipass) in joined
    assert str(exe_dir) in joined or str(internal) in joined


def test_discover_frozen_linux_shared_objects_beside_exe(tmp_path, monkeypatch):
    exe_dir = tmp_path / "app"
    internal = exe_dir / "_internal"
    internal.mkdir(parents=True)
    (internal / "libcublas.so.12").write_bytes(b"fake")
    (internal / "libcudnn.so.9").write_bytes(b"fake")
    monkeypatch.setattr(gpu_setup.sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpu_setup.sys, "_MEIPASS", str(exe_dir), raising=False)
    monkeypatch.setattr(gpu_setup.sys, "executable", str(exe_dir / "audio-whisper"))
    _no_find_spec(monkeypatch)
    report = gpu_setup.discover_nvidia_libs("linux")
    assert report.ok, report
    assert "libcublas.so.12" in report.found
    assert "libcudnn.so.9" in report.found


def test_missing_dll_error_names_searched_dirs_and_remedies(tmp_path, monkeypatch):
    exe_dir = tmp_path / "app"
    internal = exe_dir / "_internal"
    internal.mkdir(parents=True)
    monkeypatch.setattr(gpu_setup.sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpu_setup.sys, "_MEIPASS", str(exe_dir), raising=False)
    monkeypatch.setattr(
        gpu_setup.sys, "executable", str(exe_dir / "audio-whisper.exe")
    )
    _no_find_spec(monkeypatch)
    error = RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
    message = gpu_setup.describe_error(error)
    assert "cublas64_12.dll" in message
    assert str(exe_dir) in message or str(internal) in message
    assert "requirements-gpu.txt" in message
    assert "CPU" in message
    assert "AUDIO_WHISPER_GPU" in message or "GPU" in message
    report = gpu_setup.discover_nvidia_libs("win32")
    assert not report.ok
    assert str(exe_dir) in report.message or str(internal) in report.message
    assert "requirements-gpu.txt" in report.message
    assert "CPU" in report.message


def test_gui_offers_cpu_fallback_once_for_missing_dll(qapp, monkeypatch, tmp_path):
    from audio_whisper import gui as gui_module

    monkeypatch.setenv("AUDIO_WHISPER_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(gui_module, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui_module, "default_quota_path", lambda: tmp_path / "quota.json")

    from PyQt6.QtWidgets import QMessageBox as RealMessageBox

    class FakeMessageBox:
        warnings: list[str] = []
        questions: list[str] = []

        @staticmethod
        def warning(parent, title, text):
            FakeMessageBox.warnings.append(str(text))

        @staticmethod
        def question(parent, title, text, *args, **kwargs):
            FakeMessageBox.questions.append(str(text))
            return RealMessageBox.StandardButton.Yes

        StandardButton = RealMessageBox.StandardButton

    monkeypatch.setattr(app_module, "QMessageBox", FakeMessageBox)
    window = app_module.MainWindow(
        alerter=SilentAlerter(),
        transcriber_factory=lambda *a, **k: object(),
    )
    worker = FakeActiveWorker()
    window.worker = worker
    window.auto_select_checkbox.setChecked(False)
    cuda_index = window.compute_combo.findData("cuda")
    assert cuda_index >= 0
    window.compute_combo.setCurrentIndex(cuda_index)
    compute_index = window.compute_type_combo.findData("int8_float16")
    assert compute_index >= 0
    window.compute_type_combo.setCurrentIndex(compute_index)
    window.state_machine.begin_loading("large-v3-turbo")
    window.state_machine.device_opened()
    window.state_machine.first_chunk()
    qapp.processEvents()
    try:
        message = (
            "Chunk 1 failed: Library cublas64_12.dll is not found or cannot be loaded"
        )
        window._on_error(message)
        qapp.processEvents()
        assert worker.stop_calls >= 1
        assert len(FakeMessageBox.warnings) == 1
        assert len(FakeMessageBox.questions) == 1
        assert window.compute_combo.currentData() == "cpu"
        assert window.compute_type_combo.currentData() == "int8"
        # Repeating the same permanent error must not ask again.
        window._on_error(message)
        qapp.processEvents()
        assert len(FakeMessageBox.warnings) == 1
        assert len(FakeMessageBox.questions) == 1
    finally:
        window.close()
        qapp.processEvents()


class FakeActiveWorker:
    def __init__(self):
        self.running = True
        self.stop_calls = 0

    def isRunning(self):  # noqa: N802
        return self.running

    def stop(self):
        self.stop_calls += 1

    def wait(self, timeout=None):
        self.running = False
        return True

    def disconnect(self):
        pass


def test_spec_and_ps1_support_optional_gpu_build():
    spec = (
        ROOT / "packaging" / "standalone" / "audio-whisper.spec"
    ).read_text(encoding="utf-8")
    assert "AUDIO_WHISPER_GPU" in spec
    assert "collect_dynamic_libs(" in spec
    assert "destdir=\".\"" in spec or "destdir='.'" in spec
    for package in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        assert package in spec, package
    ps1 = (
        ROOT / "packaging" / "standalone" / "build_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "-Gpu" in ps1 or "Gpu" in ps1
    assert "requirements-gpu.txt" in ps1
    assert "AUDIO_WHISPER_GPU" in ps1
