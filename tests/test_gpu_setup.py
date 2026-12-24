"""Part A: GPU detection, compute types, NVIDIA runtime loading and GUI.

All tests use mocks/tmp_path; no real GPU, driver or CUDA install is required.
"""

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path

import pytest

from audio_whisper import gpu_setup


# --------------------------------------------------------------- profiles
@pytest.mark.parametrize(
    "cap,driver,expected",
    [
        (5.2, "535.104.05", gpu_setup.PROFILE_LEGACY_FP32),
        (6.1, "535.104.05", gpu_setup.PROFILE_LEGACY_FP32),
        (7.0, "535.104.05", gpu_setup.PROFILE_MODERN),
        (7.5, "535.104.05", gpu_setup.PROFILE_MODERN),
        (8.6, "535.104.05", gpu_setup.PROFILE_MODERN),
        (8.9, "535.104.05", gpu_setup.PROFILE_MODERN),
        (12.0, "570.26", gpu_setup.PROFILE_BLACKWELL),
        (12.0, "550.54", gpu_setup.PROFILE_DRIVER_TOO_OLD),
    ],
)
def test_profile_matrix_linux(cap, driver, expected):
    assert gpu_setup.classify_profile(cap, driver, "linux") == expected


@pytest.mark.parametrize(
    "cap,driver,expected",
    [
        (6.1, "527.41", gpu_setup.PROFILE_LEGACY_FP32),
        (6.1, "470.82", gpu_setup.PROFILE_DRIVER_TOO_OLD),
        (8.6, "527.41", gpu_setup.PROFILE_MODERN),
        (12.0, "570.65", gpu_setup.PROFILE_BLACKWELL),
        (12.0, "560.94", gpu_setup.PROFILE_DRIVER_TOO_OLD),
    ],
)
def test_profile_matrix_windows(cap, driver, expected):
    assert gpu_setup.classify_profile(cap, driver, "win32") == expected


def test_too_old_and_no_gpu_are_cpu_profiles():
    assert gpu_setup.classify_profile(4.9, "535.104.05") == gpu_setup.PROFILE_TOO_OLD
    assert gpu_setup.classify_profile(None, "") == gpu_setup.PROFILE_TOO_OLD


def test_driver_version_comparison_with_different_part_counts():
    assert gpu_setup.version_at_least("525.60.14", "525.60.13")
    assert not gpu_setup.version_at_least("525.60.12", "525.60.13")
    assert gpu_setup.version_at_least("535", "525.60.13")
    # Missing driver is unknown, never silently accepted as modern-on-old.
    assert not gpu_setup.version_at_least("", "525.60.13")


# ----------------------------------------------------------- compute types
def test_pascal_never_gets_float16_compute_types():
    supported = {"int8_float32", "int8", "float32"}
    for requested in ("auto", "int8_float16", "float16", "bfloat16"):
        chosen = gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_LEGACY_FP32,
            requested,
            supported,
            6.1,
        )
        assert chosen in supported
        assert chosen not in {"int8_float16", "float16", "bfloat16"}


def test_choose_compute_type_prefers_ctranslate2_reported_types():
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "auto", {"int8_float16", "int8", "float32"}, 7.5
        )
        == "int8_float16"
    )
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "auto", {"int8_float32", "int8"}, 8.6
        )
        == "int8_float32"
    )
    # Never returns a type ctranslate2 did not report.
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "auto", {"float32"}, 8.6
        )
        == "float32"
    )


def test_bfloat16_only_for_cc8_and_newer():
    assert gpu_setup.compute_type_allowed("bfloat16", 8.0)
    assert gpu_setup.compute_type_allowed("int8_bfloat16", 8.9)
    assert not gpu_setup.compute_type_allowed("bfloat16", 7.5)
    assert not gpu_setup.compute_type_allowed("int8_bfloat16", 6.1)
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "bfloat16", {"bfloat16", "float32"}, 7.5
        )
        == "float32"
    )


def test_explicit_float16_is_honoured_only_when_supported():
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "float16", {"float16", "float32"}, 7.0
        )
        == "float16"
    )
    assert (
        gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_MODERN, "float16", {"int8", "float32"}, 7.0
        )
        == "int8"
    )


def test_downgrade_logs_requested_used_and_supported(caplog):
    with caplog.at_level(logging.WARNING, logger="audio_whisper.gpu_setup"):
        chosen = gpu_setup.choose_compute_type(
            gpu_setup.PROFILE_LEGACY_FP32,
            "int8_float16",
            {"int8_float32", "int8", "float32"},
            6.1,
        )
    assert chosen == "int8_float32"
    message = caplog.records[-1].getMessage()
    assert "int8_float16" in message
    assert "int8_float32" in message
    assert "int8" in message
    assert "float32" in message


# --------------------------------------------------------------- detection
def _smi(stdout, returncode=0):
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")


def test_detect_gpus_parses_nvidia_smi_and_compute_types():
    module = types.SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda kind, index: {
            "int8_float32",
            "int8",
            "float32",
        },
    )
    runner = lambda command, timeout: _smi(  # noqa: E731
        "NVIDIA GeForce GTX 1080 Ti, 6.1, 535.104.05, 11264 MiB\n"
    )
    gpus = gpu_setup.detect_gpus(runner=runner, ctranslate2_module=module)
    assert len(gpus) == 1
    info = gpus[0]
    assert info.name == "NVIDIA GeForce GTX 1080 Ti"
    assert info.compute_cap == 6.1
    assert info.driver_version == "535.104.05"
    assert info.vram_mb == 11264
    assert info.profile == gpu_setup.PROFILE_LEGACY_FP32
    assert "int8_float16" not in info.supported_compute_types
    assert (
        gpu_setup.resolve_compute_type(0, gpus=gpus, requested="auto")
        == "int8_float32"
    )


def test_detect_gpus_no_gpu():
    module = types.SimpleNamespace(
        get_cuda_device_count=lambda: 0,
        get_supported_compute_types=lambda kind, index: set(),
    )
    runner = lambda command, timeout: _smi("", returncode=1)  # noqa: E731
    assert gpu_setup.detect_gpus(runner=runner, ctranslate2_module=module) == []
    report = gpu_setup.collect_report(gpus=[], libs=gpu_setup.LibReport())
    assert report.profile == gpu_setup.PROFILE_TOO_OLD
    assert "none detected" in gpu_setup.format_report(report)


def test_detect_gpus_survives_nvidia_smi_failure():
    module = types.SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda kind, index: {"int8", "float32"},
    )

    def boom(command, timeout):
        raise FileNotFoundError("nvidia-smi")

    gpus = gpu_setup.detect_gpus(runner=boom, ctranslate2_module=module)
    assert len(gpus) == 1
    assert gpus[0].source == "ctranslate2"
    assert gpus[0].compute_cap is None
    # Unknown capability is not assumed to be Maxwell; reported types rule.
    assert gpus[0].profile == gpu_setup.PROFILE_MODERN
    assert gpu_setup.resolve_compute_type(0, gpus=gpus) == "int8"


def test_detect_gpus_missing_compute_cap_old_driver():
    module = types.SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda kind, index: {"int8_float32", "int8"},
    )
    runner = lambda command, timeout: _smi(  # noqa: E731
        "NVIDIA GeForce GTX 1080 Ti, N/A, 470.82, 11264 MiB\n"
    )
    gpus = gpu_setup.detect_gpus(runner=runner, ctranslate2_module=module)
    assert gpus[0].compute_cap is None
    assert gpu_setup.resolve_compute_type(0, gpus=gpus) == "int8_float32"


# ------------------------------------------------------------ NVIDIA libs
def _make_tree(root: Path, platform: str, names) -> Path:
    nvidia = root / "nvidia"
    nvidia.mkdir()
    sub = "bin" if platform == "win32" else "lib"
    for package, package_names in names.items():
        directory = nvidia / package / sub
        directory.mkdir(parents=True)
        for name in package_names:
            (directory / name).write_bytes(b"fake")
    return nvidia


def test_discover_windows_libraries_on_fake_tree(tmp_path):
    nvidia = _make_tree(
        tmp_path,
        "win32",
        {
            "cublas": ["cublas64_12.dll", "cublasLt64_12.dll"],
            "cudnn": ["cudnn64_9.dll", "cudnn_ops64_9.dll"],
        },
    )
    report = gpu_setup.discover_nvidia_libs("win32", roots=[nvidia])
    assert report.ok
    assert "cublas64_12.dll" in report.found
    assert "cudnn64_9.dll" in report.found
    assert any(path.endswith(os.path.join("cublas", "bin")) for path in report.directories)


def test_discover_linux_libraries_on_fake_tree(tmp_path):
    nvidia = _make_tree(
        tmp_path,
        "linux",
        {
            "cublas": ["libcublas.so.12", "libcublasLt.so.12"],
            "cudnn": ["libcudnn.so.9"],
        },
    )
    report = gpu_setup.discover_nvidia_libs("linux", roots=[nvidia])
    assert report.ok
    assert set(report.missing) == set()


def test_discover_missing_library_names_it_and_searched_dirs(tmp_path):
    nvidia = _make_tree(tmp_path, "linux", {"cublas": ["libcublas.so.12"]})
    report = gpu_setup.discover_nvidia_libs("linux", roots=[nvidia])
    assert not report.ok
    assert report.missing == ("libcudnn.so.9",)
    assert "libcudnn.so.9" in report.message
    assert str(nvidia) in report.message


def test_namespace_package_uses_path_not_file(tmp_path, monkeypatch):
    """The nvidia package is a namespace package: no __init__.py, no __file__."""
    nvidia = _make_tree(
        tmp_path,
        "linux",
        {
            "cublas": ["libcublas.so.12"],
            "cudnn": ["libcudnn.so.9"],
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = gpu_setup.importlib.util.find_spec("nvidia")
    assert spec is not None
    assert spec.origin is None
    assert str(nvidia) in [str(Path(item)) for item in spec.submodule_search_locations]
    report = gpu_setup.discover_nvidia_libs("linux")
    assert report.ok
    assert any(str(nvidia) in directory for directory in report.directories)


def test_load_windows_uses_add_dll_directory_path_and_loader(tmp_path, monkeypatch):
    nvidia = _make_tree(
        tmp_path,
        "win32",
        {
            "cublas": ["cublas64_12.dll", "cublasLt64_12.dll"],
            "cudnn": ["cudnn64_9.dll"],
        },
    )
    loaded: list[str] = []
    added: list[str] = []
    monkeypatch.setattr(
        os, "add_dll_directory", lambda path: added.append(path) or object(), raising=False
    )
    report = gpu_setup.load_nvidia_libraries(
        "win32",
        roots=[nvidia],
        loader=lambda path: loaded.append(path.name) or object(),
    )
    assert report.ok
    assert "cublas64_12.dll" in loaded
    assert "cudnn64_9.dll" in loaded
    assert added, "Windows must keep add_dll_directory handles alive"
    assert str(nvidia / "cublas" / "bin") in os.environ["PATH"]


def test_load_linux_preloads_cublaslt_before_cublas(tmp_path):
    nvidia = _make_tree(
        tmp_path,
        "linux",
        {
            "cublas": ["libcublas.so.12", "libcublasLt.so.12"],
            "cudnn": ["libcudnn.so.9"],
        },
    )
    loaded: list[str] = []
    report = gpu_setup.load_nvidia_libraries(
        "linux",
        roots=[nvidia],
        loader=lambda path: loaded.append(path.name) or object(),
    )
    assert report.ok
    assert loaded.index("libcublasLt.so.12") < loaded.index("libcublas.so.12")
    assert "libcudnn.so.9" in loaded


def test_load_reports_missing_library_without_raising(tmp_path):
    nvidia = _make_tree(tmp_path, "linux", {"cublas": ["libcublas.so.12"]})
    report = gpu_setup.load_nvidia_libraries(
        "linux", roots=[nvidia], loader=lambda path: object()
    )
    assert not report.ok
    assert "libcudnn.so.9" in report.message


# ------------------------------------------------------- error classification
@pytest.mark.parametrize(
    "message,kind",
    [
        (
            "Requested int8_float16 compute type, but the target device or "
            "backend do not support efficient int8_float16",
            gpu_setup.ErrorKind.COMPUTE_TYPE,
        ),
        (
            "Library cublas64_12.dll is not found or cannot be loaded",
            gpu_setup.ErrorKind.MISSING_LIBRARY,
        ),
        (
            "libcublas.so.12: cannot open shared object file: No such file or directory",
            gpu_setup.ErrorKind.MISSING_LIBRARY,
        ),
        (
            "CUDA driver version is insufficient for CUDA runtime version",
            gpu_setup.ErrorKind.DRIVER_TOO_OLD,
        ),
        (
            "CUDA out of memory. Tried to allocate 2.00 GiB",
            gpu_setup.ErrorKind.OUT_OF_MEMORY,
        ),
        (
            "No CUDA-capable device is detected",
            gpu_setup.ErrorKind.NO_GPU,
        ),
    ],
)
def test_error_classes(message, kind):
    assert gpu_setup.classify_error(RuntimeError(message)) is kind


def test_five_distinct_error_messages():
    messages = {
        gpu_setup.describe_error(RuntimeError("do not support efficient int8_float16 compute type")),
        gpu_setup.describe_error(RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")),
        gpu_setup.describe_error(
            RuntimeError("CUDA driver version is insufficient"),
            driver_version="470.82",
            required="525.60.13",
        ),
        gpu_setup.describe_error(RuntimeError("No CUDA-capable device is detected")),
        gpu_setup.describe_error(RuntimeError("CUDA out of memory")),
    }
    assert len(messages) == 5
    assert any("cublas64_12.dll" in message for message in messages)
    assert any("470.82" in message and "525.60.13" in message for message in messages)
    assert any("smaller model" in message for message in messages)


def test_generic_cuda_message_is_gone():
    engines = Path(__file__).resolve().parents[1] / "audio_whisper" / "engines.py"
    text = engines.read_text(encoding="utf-8")
    assert "CUDA/cuDNN is unavailable or out of memory" not in text
    assert "gpu_setup.describe_error" in text


# --------------------------------------------------------- hotfix removal
def test_compute_guard_hotfix_removed():
    package = Path(__file__).resolve().parents[1] / "audio_whisper"
    assert not (package / "_compute_guard.py").exists()
    init_text = (package / "__init__.py").read_text(encoding="utf-8")
    assert "AUDIO_WHISPER_COMPUTE_GUARD" not in init_text
    assert "_compute_guard" not in init_text
    import audio_whisper

    assert audio_whisper.__name__ == "audio_whisper"


def test_import_does_not_patch_faster_whisper(monkeypatch):
    """Importing audio_whisper must not monkey-patch WhisperModel.__init__."""
    fake = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    original = WhisperModel.__init__
    fake.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    import audio_whisper  # noqa: F401

    assert WhisperModel.__init__ is original
    assert sys.modules["faster_whisper"].WhisperModel.__init__ is original


# ------------------------------------------------------------ engines/models
def test_engines_and_models_have_no_hard_coded_int8_float16():
    root = Path(__file__).resolve().parents[1] / "audio_whisper"
    for name in ("engines.py", "models.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert '"int8_float16"' not in text, name
        assert "'int8_float16'" not in text, name
        assert "gpu_setup" in text, name


def test_models_pascal_selection_uses_int8_float32():
    from audio_whisper import models

    device = models.DeviceInfo(
        device="cuda",
        name="NVIDIA GeForce GTX 1080 Ti",
        vram_mb=11264,
        cpu_cores=8,
        ram_mb=16000,
        cuda_available=True,
        compute_cap=6.1,
        driver_version="535.104.05",
        supported_compute_types=("int8_float32", "int8", "float32"),
        profile=gpu_setup.PROFILE_LEGACY_FP32,
    )
    selection = models.select_default_model(device)
    assert selection.model == "large-v3-turbo"
    assert selection.compute_type == "int8_float32"
    assert all("float16" not in compute for _m, compute, _d in selection.fallback_chain)


def test_models_turing_still_gets_int8_float16():
    from audio_whisper import models

    device = models.DeviceInfo(
        device="cuda",
        name="GTX 1650 Ti",
        vram_mb=4096,
        cuda_available=True,
        compute_cap=7.5,
        supported_compute_types=("int8_float16", "int8_float32", "int8", "float32"),
        profile=gpu_setup.PROFILE_MODERN,
    )
    assert models.select_default_model(device).compute_type == "int8_float16"


# --------------------------------------------------------------- GPU GUI
@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_check_gpu_dialog_and_controls_offscreen(qapp, monkeypatch, tmp_path):
    from audio_whisper import gui

    info = gpu_setup.GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1080 Ti",
        compute_cap=6.1,
        driver_version="535.104.05",
        vram_mb=11264,
        supported_compute_types=("int8_float32", "int8", "float32"),
        cuda_device_count=1,
    )
    libs = gpu_setup.LibReport(
        platform="linux",
        directories=(str(tmp_path / "nvidia" / "cublas" / "lib"),),
        found=("libcublas.so.12", "libcudnn.so.9"),
        ok=True,
    )
    report = gpu_setup.collect_report(gpus=[info], libs=libs, requested="auto")
    dialog = gui.GpuCheckDialog(report)
    try:
        text = dialog.report_view.toPlainText()
        assert "GTX 1080 Ti" in text
        assert "6.1" in text
        assert "11264" in text
        assert "535.104.05" in text
        assert "legacy_fp32" in text
        assert "int8_float32" in text
        assert "libcublas.so.12" in text
        assert "pip install -r requirements-gpu.txt" in text
        dialog.copy_button.click()
        assert "requirements-gpu.txt" in qapp.clipboard().text()
    finally:
        dialog.close()

    window = gui.MainWindow(transcriber_factory=lambda *a: object())
    try:
        assert window.device_index_spin.value() == 0
        assert window.compute_type_combo.currentData() == gpu_setup.AUTO
        assert window.compute_type_combo.findData("int8_float32") >= 0
        assert window.check_gpu_button.objectName() == "check_gpu_button"
        monkeypatch.setattr(gpu_setup, "collect_report", lambda *a, **k: report)
        window.check_gpu()
        assert window._gpu_dialog.report.compute_type == "int8_float32"
        window._gpu_dialog.close()
    finally:
        window.close()
        qapp.processEvents()


def test_requirements_gpu_exists_and_cpu_requirements_unchanged():
    root = Path(__file__).resolve().parents[1]
    gpu = (root / "requirements-gpu.txt").read_text(encoding="utf-8")
    assert "nvidia-cublas-cu12" in gpu
    assert "nvidia-cudnn-cu12==9.*" in gpu
    assert "1.3 GB" in gpu
    cpu = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "nvidia" not in cpu.casefold()
