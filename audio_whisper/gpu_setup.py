"""GPU detection, compute-type selection and NVIDIA runtime loading.

The rest of audio-whisper never guesses a CUDA compute type and never assumes
that the NVIDIA runtime libraries are visible to the dynamic loader.  This
module is the single place that:

* asks ``nvidia-smi`` for the card name, compute capability, driver version and
  VRAM, with a timeout and tolerance for missing/failing drivers;
* asks ctranslate2 which compute types it can actually use on each device;
* classifies the card into ``modern`` / ``legacy_fp32`` / ``too_old`` /
  ``blackwell`` / ``driver_too_old`` using only ``sys.platform`` for the
  driver-version thresholds;
* picks a compute type from the ctranslate2-reported set (never a hard-coded
  ``int8_float16`` on Pascal/Maxwell);
* locates and loads the optional ``nvidia-*`` pip runtime (CUDA 12 + cuDNN 9)
  on Windows and Linux;
* turns CTranslate2/faster-whisper exceptions into five distinct, actionable
  error messages.

Everything is injectable so the whole matrix can be tested without a GPU.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Sequence

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ profiles
PROFILE_MODERN = "modern"
PROFILE_LEGACY_FP32 = "legacy_fp32"
PROFILE_TOO_OLD = "too_old"
PROFILE_BLACKWELL = "blackwell"
PROFILE_DRIVER_TOO_OLD = "driver_too_old"

PROFILES = (
    PROFILE_MODERN,
    PROFILE_LEGACY_FP32,
    PROFILE_TOO_OLD,
    PROFILE_BLACKWELL,
    PROFILE_DRIVER_TOO_OLD,
)

# CUDA 12 driver floors.  Only sys.platform chooses between them.
CUDA12_DRIVER_LINUX = "525.60.13"
CUDA12_DRIVER_WINDOWS = "527.41"
BLACKWELL_DRIVER_LINUX = "570.26"
BLACKWELL_DRIVER_WINDOWS = "570.65"
BLACKWELL_CUDA = "12.8"

AUTO = "auto"
AUTO_PREFERENCE: tuple[str, ...] = (
    "int8_float16",
    "int8_float32",
    "int8",
    "float32",
)

# Library names verified from the nvidia-cublas-cu12 12.9.2.10 and
# nvidia-cudnn-cu12 9.29.0.40 wheel file lists.
CUBLAS_WINDOWS = ("cublas64_12.dll", "cublasLt64_12.dll", "nvblas64_12.dll")
CUDNN_WINDOWS = (
    "cudnn64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_ext64_9.dll",
)
CUBLAS_LINUX = ("libcublasLt.so.12", "libcublas.so.12")
CUDNN_LINUX = ("libcudnn.so.9",)

_REQUIRED_WINDOWS = ("cublas64_12.dll", "cudnn64_9.dll")
_REQUIRED_LINUX = ("libcublas.so.12", "libcudnn.so.9")

_DLL_HANDLES: list[object] = []


# ------------------------------------------------------------------ parsing
def normalise_platform(platform: str | None = None) -> str:
    """Return ``win`` / ``linux`` / the raw platform for dispatch."""
    value = (platform or sys.platform or "").lower()
    if value.startswith("win"):
        return "win"
    if value.startswith("linux"):
        return "linux"
    return value


def parse_compute_cap(value: object) -> float | None:
    """Parse ``"6.1"`` (nvidia-smi) into ``6.1``; return None when unknown."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"n/a", "unknown", "[n/a]"}:
        return None
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:  # pragma: no cover - regex already guarantees a number
        return None


def parse_version(value: object) -> tuple[int, ...]:
    """Parse a driver version into comparable integer parts."""
    if value is None:
        return ()
    return tuple(int(part) for part in re.findall(r"\d+", str(value)))


def version_at_least(current: object, required: object) -> bool:
    """True when *current* is at least *required* (missing -> unknown/False)."""
    have = parse_version(current)
    need = parse_version(required)
    if not need:
        return True
    if not have:
        return False
    width = max(len(have), len(need))
    return have + (0,) * (width - len(have)) >= need + (0,) * (width - len(need))


def required_driver(compute_cap: float | None, platform: str | None = None) -> str | None:
    """Minimum NVIDIA driver for CUDA 12 (Blackwell needs 570+)."""
    if compute_cap is None:
        return None
    plat = normalise_platform(platform)
    if compute_cap >= 12.0:
        return BLACKWELL_DRIVER_WINDOWS if plat == "win" else BLACKWELL_DRIVER_LINUX
    if compute_cap >= 5.0:
        return CUDA12_DRIVER_WINDOWS if plat == "win" else CUDA12_DRIVER_LINUX
    return None


def classify_profile(
    compute_cap: float | None,
    driver_version: object = "",
    platform: str | None = None,
) -> str:
    """Classify a card/driver pair into one of the five public profiles.

    ``None`` compute capability means no usable NVIDIA GPU was detected (or
    nvidia-smi failed), which is treated as ``too_old`` so the caller selects
    CPU.  A present-but-unknown capability is handled by
    :func:`profile_for_gpu` instead.
    """
    if compute_cap is None:
        return PROFILE_TOO_OLD
    if compute_cap < 5.0:
        return PROFILE_TOO_OLD
    floor = required_driver(compute_cap, platform)
    if floor and driver_version and not version_at_least(driver_version, floor):
        return PROFILE_DRIVER_TOO_OLD
    if compute_cap >= 12.0:
        return PROFILE_BLACKWELL
    if compute_cap >= 7.0:
        return PROFILE_MODERN
    return PROFILE_LEGACY_FP32


def compute_type_allowed(compute_type: str, compute_cap: float | None) -> bool:
    """Capability gate independent of what a particular wheel reports."""
    name = (compute_type or "").strip().lower()
    if compute_cap is None:
        return True
    if name in {"float16", "int8_float16"}:
        return compute_cap >= 7.0
    if name in {"bfloat16", "int8_bfloat16"}:
        return compute_cap >= 8.0
    return True


def supported_for_cap(compute_cap: float | None) -> tuple[str, ...]:
    """Documented ctranslate2 compute types for a compute capability."""
    if compute_cap is None:
        return (
            "int8_float16",
            "int8_float32",
            "float16",
            "bfloat16",
            "int8_bfloat16",
            "int8",
            "float32",
        )
    if compute_cap >= 8.0:
        return (
            "int8_float16",
            "bfloat16",
            "int8_bfloat16",
            "float16",
            "int8_float32",
            "int8",
            "float32",
        )
    if compute_cap >= 7.0:
        return ("int8_float16", "float16", "int8_float32", "int8", "float32")
    return ("int8_float32", "int8", "float32")


def choose_compute_type(
    profile: str = PROFILE_MODERN,
    requested: str = AUTO,
    supported: Iterable[str] | None = None,
    compute_cap: float | None = None,
    *,
    log: logging.Logger | None = None,
) -> str:
    """Pick the best type that ctranslate2 actually reports for the card.

    ``supported`` is the value from
    ``ctranslate2.get_supported_compute_types("cuda", index)``.  When it is
    omitted the documented set for *compute_cap* is used (useful for the GUI
    before a model is loaded).
    """
    log = log or logger
    if supported is None:
        supported_list = list(supported_for_cap(compute_cap))
    else:
        supported_list = [str(item).strip().lower() for item in supported if item]
    if not supported_list:
        supported_list = list(AUTO_PREFERENCE)

    def usable(name: str) -> bool:
        if name not in supported_list:
            return False
        if not compute_type_allowed(name, compute_cap):
            return False
        if profile == PROFILE_LEGACY_FP32 and name not in {
            "int8",
            "int8_float32",
            "float32",
        }:
            return False
        return True

    def automatic() -> str:
        for candidate in AUTO_PREFERENCE:
            if usable(candidate):
                return candidate
        for candidate in supported_list:
            if compute_type_allowed(candidate, compute_cap):
                return candidate
        return "float32"

    wanted = (requested or AUTO).strip().lower()
    if wanted in {"", AUTO, "default"}:
        return automatic()
    if usable(wanted):
        return wanted
    picked = automatic()
    log.warning(
        "Compute type %r is not supported on this GPU (compute capability %s); "
        "using %r instead. ctranslate2 supports: %s",
        wanted,
        "unknown" if compute_cap is None else compute_cap,
        picked,
        ", ".join(supported_list),
    )
    return picked


# ------------------------------------------------------------------- GPUs
SMI_QUERY = (
    "name,compute_cap,driver_version,memory.total",
)


@dataclass(frozen=True)
class GpuInfo:
    """One NVIDIA GPU as reported by nvidia-smi and ctranslate2."""

    index: int = 0
    name: str = "No NVIDIA GPU"
    compute_cap: float | None = None
    driver_version: str = ""
    vram_mb: int = 0
    supported_compute_types: tuple[str, ...] = ()
    cuda_device_count: int = 0
    source: str = "nvidia-smi"

    @property
    def profile(self) -> str:
        return profile_for_gpu(self)


def profile_for_gpu(info: GpuInfo, platform: str | None = None) -> str:
    """Profile for a detected GPU; unknown capability falls back to modern."""
    if info.compute_cap is None and info.cuda_device_count > 0:
        # An old driver may not expose compute_cap; ctranslate2 still sees the
        # card, so do not pretend it is a Maxwell.  The reported compute types
        # keep the choice safe.
        return PROFILE_MODERN
    return classify_profile(info.compute_cap, info.driver_version, platform)


def _default_smi_runner(command: Sequence[str], timeout: float):  # noqa: ANN001
    return subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _parse_smi_line(line: str) -> tuple[str, str, str, str] | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]


def _parse_vram_mb(value: str) -> int:
    match = re.search(r"\d+(?:\.\d+)?", value or "")
    if not match:
        return 0
    return int(float(match.group(0)))


def detect_gpus(
    platform: str | None = None,
    *,
    runner: Callable[..., object] | None = None,
    ctranslate2_module: object | None = None,
    timeout: float = 3.0,
) -> list[GpuInfo]:
    """Detect NVIDIA GPUs without ever raising.

    ``runner`` and ``ctranslate2_module`` are injectable for tests.  A missing
    or failing ``nvidia-smi`` is not an error: ctranslate2 may still see a
    device, and otherwise the caller selects CPU.
    """
    del platform  # reserved for callers; parsing itself is platform neutral
    runner = runner or _default_smi_runner
    cuda_count = 0
    supported_by_index: dict[int, tuple[str, ...]] = {}
    module = ctranslate2_module
    if module is None:
        try:
            import ctranslate2 as module  # type: ignore[no-redef,import-not-found]
        except Exception:
            module = None
    if module is not None:
        try:
            cuda_count = int(module.get_cuda_device_count())  # type: ignore[attr-defined]
        except Exception:
            cuda_count = 0
        for index in range(max(0, cuda_count)):
            try:
                types = module.get_supported_compute_types(  # type: ignore[attr-defined]
                    "cuda", index
                )
                supported_by_index[index] = tuple(sorted(str(item) for item in types))
            except Exception:
                supported_by_index[index] = ()

    rows: list[tuple[str, str, str, str]] = []
    try:
        result = runner(
            [
                "nvidia-smi",
                f"--query-gpu={SMI_QUERY[0]}",
                "--format=csv,noheader",
            ],
            timeout,
        )
        if getattr(result, "returncode", 1) == 0:
            for raw_line in str(getattr(result, "stdout", "") or "").splitlines():
                parsed = _parse_smi_line(raw_line)
                if parsed is not None:
                    rows.append(parsed)
    except Exception:
        rows = []

    gpus: list[GpuInfo] = []
    for index, (name, cap_text, driver, memory) in enumerate(rows):
        gpus.append(
            GpuInfo(
                index=index,
                name=name or f"NVIDIA GPU {index}",
                compute_cap=parse_compute_cap(cap_text),
                driver_version=driver,
                vram_mb=_parse_vram_mb(memory),
                supported_compute_types=supported_by_index.get(index, ()),
                cuda_device_count=max(cuda_count, len(rows)),
                source="nvidia-smi",
            )
        )
    if not gpus and cuda_count > 0:
        for index in range(cuda_count):
            gpus.append(
                GpuInfo(
                    index=index,
                    name=f"NVIDIA GPU {index}",
                    compute_cap=None,
                    driver_version="",
                    vram_mb=0,
                    supported_compute_types=supported_by_index.get(index, ()),
                    cuda_device_count=cuda_count,
                    source="ctranslate2",
                )
            )
    return gpus


def resolve_compute_type(
    device_index: int = 0,
    requested: str = AUTO,
    *,
    gpus: Sequence[GpuInfo] | None = None,
    platform: str | None = None,
    log: logging.Logger | None = None,
) -> str:
    """Resolve ``auto`` for one device using detected capability/types."""
    devices = list(gpus) if gpus is not None else detect_gpus(platform=platform)
    info = devices[device_index] if 0 <= device_index < len(devices) else None
    if info is None:
        return "float32" if (requested or AUTO) == AUTO else requested
    profile = profile_for_gpu(info, platform)
    return choose_compute_type(
        profile,
        requested,
        info.supported_compute_types,
        info.compute_cap,
        log=log,
    )


# ------------------------------------------------------------ NVIDIA runtime
@dataclass(frozen=True)
class LibReport:
    """Result of scanning/loading the optional NVIDIA pip runtime."""

    platform: str = ""
    directories: tuple[str, ...] = ()
    found: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    loaded: tuple[str, ...] = ()
    ok: bool = False
    message: str = ""


@dataclass(frozen=True)
class GpuReport:
    """Everything the GUI needs for the Check-GPU dialog."""

    gpus: tuple[GpuInfo, ...] = ()
    libs: LibReport = field(default_factory=LibReport)
    profile: str = PROFILE_TOO_OLD
    compute_type: str = "float32"
    device_index: int = 0
    driver_required: str | None = None

    @property
    def gpu(self) -> GpuInfo | None:
        if 0 <= self.device_index < len(self.gpus):
            return self.gpus[self.device_index]
        return None


def _nvidia_roots(explicit: Sequence[str | os.PathLike[str]] | None = None) -> list[Path]:
    """Locate the ``nvidia`` namespace package without using ``__file__``."""
    if explicit is not None:
        return [Path(item) for item in explicit]
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError, ModuleNotFoundError):
        spec = None
    if spec is None:
        return []
    return [Path(item) for item in (spec.submodule_search_locations or [])]


def _frozen_library_directories(plat: str) -> list[Path]:
    """Directories next to the executable/``_MEIPASS`` in a frozen app.

    PyInstaller does not expose the bundled ``nvidia`` namespace package via
    ``find_spec('nvidia')`` reliably, so frozen builds flatten the CUDA DLLs
    into the application root (or ``_internal``).  Search those roots too.
    """
    if not getattr(sys, "frozen", False):
        return []
    base = "bin" if plat == "win" else "lib"
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(str(meipass)))
    executable = getattr(sys, "executable", None)
    if executable:
        exe_dir = Path(str(executable)).resolve().parent
        candidates.append(exe_dir)
        candidates.append(exe_dir / "_internal")
    directories: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        try:
            key = str(path.resolve())
        except OSError:
            key = str(path)
        if key in seen:
            return
        seen.add(key)
        directories.append(path)

    for root in candidates:
        if not root.is_dir():
            continue
        add(root)
        nvidia = root / "nvidia"
        if nvidia.is_dir():
            try:
                for child in sorted(nvidia.iterdir()):
                    nested = child / base
                    if nested.is_dir():
                        add(nested)
            except OSError:
                pass
    return directories


def _library_present(required: str, found: Sequence[str], plat: str) -> bool:
    if required in found:
        return True
    lowered = required.casefold()
    if plat == "win":
        if lowered.startswith("cublas64_12"):
            return any(
                name.casefold().startswith("cublas64_12")
                and name.casefold().endswith(".dll")
                for name in found
            )
        if lowered.startswith("cudnn"):
            return any(
                name.casefold().startswith("cudnn")
                and name.casefold().endswith(".dll")
                for name in found
            )
    else:
        if "cublas" in lowered:
            return any(name.startswith("libcublas") for name in found)
        if "cudnn" in lowered:
            return any(name.startswith("libcudnn") for name in found)
    return False


def discover_nvidia_libs(
    platform: str | None = None,
    *,
    roots: Sequence[str | os.PathLike[str]] | None = None,
) -> LibReport:
    """Scan ``nvidia/*/bin``/``nvidia/*/lib`` and frozen app directories."""
    plat = normalise_platform(platform)
    base = "bin" if plat == "win" else "lib"
    names = (
        CUBLAS_WINDOWS + CUDNN_WINDOWS
        if plat == "win"
        else CUBLAS_LINUX + CUDNN_LINUX
    )
    required = _REQUIRED_WINDOWS if plat == "win" else _REQUIRED_LINUX
    directories: list[Path] = []
    seen: set[str] = set()

    def add_directory(directory: Path) -> None:
        try:
            key = str(directory.resolve())
        except OSError:
            key = str(directory)
        if key in seen:
            return
        seen.add(key)
        directories.append(directory)

    for root in _nvidia_roots(roots):
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            candidate = child / base
            if candidate.is_dir():
                add_directory(candidate)
    for directory in _frozen_library_directories(plat):
        add_directory(directory)
    wildcard_patterns = (
        ("cublas64_12*.dll", "cudnn*.dll")
        if plat == "win"
        else ("libcublas*.so*", "libcudnn*.so*")
    )
    found: list[str] = []
    for directory in directories:
        for name in names:
            if name not in found and (directory / name).is_file():
                found.append(name)
        for pattern in wildcard_patterns:
            try:
                matches = sorted(directory.glob(pattern))
            except OSError:
                continue
            for match in matches:
                if match.is_file() and match.name not in found:
                    found.append(match.name)
    missing = [
        name for name in required if not _library_present(name, found, plat)
    ]
    ok = not missing
    message = ""
    if missing:
        searched = ", ".join(str(path) for path in directories) or "(no NVIDIA directories searched)"
        message = (
            f"Missing NVIDIA library {missing[0]}; searched: {searched}. "
            "Install the optional runtime (pip install -r requirements-gpu.txt), "
            "rebuild with the GPU option (AUDIO_WHISPER_GPU=1 / build_windows.ps1 -Gpu), "
            "or switch the compute device to CPU."
        )
    return LibReport(
        platform=plat,
        directories=tuple(str(path) for path in directories),
        found=tuple(found),
        missing=tuple(missing),
        ok=ok,
        message=message,
    )
def _load_handle(path: Path, plat: str):  # noqa: ANN001
    if plat == "win":
        return ctypes.WinDLL(str(path))  # type: ignore[attr-defined]
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    return ctypes.CDLL(str(path), mode=mode)


def load_nvidia_libraries(
    platform: str | None = None,
    *,
    roots: Sequence[str | os.PathLike[str]] | None = None,
    loader: Callable[[Path], object] | None = None,
    report: LibReport | None = None,
) -> LibReport:
    """Preload cublas/cuDNN so ctranslate2 can find them.

    Windows: ``os.add_dll_directory`` (handles kept alive) plus ``PATH``.
    Linux: ``ctypes.CDLL(..., RTLD_GLOBAL)`` because changing ``LD_LIBRARY_PATH``
    after start does not affect ``dlopen``.
    """
    plat = normalise_platform(platform)
    discovered = report or discover_nvidia_libs(plat, roots=roots)
    loader = loader or (lambda path: _load_handle(path, plat))
    directories = [Path(item) for item in discovered.directories]
    if plat == "win":
        add_dll = getattr(os, "add_dll_directory", None)
        for directory in directories:
            if add_dll is not None:
                try:
                    _DLL_HANDLES.append(add_dll(str(directory)))
                except OSError:
                    pass
            os.environ["PATH"] = (
                str(directory) + os.pathsep + os.environ.get("PATH", "")
            )
        order = [name for name in CUBLAS_WINDOWS + CUDNN_WINDOWS if name in discovered.found]
    else:
        order = [
            name
            for name in ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9")
            if name in discovered.found
        ]
        # Any other discovered cuDNN sub-library is preloaded too, after the
        # main library, so cudnn64_9 can resolve its dependencies.
        order.extend(
            name
            for name in discovered.found
            if name not in order and name.startswith("libcudnn")
        )
    loaded: list[str] = []
    errors: list[str] = []
    for name in order:
        for directory in directories:
            candidate = directory / name
            if not candidate.is_file():
                continue
            try:
                handle = loader(candidate)
            except OSError as exc:
                errors.append(f"{name}: {exc}")
                break
            _DLL_HANDLES.append(handle)
            loaded.append(name)
            break
    missing = list(discovered.missing)
    ok = not missing and not errors
    message = discovered.message
    if errors:
        ok = False
        message = (
            f"Could not load NVIDIA library {errors[0].split(':', 1)[0]}; "
            "install/reinstall the optional runtime: "
            "pip install -r requirements-gpu.txt"
        )
    return LibReport(
        platform=plat,
        directories=discovered.directories,
        found=discovered.found,
        missing=tuple(missing),
        loaded=tuple(loaded),
        ok=ok,
        message=message,
    )


def collect_report(
    device_index: int = 0,
    *,
    platform: str | None = None,
    gpus: Sequence[GpuInfo] | None = None,
    libs: LibReport | None = None,
    requested: str = AUTO,
) -> GpuReport:
    """Build the read-only report used by the Check-GPU dialog and tests."""
    devices = list(gpus) if gpus is not None else detect_gpus(platform=platform)
    info = devices[device_index] if 0 <= device_index < len(devices) else None
    lib_report = libs if libs is not None else discover_nvidia_libs(platform)
    if info is None:
        return GpuReport(
            gpus=tuple(devices),
            libs=lib_report,
            profile=PROFILE_TOO_OLD,
            compute_type=choose_compute_type(
                PROFILE_TOO_OLD, requested, (), None
            ),
            device_index=device_index,
            driver_required=None,
        )
    profile = profile_for_gpu(info, platform)
    compute = choose_compute_type(
        profile, requested, info.supported_compute_types, info.compute_cap
    )
    return GpuReport(
        gpus=tuple(devices),
        libs=lib_report,
        profile=profile,
        compute_type=compute,
        device_index=device_index,
        driver_required=required_driver(info.compute_cap, platform),
    )


def format_report(report: GpuReport) -> str:
    """Human-readable Check-GPU summary shared by the dialog and tests."""
    lines: list[str] = []
    if not report.gpus:
        lines.append("GPU: none detected (nvidia-smi failed or no NVIDIA card)")
    for info in report.gpus:
        lines.append(
            f"GPU {info.index}: {info.name} | compute capability "
            f"{info.compute_cap if info.compute_cap is not None else 'unknown'} | "
            f"VRAM {info.vram_mb} MB | driver {info.driver_version or 'unknown'}"
        )
        lines.append(
            "  ctranslate2 supports: "
            + (", ".join(info.supported_compute_types) or "not reported")
        )
    lines.append(f"Profile: {report.profile}")
    lines.append(f"Compute type (Auto): {report.compute_type}")
    if report.driver_required:
        lines.append(f"Minimum driver for this card: {report.driver_required}")
    if report.libs.directories:
        lines.append("NVIDIA library directories:")
        lines.extend(f"  {path}" for path in report.libs.directories)
    else:
        lines.append("NVIDIA library directories: none (optional runtime not installed)")
    lines.append("Libraries found: " + (", ".join(report.libs.found) or "none"))
    if report.libs.missing:
        lines.append("Libraries missing: " + ", ".join(report.libs.missing))
    if report.libs.message:
        lines.append(report.libs.message)
    lines.append("")
    lines.append(
        "Limits: CUDA 12 + cuDNN 9 (ctranslate2 >= 4.5); compute capability "
        ">= 5.0; float16/int8_float16 need >= 7.0; bfloat16 needs >= 8.0; "
        "Blackwell (CC 12) needs driver 570+ and CUDA 12.8+."
    )
    lines.append("Install the optional runtime: pip install -r requirements-gpu.txt")
    return "\n".join(lines)


# --------------------------------------------------------- error classification
class ErrorKind(str, Enum):
    COMPUTE_TYPE = "compute_type"
    MISSING_LIBRARY = "missing_library"
    DRIVER_TOO_OLD = "driver_too_old"
    NO_GPU = "no_gpu"
    OUT_OF_MEMORY = "out_of_memory"
    UNKNOWN = "unknown"


class GpuSetupError(RuntimeError):
    """An error with a machine-readable :class:`ErrorKind`."""

    def __init__(self, message: str, kind: ErrorKind = ErrorKind.UNKNOWN) -> None:
        super().__init__(message)
        self.kind = kind


def _extract_library_name(text: str) -> str | None:
    patterns = (
        r"Library ([A-Za-z0-9_.\-]+) is not found",
        r"([A-Za-z0-9_.\-]+\.(?:dll|so(?:\.[0-9]+)*)): cannot open",
        r"cannot open shared object file: No such file or directory.*?([A-Za-z0-9_.\-]+\.so(?:\.[0-9]+)*)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def classify_error(error: object) -> ErrorKind:
    """Classify a faster-whisper/ctranslate2 exception by its text."""
    text = str(error)
    lowered = text.casefold()
    if "do not support" in lowered and "compute type" in lowered:
        return ErrorKind.COMPUTE_TYPE
    if (
        "is not found or cannot be loaded" in lowered
        or "cannot open shared object file" in lowered
        or "library not loaded" in lowered
        or "cublas" in lowered and "not found" in lowered
        or "cudnn" in lowered and "not found" in lowered
    ):
        return ErrorKind.MISSING_LIBRARY
    if "driver version is insufficient" in lowered or "driver too old" in lowered:
        return ErrorKind.DRIVER_TOO_OLD
    if (
        "out of memory" in lowered
        or "cuda_error_out_of_memory" in lowered
        or "oom" == lowered.strip()
    ):
        return ErrorKind.OUT_OF_MEMORY
    if (
        "no cuda-capable device" in lowered
        or "no kernel image is available" in lowered
        or "no gpu" in lowered
        or "device not found" in lowered
        or "invalid device ordinal" in lowered
    ):
        return ErrorKind.NO_GPU
    return ErrorKind.UNKNOWN


def describe_error(
    error: object,
    *,
    driver_version: str = "",
    required: str | None = None,
    libs: LibReport | None = None,
    platform: str | None = None,
) -> str:
    """Return one of five distinct, actionable messages."""
    kind = classify_error(error)
    text = str(error).strip()
    if kind is ErrorKind.COMPUTE_TYPE:
        return (
            "This GPU does not support the requested compute type. "
            "Use Auto, or one of int8_float32 / int8 / float32 "
            "(float16 needs a GTX 16-series/RTX or newer)."
        )
    if kind is ErrorKind.MISSING_LIBRARY:
        name = _extract_library_name(text) or "cublas/cudnn"
        report = libs
        if report is None:
            try:
                report = discover_nvidia_libs(platform)
            except Exception:
                report = None
        searched = (
            ", ".join(report.directories)
            if report is not None and report.directories
            else "(no NVIDIA library directories found)"
        )
        return (
            f"NVIDIA library {name} is missing or cannot be loaded. "
            f"Searched directories: {searched}. "
            "Remedy: install the optional GPU runtime: "
            "pip install -r requirements-gpu.txt (about 1.3 GB), "
            "use a GPU-enabled build (AUDIO_WHISPER_GPU=1 / build_windows.ps1 -Gpu), "
            "or switch the compute device to CPU (int8). "
            f"Original error: {text}"
        )
    if kind is ErrorKind.DRIVER_TOO_OLD:
        current = driver_version or "unknown"
        need = required or "525.60.13 (Linux) / 527.41 (Windows)"
        return (
            f"The NVIDIA driver is too old (current: {current}, required: "
            f"{need} for CUDA 12). Update the driver and try again."
        )
    if kind is ErrorKind.NO_GPU:
        return (
            "No usable NVIDIA GPU was found, or the card is older than "
            "compute capability 5.0. Select CPU, or use a GTX 750 Ti / newer."
        )
    if kind is ErrorKind.OUT_OF_MEMORY:
        return (
            "The GPU ran out of memory. Choose a smaller model (base/small) "
            "or the int8 / int8_float32 compute type."
        )
    return text or "Unknown GPU error."


def gpu_error(
    error: object,
    *,
    driver_version: str = "",
    required: str | None = None,
    libs: LibReport | None = None,
    platform: str | None = None,
) -> GpuSetupError:
    """Wrap an exception in a :class:`GpuSetupError` with distinct text."""
    return GpuSetupError(
        describe_error(
            error,
            driver_version=driver_version,
            required=required,
            libs=libs,
            platform=platform,
        ),
        classify_error(error),
    )


__all__ = [
    "AUTO",
    "AUTO_PREFERENCE",
    "BLACKWELL_CUDA",
    "BLACKWELL_DRIVER_LINUX",
    "BLACKWELL_DRIVER_WINDOWS",
    "CUDA12_DRIVER_LINUX",
    "CUDA12_DRIVER_WINDOWS",
    "ErrorKind",
    "GpuInfo",
    "GpuReport",
    "GpuSetupError",
    "LibReport",
    "PROFILES",
    "PROFILE_BLACKWELL",
    "PROFILE_DRIVER_TOO_OLD",
    "PROFILE_LEGACY_FP32",
    "PROFILE_MODERN",
    "PROFILE_TOO_OLD",
    "choose_compute_type",
    "classify_error",
    "classify_profile",
    "collect_report",
    "compute_type_allowed",
    "describe_error",
    "detect_gpus",
    "discover_nvidia_libs",
    "format_report",
    "gpu_error",
    "load_nvidia_libraries",
    "normalise_platform",
    "parse_compute_cap",
    "parse_version",
    "profile_for_gpu",
    "required_driver",
    "resolve_compute_type",
    "supported_for_cap",
    "version_at_least",
]
