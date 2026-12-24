"""Model registry, per-device defaults and the offline model installer.

Design goals for v2:

* **No silent Hugging Face download while listening.**  :func:`resolve_model`
  only inspects filesystem locations.  Downloading happens solely through the
  explicit :func:`install_model` installer (GUI button or
  ``python -m audio_whisper.models install NAME``).
* **Bundled / offline models first.**  ``AUDIO_WHISPER_MODELS``,
  ``AUDIO_WHISPER_BUNDLED_MODELS``, a ``models_bundled`` directory next to this
  package, and ``/usr/share/audio-whisper/models`` are searched before the
  per-user data directory.  A distribution can therefore ship the weights in
  the .deb/installer while the wheel stays small.
* **Per-device defaults.**  CUDA model and compute type come from
  :mod:`audio_whisper.gpu_setup`: the compute type is chosen from
  ctranslate2's reported set (Pascal/Maxwell use int8/int8_float32/float32,
  Volta/Turing and newer may use an fp16 compute type).  Smaller GPUs get small; CPU
  gets small int8 on a >=4-core/8 GB machine and base int8 otherwise, with a
  CUDA-OOM fallback chain.

The module imports only the standard library at module import time so
``--help`` and unit tests work without faster-whisper, ctranslate2 or
huggingface_hub installed.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from . import gpu_setup

logger = logging.getLogger(__name__)

APP_NAME = "audio-whisper"
DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
DEFAULT_MODEL_NAME = "large-v3-turbo"

ProgressCallback = Callable[[int, int], None]


class ModelError(RuntimeError):
    """Base class for model problems."""


class ModelNotInstalledError(ModelError):
    """The model is not available locally and listening must not download it."""


class ModelInstallError(ModelError):
    """The explicit installer could not download a model."""


class DownloadCancelled(ModelInstallError):
    """The user cancelled a download."""


@dataclass(frozen=True)
class ModelSpec:
    """A model that audio-whisper knows about."""

    name: str
    display: str
    repo_id: str
    approx_bytes: int
    license: str
    notes: str = ""
    aliases: tuple[str, ...] = ()
    ct2: bool = True
    vietnamese: bool = True
    languages: str = "multilingual"

    @property
    def approx_gib(self) -> float:
        return self.approx_bytes / (1024.0 ** 3)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "large-v3-turbo": ModelSpec(
        name="large-v3-turbo",
        display="Large v3 Turbo",
        repo_id=DEFAULT_MODEL,
        approx_bytes=1_600_000_000,
        license="MIT (Whisper weights); CT2 conversion MIT",
        notes="Best accuracy/speed balance. Default on CUDA with >=3.5 GB VRAM.",
        aliases=("turbo", "large-v3-turbo", "large_v3_turbo"),
    ),
    "large-v3": ModelSpec(
        name="large-v3",
        display="Large v3",
        repo_id="Systran/faster-whisper-large-v3",
        approx_bytes=3_100_000_000,
        license="MIT",
        notes="Highest accuracy; ~3.1 GB int8, slower. Needs more than 4 GB for float16.",
        aliases=("large",),
    ),
    "medium": ModelSpec(
        name="medium",
        display="Medium",
        repo_id="Systran/faster-whisper-medium",
        approx_bytes=1_500_000_000,
        license="MIT",
        notes="Older balanced multilingual model.",
    ),
    "small": ModelSpec(
        name="small",
        display="Small",
        repo_id="Systran/faster-whisper-small",
        approx_bytes=480_000_000,
        license="MIT",
        notes="Recommended CPU default; good Vietnamese quality/speed balance.",
    ),
    "base": ModelSpec(
        name="base",
        display="Base",
        repo_id="Systran/faster-whisper-base",
        approx_bytes=145_000_000,
        license="MIT",
        notes="Low-end CPU fallback.",
    ),
    "tiny": ModelSpec(
        name="tiny",
        display="Tiny",
        repo_id="Systran/faster-whisper-tiny",
        approx_bytes=75_000_000,
        license="MIT",
        notes="Quick smoke tests only; weak Vietnamese accuracy.",
    ),
    "distil-large-v3": ModelSpec(
        name="distil-large-v3",
        display="Distil Large v3",
        repo_id="Systran/faster-distil-whisper-large-v3",
        approx_bytes=1_500_000_000,
        license="MIT",
        notes="English-oriented; not recommended for Vietnamese.",
        vietnamese=False,
    ),
    "phowhisper-small": ModelSpec(
        name="phowhisper-small",
        display="PhoWhisper Small (Vietnamese, CT2 conversion needed)",
        repo_id="vinai/PhoWhisper-small",
        approx_bytes=1_000_000_000,
        license="BSD-3-Clause (original); converted weights follow the converter",
        notes=(
            "Vietnamese-specialised Whisper. The upstream repository is a "
            "Transformers checkpoint; convert it to CTranslate2 first (see "
            "README) or point the GUI at a local CT2 directory."
        ),
        aliases=("phowhisper", "pho-whisper-small"),
        ct2=False,
        languages="vi",
    ),
    "phowhisper-large": ModelSpec(
        name="phowhisper-large",
        display="PhoWhisper Large (Vietnamese, CT2 conversion needed)",
        repo_id="vinai/PhoWhisper-large",
        approx_bytes=3_100_000_000,
        license="BSD-3-Clause (original); converted weights follow the converter",
        notes="Vietnamese-specialised large model; convert to CTranslate2 before use.",
        aliases=("pho-whisper-large",),
        ct2=False,
        languages="vi",
    ),
}

# Public list used by the GUI/benchmark; order is meaningful (best first).
MODEL_NAMES: tuple[str, ...] = (
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
    "base",
    "tiny",
    "distil-large-v3",
    "phowhisper-small",
    "phowhisper-large",
)

_SHORT_ALIASES: dict[str, str] = {}
for _spec in MODEL_REGISTRY.values():
    _SHORT_ALIASES[_spec.name.casefold()] = _spec.name
    _SHORT_ALIASES[_spec.display.casefold()] = _spec.name
    _SHORT_ALIASES[_spec.repo_id.casefold()] = _spec.name
    for _alias in _spec.aliases:
        _SHORT_ALIASES[_alias.casefold()] = _spec.name
_SHORT_ALIASES[DEFAULT_MODEL.casefold()] = "large-v3-turbo"

MODEL_BIN_FILES = ("model.bin", "config.json")


@dataclass(frozen=True)
class DeviceInfo:
    """Detected compute capability of the current machine."""

    device: str = "cpu"
    name: str = "CPU"
    vram_mb: int = 0
    cpu_cores: int = 1
    ram_mb: int = 0
    cuda_available: bool = False
    reason: str = ""
    compute_cap: float | None = None
    driver_version: str = ""
    supported_compute_types: tuple[str, ...] = ()
    profile: str = ""
    device_index: int = 0

    @property
    def is_cuda(self) -> bool:
        return self.device.startswith("cuda") and self.cuda_available


@dataclass(frozen=True)
class ModelSelection:
    """Recommended model/compute type and a CUDA-OOM fallback chain."""

    model: str
    repo_id: str
    device: str
    compute_type: str
    reason: str
    fallback_chain: tuple[tuple[str, str, str], ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "repo_id": self.repo_id,
            "device": self.device,
            "compute_type": self.compute_type,
            "reason": self.reason,
            "fallback_chain": list(self.fallback_chain),
        }


@dataclass(frozen=True)
class ModelLocation:
    """Where a model can be loaded from (or why it cannot)."""

    name: str
    repo_id: str
    local_path: Path | None = None
    bundled: bool = False
    installed: bool = False
    source: str = "missing"
    spec: ModelSpec | None = None

    @property
    def offline_ready(self) -> bool:
        return bool(self.installed and self.local_path is not None)


# ---------------------------------------------------------------- registry
def normalise_model_name(name: str | None) -> str:
    if not name:
        return "large-v3-turbo"
    text = str(name).strip()
    if not text:
        return "large-v3-turbo"
    return _SHORT_ALIASES.get(text.casefold(), text)


def get_spec(name: str | None) -> ModelSpec | None:
    return MODEL_REGISTRY.get(normalise_model_name(name))


def list_models() -> list[ModelSpec]:
    return [MODEL_REGISTRY[name] for name in MODEL_NAMES]


def registry_summary() -> list[dict[str, object]]:
    return [
        {
            "name": spec.name,
            "display": spec.display,
            "repo_id": spec.repo_id,
            "approx_bytes": spec.approx_bytes,
            "license": spec.license,
            "ct2": spec.ct2,
            "vietnamese": spec.vietnamese,
            "notes": spec.notes,
        }
        for spec in list_models()
    ]


# ------------------------------------------------------------ directories
def _windows_local_appdata(env: Mapping[str, str]) -> Path:
    value = env.get("LOCALAPPDATA")
    if value:
        return Path(value)
    return Path.home() / "AppData" / "Local"


def models_root(env: Mapping[str, str] | None = None) -> Path:
    """User-writable model directory.

    ``AUDIO_WHISPER_MODELS`` overrides everything (also used by tests and by
    portable installs).  Otherwise a normal per-user data directory is used.
    """
    env = os.environ if env is None else env
    override = env.get("AUDIO_WHISPER_MODELS")
    if override:
        return Path(override).expanduser()
    if sys.platform.startswith("win"):
        return _windows_local_appdata(env) / APP_NAME / "models"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME / "models"
    xdg = env.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / APP_NAME / "models"


def config_dir(env: Mapping[str, str] | None = None) -> Path:
    """Per-user configuration directory (secure key file lives here)."""
    env = os.environ if env is None else env
    if sys.platform.startswith("win"):
        value = env.get("APPDATA")
        base = Path(value) if value else Path.home() / "AppData" / "Roaming"
        return base / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    xdg = env.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / APP_NAME


def bundled_roots(env: Mapping[str, str] | None = None) -> list[Path]:
    """Directories that may contain distribution-bundled model folders."""
    env = os.environ if env is None else env
    roots: list[Path] = []
    override = env.get("AUDIO_WHISPER_BUNDLED_MODELS")
    if override:
        roots.extend(
            Path(part).expanduser()
            for part in override.split(os.pathsep)
            if part.strip()
        )
    roots.append(Path(__file__).resolve().parent / "models_bundled")
    if sys.platform.startswith("linux"):
        roots.extend(
            [
                Path("/usr/share/audio-whisper/models"),
                Path("/usr/local/share/audio-whisper/models"),
            ]
        )
    elif sys.platform.startswith("win"):
        executable_dir = Path(sys.executable).resolve().parent
        roots.extend(
            [
                executable_dir / "models",
                executable_dir / "models_bundled",
                Path(sys.prefix) / "share" / APP_NAME / "models",
            ]
        )
    return _dedupe_paths(roots)


def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    result: list[Path] = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def is_model_dir(path: str | os.PathLike[str] | None) -> bool:
    """True when *path* looks like a CTranslate2 Whisper directory."""
    if path is None:
        return False
    candidate = Path(path)
    if not candidate.is_dir():
        return False
    if any((candidate / name).is_file() for name in MODEL_BIN_FILES):
        return True
    # Tolerate tiny fake model directories used by tests.
    try:
        return any(child.is_file() for child in candidate.iterdir())
    except OSError as exc:
        logger.debug("Could not inspect model directory %s: %s", candidate, exc)
        return False


def _candidate_names(spec: ModelSpec, raw_name: str) -> list[str]:
    names = [spec.name, raw_name, spec.repo_id, spec.repo_id.split("/")[-1]]
    result: list[str] = []
    for name in names:
        if name and name not in result:
            result.append(name)
    return result


def resolve_model(
    name: str | None,
    *,
    root: str | os.PathLike[str] | None = None,
    bundled: Sequence[str | os.PathLike[str]] | None = None,
    env: Mapping[str, str] | None = None,
) -> ModelLocation:
    """Resolve a GUI/CLI model name to a local directory without networking.

    Search order: explicit path, bundled directories, user model directory.
    A missing model is reported as ``installed=False``; this function never
    downloads and never contacts Hugging Face.
    """
    env = os.environ if env is None else env
    raw = str(name).strip() if name else DEFAULT_MODEL_NAME
    expanded = Path(os.path.expanduser(raw))
    if expanded.is_dir():
        spec = get_spec(raw)
        return ModelLocation(
            name=spec.name if spec else raw,
            repo_id=spec.repo_id if spec else raw,
            local_path=expanded,
            installed=True,
            source="path",
            spec=spec,
        )

    spec = get_spec(raw)
    canonical = spec.name if spec else normalise_model_name(raw)
    repo_id = spec.repo_id if spec else raw
    user_root = Path(root).expanduser() if root else models_root(env)
    bundle_roots = (
        [Path(p).expanduser() for p in bundled]
        if bundled is not None
        else bundled_roots(env)
    )

    if spec is not None:
        for bundle_root in bundle_roots:
            for candidate in _candidate_names(spec, raw):
                path = bundle_root / candidate
                if is_model_dir(path):
                    return ModelLocation(
                        name=spec.name,
                        repo_id=repo_id,
                        local_path=path,
                        bundled=True,
                        installed=True,
                        source="bundled",
                        spec=spec,
                    )
        for candidate in _candidate_names(spec, raw):
            path = user_root / candidate
            if is_model_dir(path):
                return ModelLocation(
                    name=spec.name,
                    repo_id=repo_id,
                    local_path=path,
                    installed=True,
                    source="user",
                    spec=spec,
                )

    return ModelLocation(
        name=canonical,
        repo_id=repo_id,
        local_path=None,
        installed=False,
        source="missing",
        spec=spec,
    )


def model_dir_for(
    name: str,
    root: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    spec = get_spec(name)
    canonical = spec.name if spec else normalise_model_name(name)
    return Path(root).expanduser() / canonical if root else models_root(env) / canonical


# ---------------------------------------------------------- device defaults
def _ram_mb() -> int:
    try:
        if sys.platform.startswith("win"):  # pragma: no cover - Windows only
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys // (1024 * 1024))
        page = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return int(page * pages // (1024 * 1024))
    except Exception as exc:
        logger.debug("Could not detect system RAM: %s", exc)
        return 0


def _cuda_vram_mb() -> tuple[bool, int, str]:
    """Return (available, vram_mb, name) using ctranslate2 and/or nvidia-smi."""
    count = 0
    ctranslate2_available = False
    try:
        import ctranslate2  # type: ignore[import-not-found]

        ctranslate2_available = True
        count = int(ctranslate2.get_cuda_device_count())
    except Exception as exc:
        logger.debug("ctranslate2 CUDA detection unavailable: %s", exc)
        count = 0
    name = "NVIDIA GPU"
    vram = 0
    try:
        import subprocess

        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            first = result.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in first.split(",")]
            if parts:
                name = parts[0]
            if len(parts) > 1:
                vram = int(float(parts[1]))
    except Exception as exc:
        logger.debug("nvidia-smi VRAM query failed: %s", exc)
    # When ctranslate2 is installed its CUDA support is authoritative: a
    # CPU-only ctranslate2 wheel must not select CUDA just because the driver
    # reports a GPU.  Without ctranslate2, a visible NVIDIA GPU is only a hint.
    cuda = bool(count > 0) if ctranslate2_available else bool(vram > 0)
    return cuda, vram, name


def detect_device() -> DeviceInfo:
    """Detect CUDA/CPU, VRAM, compute capability, cores and RAM."""
    cores = os.cpu_count() or 1
    ram = _ram_mb()
    try:
        gpus = gpu_setup.detect_gpus()
    except Exception as exc:
        logger.debug("GPU detection failed: %s", exc)
        gpus = []
    if gpus:
        info = gpus[0]
        profile = gpu_setup.profile_for_gpu(info)
        detail = f"compute capability {info.compute_cap}" if info.compute_cap else (
            "compute capability unknown"
        )
        driver = f", driver {info.driver_version}" if info.driver_version else ""
        return DeviceInfo(
            device="cuda",
            name=info.name,
            vram_mb=info.vram_mb,
            cpu_cores=cores,
            ram_mb=ram,
            cuda_available=True,
            reason=f"CUDA device ({profile}, {detail}{driver})",
            compute_cap=info.compute_cap,
            driver_version=info.driver_version,
            supported_compute_types=info.supported_compute_types,
            profile=profile,
            device_index=info.index,
        )
    cuda, vram, gpu_name = _cuda_vram_mb()
    if cuda:
        # ctranslate2 sees a device but nvidia-smi did not answer: keep CUDA,
        # leave the capability unknown and let the reported compute types
        # decide at model-load time.
        return DeviceInfo(
            device="cuda",
            name=gpu_name,
            vram_mb=vram,
            cpu_cores=cores,
            ram_mb=ram,
            cuda_available=True,
            reason="CUDA device (compute capability unknown)",
            profile=gpu_setup.PROFILE_MODERN,
        )
    return DeviceInfo(
        device="cpu",
        name="CPU",
        cpu_cores=cores,
        ram_mb=ram,
        cuda_available=False,
        reason=f"No usable CUDA device; {cores} CPU cores, {ram} MB RAM",
    )


def select_default_model(device: DeviceInfo | None = None) -> ModelSelection:
    """Sensible default model and compute type for *device*.

    The compute type is never guessed from VRAM alone: it is chosen from
    ctranslate2's reported set for the card's compute capability.  A 11 GB
    Pascal card (GTX 1080 Ti) can therefore run large-v3-turbo with
    int8_float32/float32, while a 4 GB Turing card still gets an fp16 type.
    """
    device = device or detect_device()
    if device.is_cuda:
        if device.profile:
            profile = device.profile
        elif device.compute_cap is None:
            # Synthetic/legacy DeviceInfo: capability unknown, so do not claim
            # a legacy card.  The supported set (when present) is authoritative.
            profile = gpu_setup.PROFILE_MODERN
        else:
            profile = gpu_setup.classify_profile(
                device.compute_cap, device.driver_version
            )
        supported = device.supported_compute_types or gpu_setup.supported_for_cap(
            device.compute_cap
        )
        compute = gpu_setup.choose_compute_type(
            profile,
            gpu_setup.AUTO,
            supported,
            device.compute_cap,
        )
        fallback_compute = "int8"
        if device.vram_mb >= 3500:
            return ModelSelection(
                model="large-v3-turbo",
                repo_id=MODEL_REGISTRY["large-v3-turbo"].repo_id,
                device="cuda",
                compute_type=compute,
                reason=(
                    f"{device.name} ({device.vram_mb} MB VRAM, {profile}): "
                    f"large-v3-turbo {compute}"
                ),
                fallback_chain=(
                    ("small", compute, "cuda"),
                    ("small", "int8", "cuda"),
                    ("base", "int8", "cuda"),
                    ("small", "int8", "cpu"),
                ),
            )
        if device.vram_mb >= 2000:
            return ModelSelection(
                model="small",
                repo_id=MODEL_REGISTRY["small"].repo_id,
                device="cuda",
                compute_type=compute,
                reason=f"{device.name} ({device.vram_mb} MB VRAM): small {compute}",
                fallback_chain=(
                    ("base", fallback_compute, "cuda"),
                    ("small", "int8", "cpu"),
                ),
            )
        return ModelSelection(
            model="base",
            repo_id=MODEL_REGISTRY["base"].repo_id,
            device="cuda",
            compute_type=compute,
            reason=f"Small CUDA GPU ({device.vram_mb} MB VRAM): base {compute}",
            fallback_chain=(("tiny", "int8", "cuda"), ("base", "int8", "cpu")),
        )
    if device.cpu_cores >= 4 and (device.ram_mb == 0 or device.ram_mb >= 7500):
        model = "small"
        reason = (
            f"CPU with {device.cpu_cores} cores and {device.ram_mb} MB RAM: "
            "small int8 gives usable Vietnamese accuracy"
        )
    else:
        model = "base"
        reason = (
            f"Low-end CPU ({device.cpu_cores} cores, {device.ram_mb} MB RAM): "
            "base int8 keeps up better"
        )
    return ModelSelection(
        model=model,
        repo_id=MODEL_REGISTRY[model].repo_id,
        device="cpu",
        compute_type="int8",
        reason=reason,
        fallback_chain=(("base", "int8", "cpu"), ("tiny", "int8", "cpu")),
    )


def recommend() -> ModelSelection:
    return select_default_model(detect_device())


# ------------------------------------------------------------- installer
def _emit(progress: ProgressCallback | None, done: int, total: int) -> None:
    """Call *progress* with the arity its signature declares.

    Downloads are the only place with two callback shapes (``(done, total)``
    from this app and legacy one-argument callers).  The shape is chosen from
    the callable's signature before the call; there is no exception-driven
    retry and this never touches the faster-whisper ``transcribe`` path.
    """
    if progress is None:
        return
    try:
        signature = inspect.signature(progress)
    except (TypeError, ValueError):  # builtins/C callables: assume modern shape
        signature = None
    positional = 0
    if signature is not None:
        for parameter in signature.parameters.values():
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                positional = 2
                break
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional += 1
    if positional >= 2 or signature is None:
        progress(max(0, int(done)), max(0, int(total)))
    else:
        progress(done)


def _check_cancel(cancel) -> None:  # noqa: ANN001 - threading.Event-like
    if cancel is not None and cancel.is_set():
        raise DownloadCancelled("model download cancelled")


def _default_downloader(
    spec: ModelSpec,
    destination: Path,
    progress: ProgressCallback | None,
    cancel,
) -> None:  # noqa: ANN001
    """Download model files with real byte progress (explicit install only)."""
    try:
        from fnmatch import fnmatchcase

        from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
        from tqdm.auto import tqdm  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on install
        raise ModelInstallError(
            "huggingface_hub and tqdm are required to install models. "
            "Install them with: pip install 'huggingface_hub>=0.23' tqdm"
        ) from exc

    patterns = [
        "model.bin",
        "config.json",
        "tokenizer.json",
        "vocabulary.*",
        "preprocessor_config.json",
        "README.md",
    ]
    try:
        info = HfApi().model_info(spec.repo_id, files_metadata=True)
        siblings = [
            sibling
            for sibling in (info.siblings or [])
            if any(fnmatchcase(sibling.rfilename, pattern) for pattern in patterns)
        ]
    except Exception as exc:
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled("model download cancelled") from exc
        raise ModelInstallError(
            f"Could not inspect {spec.repo_id}: {exc}. Check the network and "
            "the model id."
        ) from exc
    if not siblings:
        raise ModelInstallError(
            f"{spec.repo_id} has no recognised CTranslate2 files "
            "(model.bin/config.json/tokenizer)."
        )
    sizes = {
        sibling.rfilename: int(getattr(sibling, "size", 0) or 0)
        for sibling in siblings
    }
    total = sum(sizes.values()) or int(spec.approx_bytes)
    _emit(progress, 0, total)
    completed = 0
    for sibling in siblings:
        _check_cancel(cancel)
        filename = sibling.rfilename
        file_size = sizes.get(filename, 0)
        base = completed

        class _FileProgress(tqdm):  # type: ignore[misc, valid-type]
            def update(self, n=1):  # noqa: ANN001
                _check_cancel(cancel)
                value = super().update(n)
                if getattr(self, "unit", "") in {"B", "byte", "bytes"}:
                    done = base + int(getattr(self, "n", 0) or 0)
                    _emit(progress, min(done, total), total)
                return value

        try:
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=filename,
                local_dir=str(destination),
                tqdm_class=_FileProgress,
            )
        except DownloadCancelled:
            raise
        except Exception as exc:
            if cancel is not None and cancel.is_set():
                raise DownloadCancelled("model download cancelled") from exc
            raise ModelInstallError(
                f"Could not download {filename} from {spec.repo_id}: {exc}"
            ) from exc
        completed += file_size
        _emit(progress, min(completed, total), total)
    _emit(progress, total, total)

def install_model(
    name: str,
    *,
    root: str | os.PathLike[str] | None = None,
    progress: ProgressCallback | None = None,
    cancel=None,  # noqa: ANN001 - threading.Event-like
    downloader: Callable[..., None] | None = None,
    env: Mapping[str, str] | None = None,
    force: bool = False,
) -> Path:
    """Explicitly download *name* into the per-user (or given) model directory.

    ``downloader(spec, destination, progress, cancel)`` is injectable so tests
    never touch the network.  Cancel is honoured before, during (by the
    downloader) and after the transfer; a cancelled partial directory is
    removed.
    """
    env = os.environ if env is None else env
    spec = get_spec(name)
    if spec is None:
        raise ModelInstallError(
            f"Unknown model {name!r}. Known models: {', '.join(MODEL_NAMES)}"
        )
    if not spec.ct2:
        raise ModelInstallError(
            f"{spec.display} is a Hugging Face Transformers checkpoint, not a "
            "CTranslate2 model. Convert it first:\n"
            "  pip install transformers ctranslate2\n"
            "  ct2-transformers-converter --model "
            f"{spec.repo_id} "
            f"--output_dir {model_dir_for(spec.name, root, env)}\n"
            "then select that directory in the GUI."
        )

    existing = resolve_model(spec.name, root=root, env=env)
    if existing.installed and existing.local_path is not None and not force:
        _emit(progress, 1, 1)
        return existing.local_path

    destination = model_dir_for(spec.name, root, env)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reported_total = [int(spec.approx_bytes)]

    def _tracked_progress(done: int, total: int) -> None:
        if total > 0:
            reported_total[0] = max(reported_total[0], int(total))
        _emit(progress, done, total)

    partial = destination.parent / f".{spec.name}.partial"
    if partial.exists():
        shutil.rmtree(partial, ignore_errors=True)
    _check_cancel(cancel)
    partial.mkdir(parents=True, exist_ok=True)
    _emit(progress, 0, spec.approx_bytes)
    download = downloader or _default_downloader
    try:
        download(spec, partial, _tracked_progress, cancel)
        _check_cancel(cancel)
        if not is_model_dir(partial):
            raise ModelInstallError(
                f"Download of {spec.name} finished but no model.bin/config.json "
                f"was found in {partial}"
            )
        if destination.exists():
            shutil.rmtree(destination)
        partial.replace(destination)
    except DownloadCancelled:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    except ModelInstallError:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(partial, ignore_errors=True)
        raise ModelInstallError(f"Could not install {spec.name}: {exc}") from exc
    _emit(progress, reported_total[0], reported_total[0])
    return destination


def verify_model(name: str, root: str | os.PathLike[str] | None = None) -> list[str]:
    """Return missing required files for an installed model (empty = OK)."""
    location = resolve_model(name, root=root)
    if not location.installed or location.local_path is None:
        return ["model.bin", "config.json"]
    return [
        filename
        for filename in MODEL_BIN_FILES
        if not (location.local_path / filename).is_file()
    ]


# ------------------------------------------------------------------- CLI
def _progress_printer(prefix: str) -> ProgressCallback:
    state = {"last": -1}

    def report(done: int, total: int) -> None:
        percent = int(done * 100 / total) if total else 0
        if percent == state["last"] and percent not in (0, 100):
            return
        state["last"] = percent
        sys.stderr.write(f"\r{prefix}: {percent:3d}% ({done}/{total} bytes)")
        if percent >= 100:
            sys.stderr.write("\n")
        sys.stderr.flush()

    return report


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audio-whisper-models",
        description=(
            "Install audio-whisper models for offline use. Downloading only "
            "happens through this explicit command, never while listening."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    list_parser = sub.add_parser("list", help="list known models")
    list_parser.add_argument("--json", action="store_true")

    recommend_parser = sub.add_parser(
        "recommend", help="show the recommended model for this machine"
    )
    recommend_parser.add_argument("--json", action="store_true")

    install_parser = sub.add_parser("install", help="download a model for offline use")
    install_parser.add_argument("name")
    install_parser.add_argument("--models-dir", default=None)
    install_parser.add_argument("--force", action="store_true")

    verify_parser = sub.add_parser("verify", help="check an installed model")
    verify_parser.add_argument("name")
    verify_parser.add_argument("--models-dir", default=None)
    verify_parser.add_argument("--json", action="store_true")

    where_parser = sub.add_parser("where", help="print model directories")
    where_parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "list":
        if args.json:
            print(json.dumps(registry_summary(), indent=2, ensure_ascii=False))
        else:
            for spec in list_models():
                state = "CT2" if spec.ct2 else "convert"
                print(
                    f"{spec.name:20s} {spec.display:48s} "
                    f"~{spec.approx_gib:4.1f} GiB  {state:7s}  {spec.license}"
                )
        return 0

    if args.command == "recommend":
        selection = recommend()
        if args.json:
            print(json.dumps(selection.as_dict(), indent=2))
        else:
            print(f"Model:        {selection.model}")
            print(f"Repository:   {selection.repo_id}")
            print(f"Device:       {selection.device}")
            print(f"Compute type: {selection.compute_type}")
            print(f"Why:          {selection.reason}")
            if selection.fallback_chain:
                print("Fallbacks:")
                for model, compute, device in selection.fallback_chain:
                    print(f"  - {model} {compute} on {device}")
        return 0

    if args.command == "install":
        try:
            path = install_model(
                args.name,
                root=args.models_dir,
                progress=_progress_printer(f"Downloading {args.name}"),
                force=args.force,
            )
        except ModelInstallError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"Installed {args.name} into {path}")
        return 0

    if args.command == "verify":
        missing = verify_model(args.name, root=args.models_dir)
        location = resolve_model(args.name, root=args.models_dir)
        payload = {
            "name": args.name,
            "installed": location.installed,
            "source": location.source,
            "path": str(location.local_path) if location.local_path else None,
            "missing": missing,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            if missing:
                print(f"{args.name}: NOT installed (missing {', '.join(missing)})")
            else:
                print(f"{args.name}: OK at {location.local_path} ({location.source})")
        return 0 if not missing else 1

    if args.command == "where":
        payload = {
            "user_models": str(models_root()),
            "bundled": [str(path) for path in bundled_roots()],
            "config": str(config_dir()),
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"User models: {payload['user_models']}")
            for path in payload["bundled"]:
                print(f"Bundled:     {path}")
            print(f"Config:      {payload['config']}")
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    return cli(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "APP_NAME",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_NAME",
    "DeviceInfo",
    "DownloadCancelled",
    "MODEL_NAMES",
    "MODEL_REGISTRY",
    "ModelError",
    "ModelInstallError",
    "ModelLocation",
    "ModelNotInstalledError",
    "ModelSelection",
    "ModelSpec",
    "bundled_roots",
    "cli",
    "config_dir",
    "detect_device",
    "get_spec",
    "install_model",
    "is_model_dir",
    "list_models",
    "main",
    "model_dir_for",
    "models_root",
    "normalise_model_name",
    "recommend",
    "registry_summary",
    "resolve_model",
    "select_default_model",
    "verify_model",
]
