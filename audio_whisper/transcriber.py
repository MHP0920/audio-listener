"""faster-whisper wrapper with lazy imports and CPU/GPU selection."""

from __future__ import annotations

import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import gpu_setup

DEFAULT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
TARGET_SAMPLE_RATE = 16000

MODEL_ALIASES: dict[str, str] = {
    "large-v3-turbo": DEFAULT_MODEL,
    "turbo": DEFAULT_MODEL,
    "large-v3": "large-v3",
    "large": "large-v3",
    "medium": "medium",
    "small": "small",
    "base": "base",
    "tiny": "tiny",
    "distil-large-v3": "distil-large-v3",
}

# (label, model id/path) shown in the GUI.  The combo is editable so a local
# pre-installed CTranslate2 directory can also be entered.
MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("Large v3 Turbo (default)", DEFAULT_MODEL),
    ("Large v3", "large-v3"),
    ("Distil Large v3", "distil-large-v3"),
    ("Medium", "medium"),
    ("Small", "small"),
    ("Base", "base"),
    ("Tiny", "tiny"),
)

DEVICE_CHOICES: tuple[tuple[str, str], ...] = (
    ("CPU (int8)", "cpu"),
    ("GPU / CUDA (auto)", "cuda"),
)


def device_label(
    device: str,
    compute_type: str | None = None,
    device_index: int = 0,
    gpus: Sequence[gpu_setup.GpuInfo] | None = None,
) -> str:
    """Human label built from the GPU profile's chosen compute type.

    No hard-coded ``float16`` and no hard-coded profile: when the compute type
    is unknown, the real card is detected through :mod:`gpu_setup` for
    *device_index* and its profile/capability pick the type via
    ``choose_compute_type`` (Pascal/Maxwell → ``int8_float32``, modern cards →
    ``int8_float16``, no GPU or a failed ``nvidia-smi`` → a CPU label).
    """
    name = (device or "cpu").strip().lower()
    if not name.startswith("cuda"):
        return "CPU (int8)"
    chosen = (compute_type or "").strip().lower()
    if not chosen or chosen in {"auto", "default"}:
        devices = list(gpus) if gpus is not None else gpu_setup.detect_gpus()
        info = devices[device_index] if 0 <= device_index < len(devices) else None
        if info is None:
            return "CPU (int8)"
        profile = gpu_setup.profile_for_gpu(info)
        supported = info.supported_compute_types or None
        chosen = gpu_setup.choose_compute_type(
            profile, gpu_setup.AUTO, supported, info.compute_cap
        )
    return f"GPU / CUDA ({chosen})"


class TranscriberError(RuntimeError):
    """Raised when faster-whisper or the selected device/model is unusable."""


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


def resolve_model(model_name: str | None) -> str:
    """Map GUI aliases to faster-whisper model names, preserving local paths."""
    if not model_name:
        return DEFAULT_MODEL
    name = str(model_name).strip()
    if not name:
        return DEFAULT_MODEL
    expanded = Path(os.path.expanduser(name))
    if expanded.exists():
        return str(expanded)
    return MODEL_ALIASES.get(name.lower(), name)


def compute_type_for(device: str) -> str:
    return "float16" if str(device).lower().startswith("cuda") else "int8"


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    duration = samples.size / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def load_wav(path: str | os.PathLike[str]) -> np.ndarray:
    """Read a PCM WAV file as mono float32 at 16 kHz."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())

    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        bytes_data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = (
            bytes_data[:, 0].astype(np.int32)
            | (bytes_data[:, 1].astype(np.int32) << 8)
            | (bytes_data[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        data = values.astype(np.float32) / float(1 << 23)
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise TranscriberError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return _resample(data, sample_rate, TARGET_SAMPLE_RATE)


class Transcriber:
    """Thin, testable wrapper around :class:`faster_whisper.WhisperModel`."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        language: str = "vi",
        compute_type: str | None = None,
        download_root: str | None = None,
        cpu_threads: int = 0,
    ) -> None:
        self.model_name = resolve_model(model_name)
        self.device = (device or "cpu").strip().lower()
        self.language = (language or "vi").strip() or "vi"
        self.compute_type = compute_type or compute_type_for(self.device)
        self.download_root = download_root
        self.cpu_threads = int(cpu_threads or 0)
        self._model = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model explicitly (used to show 'Loading model' first)."""
        self._load_model()

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - depends on install
            raise TranscriberError(
                "faster-whisper is not installed. Install requirements.txt "
                "and make sure ctranslate2 is available for this Python version."
            ) from exc

        kwargs: dict[str, object] = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.download_root:
            kwargs["download_root"] = self.download_root
        if self.cpu_threads > 0:
            kwargs["cpu_threads"] = self.cpu_threads
        try:
            self._model = WhisperModel(self.model_name, **kwargs)
        except Exception as exc:
            hint = ""
            if self.device.startswith("cuda"):
                hint = (
                    " CUDA is unavailable or cuDNN/cuBLAS libraries are missing; "
                    "select CPU in the GUI or install the NVIDIA runtime."
                )
            raise TranscriberError(
                f"Could not load model '{self.model_name}' on {self.device} "
                f"({self.compute_type}): {exc}.{hint}"
            ) from exc
        return self._model

    def transcribe(
        self,
        audio: str | os.PathLike[str] | np.ndarray,
        language: str | None = None,
        vad_filter: bool = True,
        beam_size: int = 5,
    ) -> list[TranscriptSegment]:
        """Transcribe a WAV path or a mono float32 16 kHz numpy array."""
        if isinstance(audio, (str, os.PathLike)):
            samples = load_wav(audio)
        else:
            samples = np.asarray(audio, dtype=np.float32)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
            samples = np.nan_to_num(samples.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
            samples = np.clip(samples, -1.0, 1.0).astype(np.float32)
        if samples.size == 0:
            return []

        model = self._load_model()
        try:
            segments, _info = model.transcribe(
                samples,
                language=language or self.language,
                vad_filter=vad_filter,
                beam_size=beam_size,
            )
            return [
                TranscriptSegment(
                    start=float(getattr(segment, "start", 0.0)),
                    end=float(getattr(segment, "end", 0.0)),
                    text=str(getattr(segment, "text", "")).strip(),
                )
                for segment in segments
                if str(getattr(segment, "text", "")).strip()
            ]
        except Exception as exc:
            raise TranscriberError(
                f"Transcription failed with model '{self.model_name}' on "
                f"{self.device}: {exc}"
            ) from exc

    def transcribe_text(self, audio, **kwargs) -> str:
        return " ".join(segment.text for segment in self.transcribe(audio, **kwargs)).strip()

    def segments_text(self, segments: Sequence[TranscriptSegment]) -> str:
        return " ".join(segment.text for segment in segments).strip()


__all__ = [
    "DEFAULT_MODEL",
    "DEVICE_CHOICES",
    "MODEL_ALIASES",
    "MODEL_CHOICES",
    "TARGET_SAMPLE_RATE",
    "Transcriber",
    "TranscriberError",
    "TranscriptSegment",
    "compute_type_for",
    "device_label",
    "load_wav",
    "resolve_model",
]
