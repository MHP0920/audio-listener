"""Cross-platform capture with a backend chosen strictly by ``sys.platform``.

v11 regression fixes (real-world Pop!_OS report):

* The backend is selected **only** from ``sys.platform`` — Linux uses the
  PulseAudio/PipeWire monitor source and never imports or opens WASAPI
  (``soundcard``); Windows uses WASAPI loopback and never touches PulseAudio.
* Device ids are backend specific.  A stale/unknown saved device id (for
  example a Windows ``Headphones (SOUNDPEATS Air5 Pro)`` id reused on Linux)
  is logged and replaced by the system default instead of failing to open.
* The ``soundcard`` recorder is explicitly ``__enter__``-ed after creation
  (soundcard only allocates its internal ``_pending_chunk`` in
  ``__enter__``), and every wrapper attribute is initialised in ``__init__``
  so ``read()``/``close()`` can never hit an attribute-before-assignment
  ``AttributeError`` on a half-built capture.

Platform-specific imports stay lazy, so importing this module on either OS
never pulls in the other OS's native libraries.
"""

from __future__ import annotations

import logging
import shutil
import sys

import numpy as np

from .audio_capture import (
    TARGET_SAMPLE_RATE,
    AudioChunker,
    AudioDevice,
    CaptureStream,
    FakeCapture,
    ParecCapture,
    SoundDeviceCapture,
    discover_default_monitor,
    list_devices,
)

logger = logging.getLogger(__name__)


def active_backend() -> str:
    """Name the capture backend chosen strictly by ``sys.platform``."""
    if sys.platform.startswith("linux"):
        return "pulse"
    if sys.platform.startswith("win"):
        return "wasapi"
    return "portaudio"


def resolve_device(device_id: str | None, mic: bool = False) -> str | None:
    """Validate a saved device id against the **active** backend.

    Returns the id when the active backend lists it, or ``None`` (the system
    default) when the id is unknown/stale, with a logged warning instead of an
    open failure.
    """
    if device_id is None:
        return None
    for device in list_devices(include_microphones=mic):
        if device.id == device_id:
            return device_id
    logger.warning(
        "Saved device id %r is not available for backend %r; "
        "falling back to the system default",
        device_id,
        active_backend(),
    )
    return None


class WasapiLoopbackCapture(CaptureStream):
    """Windows WASAPI loopback (or microphone) capture via ``soundcard``.

    Unlike the v1 wrapper this class enters the soundcard recorder right after
    creating it and fully initialises every attribute in ``__init__``.
    """

    def __init__(
        self,
        device: str | None = None,
        mic: bool = False,
        sample_rate: int = TARGET_SAMPLE_RATE,
        frames: int = 1600,
    ) -> None:
        try:
            import soundcard as sc  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "soundcard is required for WASAPI capture on Windows; "
                "install requirements.txt"
            ) from exc
        # Initialise every attribute read later BEFORE anything can fail, so a
        # half-built object never raises AttributeError on read()/close().
        self.sample_rate = sample_rate
        self._recorder = None
        self._closed = False
        try:
            if mic:
                microphone = (
                    sc.get_microphone(device, include_loopback=False)
                    if device
                    else sc.default_microphone()
                )
            elif device:
                microphone = sc.get_microphone(device, include_loopback=True)
            else:
                speaker = sc.default_speaker()
                microphone = sc.get_microphone(
                    str(speaker.name), include_loopback=True
                )
            recorder = microphone.recorder(
                samplerate=sample_rate,
                channels=1,
                blocksize=max(1, int(frames)),
            )
            # soundcard allocates its internal _pending_chunk only in
            # __enter__; without this the first record() raises
            # AttributeError("_Recorder" object has no attribute
            # "_pending_chunk").
            recorder.__enter__()
            self._recorder = recorder
        except Exception as exc:
            self._closed = True
            raise RuntimeError(
                f"Could not open WASAPI capture ({active_backend()}): {exc}"
            ) from exc

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        recorder = self._recorder
        if self._closed or recorder is None:
            raise RuntimeError("Capture stream is closed")
        try:
            data = recorder.record(numframes=max(1, int(frames)))
        except Exception as exc:
            raise RuntimeError(f"WASAPI read failed: {exc}") from exc
        samples = np.asarray(data, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return samples.reshape(-1)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        recorder = self._recorder
        self._recorder = None
        if recorder is None:
            return
        exit_method = getattr(recorder, "__exit__", None)
        if exit_method is not None:
            try:
                exit_method(None, None, None)
            except Exception:
                pass


def create_capture(
    device: str | None = None,
    mic: bool = False,
    sample_rate: int = TARGET_SAMPLE_RATE,
    frames: int = 1600,
) -> CaptureStream:
    """Create the capture stream for the backend chosen by ``sys.platform``.

    An unknown/stale ``device`` id falls back to the system default (logged
    warning) instead of failing to open.
    """
    resolved = resolve_device(device, mic=mic)
    backend = active_backend()
    if backend == "wasapi":
        return WasapiLoopbackCapture(
            device=resolved, mic=mic, sample_rate=sample_rate, frames=frames
        )
    if backend == "pulse":
        if shutil.which("parec"):
            try:
                return ParecCapture(
                    device=resolved, mic=mic, sample_rate=sample_rate
                )
            except RuntimeError:
                if resolved is not None:
                    raise
        return SoundDeviceCapture(
            device=resolved, mic=mic, sample_rate=sample_rate, frames=frames
        )
    return SoundDeviceCapture(
        device=resolved, mic=mic, sample_rate=sample_rate, frames=frames
    )


__all__ = [
    "AudioChunker",
    "AudioDevice",
    "CaptureStream",
    "FakeCapture",
    "ParecCapture",
    "SoundDeviceCapture",
    "TARGET_SAMPLE_RATE",
    "WasapiLoopbackCapture",
    "active_backend",
    "create_capture",
    "discover_default_monitor",
    "list_devices",
    "resolve_device",
]
