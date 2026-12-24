"""Cross-platform system-audio (loopback) capture.

Linux captures PulseAudio/PipeWire monitor sources, preferring ``parec`` and
falling back to PortAudio (``sounddevice``).  Windows captures WASAPI loopback
through ``soundcard``.  Every platform-specific import is lazy, so importing
this module on either OS never pulls in the other OS's native libraries.

The GUI's microphone toggle is off by default; passing ``mic=False`` always
selects a loopback source.
"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

TARGET_SAMPLE_RATE = 16000
DEFAULT_DEVICE_LABEL = "System default loopback"
DEFAULT_MIC_LABEL = "System default microphone"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDevice:
    id: str | None
    name: str
    kind: str = "loopback"  # "loopback" or "microphone"
    is_default: bool = False

    @property
    def label(self) -> str:
        prefix = "Microphone" if self.kind == "microphone" else "Loopback"
        if self.is_default:
            return DEFAULT_DEVICE_LABEL if self.kind == "loopback" else DEFAULT_MIC_LABEL
        return f"{prefix}: {self.name}"


def _run(command: Sequence[str], timeout: float = 3.0) -> str:
    try:
        result = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout or ""


# --------------------------------------------------------------------- Linux
def _pactl_source_descriptions() -> dict[str, str]:
    output = _run(["pactl", "list", "sources"])
    descriptions: dict[str, str] = {}
    current: str | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("Name:"):
            current = line.split(":", 1)[1].strip()
        elif line.startswith("Description:") and current:
            descriptions[current] = line.split(":", 1)[1].strip()
            current = None
    return descriptions


def _linux_devices(include_microphones: bool) -> list[AudioDevice]:
    if not shutil.which("pactl"):
        return []
    output = _run(["pactl", "list", "short", "sources"])
    if not output.strip():
        return []
    default_sink = _run(["pactl", "get-default-sink"]).strip()
    default_monitor = f"{default_sink}.monitor" if default_sink else None
    descriptions = _pactl_source_descriptions()
    devices: list[AudioDevice] = []
    seen: set[str] = set()
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        name = fields[1].strip()
        if not name or name in seen:
            continue
        seen.add(name)
        is_monitor = name.endswith(".monitor")
        if not is_monitor and not include_microphones:
            continue
        devices.append(
            AudioDevice(
                id=name,
                name=descriptions.get(name, name),
                kind="loopback" if is_monitor else "microphone",
                is_default=bool(default_monitor and name == default_monitor),
            )
        )
    return devices


# ------------------------------------------------------------------- Windows
def _windows_devices(include_microphones: bool) -> list[AudioDevice]:
    try:
        import soundcard as sc  # type: ignore[import-not-found]
    except Exception:
        return []
    devices: list[AudioDevice] = []
    seen: set[str] = set()
    try:
        microphones = list(sc.all_microphones(include_loopback=True))
    except Exception:
        return []
    for microphone in microphones:
        try:
            name = str(microphone.name)
        except Exception:
            # Device *listing* only, never on the capture path: one unreadable
            # device name must not hide the remaining devices.  Debug-logged
            # (audit repair B) so it is never fully silent.
            logger.debug("Could not read a soundcard device name", exc_info=True)
            continue
        if not name or name in seen:
            continue
        is_loopback = bool(getattr(microphone, "isloopback", False))
        if not is_loopback and not include_microphones:
            continue
        seen.add(name)
        devices.append(
            AudioDevice(
                id=name,
                name=name,
                kind="loopback" if is_loopback else "microphone",
            )
        )
    return devices


def list_devices(include_microphones: bool = False) -> list[AudioDevice]:
    """List loopback devices with 'System default loopback' as the first item."""
    if sys.platform.startswith("linux"):
        detected = _linux_devices(include_microphones)
    elif sys.platform.startswith("win"):
        detected = _windows_devices(include_microphones)
    else:
        detected = []
    return [AudioDevice(id=None, name=DEFAULT_DEVICE_LABEL, kind="loopback", is_default=True)] + detected


def discover_default_monitor() -> str | None:
    """Return the PulseAudio/PipeWire monitor source for the default sink."""
    if not sys.platform.startswith("linux") or not shutil.which("pactl"):
        return None
    sink = _run(["pactl", "get-default-sink"]).strip()
    if sink:
        return f"{sink}.monitor"
    output = _run(["pactl", "list", "short", "sources"])
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) >= 2 and fields[1].strip().endswith(".monitor"):
            return fields[1].strip()
    return None


# ------------------------------------------------------------------ capture
class CaptureStream:
    sample_rate = TARGET_SAMPLE_RATE

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> "CaptureStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ParecCapture(CaptureStream):
    """PulseAudio/PipeWire capture through the ``parec`` command line tool."""

    def __init__(
        self,
        device: str | None = None,
        mic: bool = False,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        if not shutil.which("parec"):
            raise RuntimeError("parec is not installed (install pulseaudio-utils)")
        self.sample_rate = sample_rate
        if device:
            source = device
        elif mic:
            source = "@DEFAULT_SOURCE@"
        else:
            source = discover_default_monitor() or "@DEFAULT_MONITOR@"
        command = [
            "parec",
            "--format=s16le",
            f"--rate={sample_rate}",
            "--channels=1",
            "--latency-msec=100",
            f"--device={source}",
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start parec: {exc}") from exc
        self._lock = threading.Lock()
        self._closed = False

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        if self._closed or self._process.stdout is None:
            raise RuntimeError("Capture stream is closed")
        wanted = max(1, int(frames)) * 2
        chunks = bytearray()
        while len(chunks) < wanted:
            data = self._process.stdout.read(wanted - len(chunks))
            if not data:
                if self._process.poll() is not None:
                    raise RuntimeError(
                        "parec exited unexpectedly; check that PulseAudio/PipeWire "
                        "is running and the monitor source exists"
                    )
                break
            chunks.extend(data)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        samples = np.frombuffer(bytes(chunks), dtype="<i2").astype(np.float32)
        return samples / 32768.0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        process = self._process
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    process.kill()
        except Exception:
            # Best-effort cleanup only (audit repair B): the stream is already
            # closing, so this never masks an error from the capture path.
            logger.debug("parec cleanup failed", exc_info=True)


class SoundDeviceCapture(CaptureStream):
    """PortAudio fallback (also used on non-Linux platforms)."""

    def __init__(
        self,
        device: str | None = None,
        mic: bool = False,
        sample_rate: int = TARGET_SAMPLE_RATE,
        frames: int = 1600,
    ) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except Exception as exc:
            raise RuntimeError(
                "sounddevice/PortAudio is unavailable; install requirements.txt"
            ) from exc
        self.sample_rate = sample_rate
        if device:
            selected = device
        elif mic:
            selected = None
        else:
            selected = discover_default_monitor()
            if selected is None:
                raise RuntimeError(
                    "Could not find a PulseAudio/PipeWire monitor source. "
                    "Start PulseAudio/PipeWire or pick a loopback device."
                )
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._closed = False
        try:
            self._stream = sd.InputStream(
                device=selected,
                channels=1,
                samplerate=sample_rate,
                dtype="float32",
                blocksize=max(1, int(frames)),
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            raise RuntimeError(f"Could not open audio input {selected!r}: {exc}") from exc

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if self._closed:
            return
        try:
            self._queue.put_nowait(np.asarray(indata, dtype=np.float32).reshape(-1).copy())
        except queue.Full:
            pass

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Capture stream is closed")
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            # Best-effort cleanup only (audit repair B): the stream is already
            # closing, so this never masks an error from the capture path.
            logger.debug("PortAudio cleanup failed", exc_info=True)


class SoundCardCapture(CaptureStream):
    """Windows WASAPI loopback (or microphone) capture via ``soundcard``."""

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
                "soundcard is required for WASAPI loopback on Windows"
            ) from exc
        self.sample_rate = sample_rate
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
            self._recorder = microphone.recorder(
                samplerate=sample_rate,
                channels=1,
                blocksize=max(1, int(frames)),
            )
        except Exception as exc:
            raise RuntimeError(f"Could not open WASAPI loopback: {exc}") from exc
        self._closed = False

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Capture stream is closed")
        try:
            data = self._recorder.record(numframes=max(1, int(frames)))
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
        recorder = getattr(self, "_recorder", None)
        for name in ("__exit__", "close"):
            method = getattr(recorder, name, None)
            if method is None:
                continue
            try:
                if name == "__exit__":
                    method(None, None, None)
                else:
                    method()
            except Exception:
                # Best-effort cleanup only (audit repair B): the stream is
                # already closing, so this never masks an error from the
                # capture path.
                logger.debug("WASAPI cleanup failed", exc_info=True)
            break


class FakeCapture(CaptureStream):
    """Deterministic capture source for unit tests (no audio hardware)."""

    def __init__(
        self,
        chunks: Iterable[np.ndarray] | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunks = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in (chunks or [])]
        self.index = 0
        self.closed = False

    def read(self, frames: int = 1600, timeout: float | None = 2.0) -> np.ndarray:
        if self.closed:
            raise RuntimeError("Capture stream is closed")
        if self.index >= len(self.chunks):
            return np.zeros(max(1, frames), dtype=np.float32)
        chunk = self.chunks[self.index]
        self.index += 1
        return chunk

    def close(self) -> None:
        self.closed = True


def create_capture(
    device: str | None = None,
    mic: bool = False,
    sample_rate: int = TARGET_SAMPLE_RATE,
    frames: int = 1600,
) -> CaptureStream:
    """Create the best available capture stream for this OS."""
    if sys.platform.startswith("linux"):
        if shutil.which("parec"):
            try:
                return ParecCapture(device=device, mic=mic, sample_rate=sample_rate)
            except RuntimeError:
                if device is not None:
                    raise
        return SoundDeviceCapture(
            device=device, mic=mic, sample_rate=sample_rate, frames=frames
        )
    if sys.platform.startswith("win"):
        return SoundCardCapture(
            device=device, mic=mic, sample_rate=sample_rate, frames=frames
        )
    return SoundDeviceCapture(
        device=device, mic=mic, sample_rate=sample_rate, frames=frames
    )


def resample_audio(
    samples: np.ndarray, source_rate: int, target_rate: int = TARGET_SAMPLE_RATE
) -> np.ndarray:
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or data.size == 0:
        return data
    target_length = max(1, int(round(data.size * target_rate / float(source_rate))))
    source_positions = np.linspace(0.0, 1.0, num=data.size, endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, data).astype(np.float32)


class AudioChunker:
    """Accumulate 16 kHz mono samples into fixed-size transcription windows."""

    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        chunk_seconds: float = 4.0,
        min_flush_seconds: float = 0.4,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, int(round(sample_rate * chunk_seconds)))
        self.min_flush_samples = max(1, int(round(sample_rate * min_flush_seconds)))
        self._buffer = np.zeros(0, dtype=np.float32)

    @property
    def buffered_samples(self) -> int:
        return int(self._buffer.size)

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        incoming = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if incoming.size:
            self._buffer = np.concatenate((self._buffer, incoming))
        completed: list[np.ndarray] = []
        while self._buffer.size >= self.chunk_samples:
            completed.append(self._buffer[: self.chunk_samples].copy())
            self._buffer = self._buffer[self.chunk_samples :]
        return completed

    def flush(self) -> list[np.ndarray]:
        if self._buffer.size >= self.min_flush_samples:
            chunk = self._buffer.copy()
            self._buffer = np.zeros(0, dtype=np.float32)
            return [chunk]
        self._buffer = np.zeros(0, dtype=np.float32)
        return []

    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)


__all__ = [
    "AudioChunker",
    "AudioDevice",
    "CaptureStream",
    "DEFAULT_DEVICE_LABEL",
    "DEFAULT_MIC_LABEL",
    "FakeCapture",
    "ParecCapture",
    "SoundCardCapture",
    "SoundDeviceCapture",
    "TARGET_SAMPLE_RATE",
    "create_capture",
    "discover_default_monitor",
    "list_devices",
    "resample_audio",
]
