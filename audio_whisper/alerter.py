"""Alerting: desktop notification plus a bundled bell, at most 3 rings.

The alerter is deliberately free of GUI imports so it can be unit tested on a
headless machine.  A player and a notifier can be injected; production code
uses :class:`BellPlayer` (paplay/aplay/winsound) and *plyer*.

Mission E wiring: alerts are dispatched only from deduplicated runtime
detections carrying a ``two_streams`` source label (loopback/mic); the shared
``feedback`` store, ``cascade`` stage metrics and ``multihyp``/``calibration``
flags are consumed by ``runtime.MissionERuntime``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional, Protocol

MAX_RINGS = 3
DEFAULT_RING_INTERVAL = 0.75
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_BELL_PATH = ASSETS_DIR / "bell.wav"


class Player(Protocol):  # pragma: no cover - structural typing only
    def play(self, path: str | os.PathLike[str]) -> None: ...

    def stop(self) -> None: ...


class BellPlayer:
    """Small cross-platform sound player using OS utilities.

    Linux uses ``paplay`` (PulseAudio/PipeWire) with an ``aplay`` fallback.
    Windows uses :mod:`winsound`.  Failures are swallowed: a missing sound
    server must never crash the application.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen[bytes]] = None

    def play(self, path: str | os.PathLike[str]) -> None:
        target = str(path)
        if not Path(target).is_file():
            return
        if sys.platform.startswith("win"):
            self._play_windows(target, loop=False)
            return
        command: list[str] | None = None
        if shutil.which("paplay"):
            command = ["paplay", target]
        elif shutil.which("aplay"):
            command = ["aplay", "-q", target]
        if command is None:
            return
        with self._lock:
            self._stop_locked()
            try:
                self._process = subprocess.Popen(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                self._process = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
        if sys.platform.startswith("win"):
            self._play_windows(None, loop=False, purge=True)

    def _stop_locked(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()
        except Exception:
            pass

    @staticmethod
    def _play_windows(
        target: str | None, loop: bool = False, purge: bool = False
    ) -> None:
        try:
            import winsound  # type: ignore[import-not-found]
        except Exception:
            return
        try:
            if purge or target is None:
                winsound.PlaySound(None, winsound.SND_PURGE)  # type: ignore[attr-defined]
                return
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC  # type: ignore[attr-defined]
            if loop:
                flags |= winsound.SND_LOOP  # type: ignore[attr-defined]
            winsound.PlaySound(target, flags)  # type: ignore[attr-defined]
        except Exception:
            pass


def _default_notifier(title: str, message: str) -> None:
    """Send a desktop notification through plyer; ignore all failures."""
    try:
        from plyer import notification  # type: ignore[import-not-found]

        notification.notify(
            title=title,
            message=message,
            app_name="audio-whisper",
            timeout=5,
        )
    except Exception:
        pass


class Alerter:
    """Ring the bell up to ``max_rings`` times per detection event.

    ``ring()`` is synchronous and intended for worker threads and tests.
    ``alert_async()`` sends the notification immediately and starts a daemon
    thread for the bell so the GUI stays responsive.  ``stop()`` interrupts
    waiting between rings and stops the current playback.
    """

    def __init__(
        self,
        bell_path: str | os.PathLike[str] | None = None,
        player: Player | None = None,
        notifier: Callable[[str, str], None] | None = None,
        max_rings: int = MAX_RINGS,
        ring_interval: float = DEFAULT_RING_INTERVAL,
        title: str = "audio-whisper",
    ) -> None:
        self.bell_path = Path(bell_path) if bell_path else DEFAULT_BELL_PATH
        self._player: Player = player if player is not None else BellPlayer()
        self._notifier = notifier if notifier is not None else _default_notifier
        self.max_rings = max(1, int(max_rings))
        self.ring_interval = max(0.0, float(ring_interval))
        self.title = title
        self._lock = threading.RLock()
        self._muted = False
        self._current_stop: threading.Event | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ state
    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def mute(self) -> None:
        self.stop(mute=True)

    def unmute(self) -> None:
        with self._lock:
            self._muted = False

    def stop(self, mute: bool = False) -> None:
        """Stop the current detection event immediately."""
        with self._lock:
            if mute:
                self._muted = True
            event = self._current_stop
            if event is not None:
                event.set()
        try:
            self._player.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ alert
    def _notify(self, keyword: str, text: str, similarity: float | None) -> None:
        score = f" ({similarity:.0%})" if similarity is not None else ""
        message = f"Phát hiện từ khóa: {keyword}{score}"
        if text:
            message += f"\n{text[:200]}"
        try:
            self._notifier(self.title, message)
        except Exception:
            pass

    def ring(
        self,
        keyword: str,
        text: str = "",
        similarity: float | None = None,
    ) -> int:
        """Notify and ring synchronously.  Returns the number of rings started."""
        if self.muted:
            return 0
        self._notify(keyword, text, similarity)
        with self._lock:
            previous = self._current_stop
            event = threading.Event()
            self._current_stop = event
        if previous is not None:
            previous.set()
        return self._ring_loop(event)

    def alert_async(
        self,
        keyword: str,
        text: str = "",
        similarity: float | None = None,
    ) -> threading.Thread | None:
        """Notify now and ring in a daemon thread."""
        if self.muted:
            return None
        self._notify(keyword, text, similarity)
        with self._lock:
            previous = self._current_stop
            event = threading.Event()
            self._current_stop = event
            if previous is not None:
                previous.set()
            thread = threading.Thread(
                target=self._ring_loop,
                args=(event,),
                name="audio-whisper-bell",
                daemon=True,
            )
            self._thread = thread
        thread.start()
        return thread

    def _ring_loop(self, event: threading.Event) -> int:
        rings = 0
        for index in range(self.max_rings):
            if event.is_set() or self.muted:
                break
            try:
                self._player.play(self.bell_path)
            except Exception:
                # A broken audio backend must not break transcription/alerts.
                pass
            rings += 1
            if index == self.max_rings - 1:
                break
            if self.ring_interval > 0 and event.wait(self.ring_interval):
                break
        return rings

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the current asynchronous ring thread (useful for tests)."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)


__all__ = [
    "Alerter",
    "BellPlayer",
    "DEFAULT_BELL_PATH",
    "DEFAULT_RING_INTERVAL",
    "MAX_RINGS",
]
