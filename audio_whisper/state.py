"""Qt-free listening state machine for audio-whisper v2.

The GUI never claims to be listening just because a button was pressed.  The
machine can only enter :attr:`ListeningState.LISTENING` after the model has
finished loading **and** the audio device has opened **and** at least one audio
chunk has arrived.  Every failure ends in :attr:`ListeningState.IDLE` while the
error text is retained for display.

This module has no Qt or audio imports so it can be unit tested headlessly and
reused by the CLI/benchmark.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable


class ListeningState(str, Enum):
    """States shown to the user."""

    IDLE = "idle"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    OPENING_DEVICE = "opening_device"
    LISTENING = "listening"
    ERROR = "error"
    STOPPING = "stopping"


# Transitions that keep the UI honest.  ERROR may be entered from anywhere and
# immediately returns the machine to IDLE after the message is delivered.
_ALLOWED: dict[ListeningState, frozenset[ListeningState]] = {
    ListeningState.IDLE: frozenset(
        {
            ListeningState.DOWNLOADING,
            ListeningState.LOADING,
            ListeningState.OPENING_DEVICE,
            ListeningState.ERROR,
        }
    ),
    ListeningState.DOWNLOADING: frozenset(
        {ListeningState.LOADING, ListeningState.IDLE, ListeningState.ERROR}
    ),
    ListeningState.LOADING: frozenset(
        {ListeningState.OPENING_DEVICE, ListeningState.IDLE, ListeningState.ERROR}
    ),
    ListeningState.OPENING_DEVICE: frozenset(
        {ListeningState.LISTENING, ListeningState.IDLE, ListeningState.ERROR}
    ),
    ListeningState.LISTENING: frozenset(
        {ListeningState.STOPPING, ListeningState.IDLE, ListeningState.ERROR}
    ),
    ListeningState.STOPPING: frozenset({ListeningState.IDLE, ListeningState.ERROR}),
    ListeningState.ERROR: frozenset({ListeningState.IDLE}),
}

DOWNLOADING_TEMPLATE = "Downloading model {model}"
LOADING_TEMPLATE = "Loading model {model}"
LISTENING_TEMPLATE = "Listening..."
ERROR_TEMPLATE = "Error: {message}"


def format_bytes(value: int | float | None) -> str:
    """Human readable byte count (used by the GUI progress label)."""
    if value is None:
        return "?"
    size = float(max(0, int(value)))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TiB"


@dataclass(frozen=True)
class StateUpdate:
    """Immutable snapshot emitted on every transition/progress event."""

    state: ListeningState
    message: str
    model: str | None = None
    bytes_done: int = 0
    bytes_total: int | None = None
    error: str | None = None

    @property
    def percent(self) -> int | None:
        if not self.bytes_total or self.bytes_total <= 0:
            return None
        return max(0, min(100, int(self.bytes_done * 100 / self.bytes_total)))


Listener = Callable[[StateUpdate], None]


class TransitionError(RuntimeError):
    """Raised when an illegal state transition is requested."""


@dataclass
class ListeningStateMachine:
    """Small, testable state machine shared by the GUI and the worker.

    ``listeners`` are called synchronously with a :class:`StateUpdate`; the GUI
    bridges them to Qt signals.  ``cancel_event`` is shared with the downloader
    so the Cancel button stops the transfer without touching Qt.
    """

    listeners: list[Listener] = field(default_factory=list)
    clock: Callable[[], float] = field(default=__import__("time").monotonic)
    state: ListeningState = ListeningState.IDLE
    model: str | None = None
    last_error: str | None = None
    bytes_done: int = 0
    bytes_total: int | None = None
    started_at: float | None = None
    listening_since: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    # ------------------------------------------------------------- listeners
    def add_listener(self, listener: Listener) -> None:
        self.listeners.append(listener)

    def remove_listener(self, listener: Listener) -> None:
        if listener in self.listeners:
            self.listeners.remove(listener)

    def _emit(self) -> StateUpdate:
        update = self.snapshot()
        for listener in list(self.listeners):
            listener(update)
        return update

    def snapshot(self) -> StateUpdate:
        return StateUpdate(
            state=self.state,
            message=self.message(),
            model=self.model,
            bytes_done=self.bytes_done,
            bytes_total=self.bytes_total,
            error=self.last_error,
        )

    def message(self) -> str:
        if self.state is ListeningState.DOWNLOADING:
            return DOWNLOADING_TEMPLATE.format(model=self.model or "")
        if self.state is ListeningState.LOADING:
            return LOADING_TEMPLATE.format(model=self.model or "")
        if self.state is ListeningState.OPENING_DEVICE:
            return f"Opening audio device for {self.model or 'model'}"
        if self.state is ListeningState.LISTENING:
            return LISTENING_TEMPLATE
        if self.state is ListeningState.ERROR:
            return ERROR_TEMPLATE.format(message=self.last_error or "unknown error")
        if self.state is ListeningState.STOPPING:
            return "Stopping"
        return "Idle"

    # ----------------------------------------------------------- transitions
    def _transition(self, target: ListeningState) -> None:
        if target is self.state:
            return
        if target not in _ALLOWED[self.state]:
            raise TransitionError(
                f"cannot go from {self.state.value} to {target.value}"
            )
        self.state = target
        if target is ListeningState.LISTENING:
            self.listening_since = self.clock()
        if target is ListeningState.IDLE:
            self.started_at = None
            self.listening_since = None
        if target in (ListeningState.DOWNLOADING, ListeningState.LOADING):
            self.started_at = self.clock()

    def begin_download(self, model: str) -> StateUpdate:
        self.model = model
        self.last_error = None
        self.bytes_done = 0
        self.bytes_total = None
        self.cancel_event = threading.Event()
        self._transition(ListeningState.DOWNLOADING)
        return self._emit()

    def update_progress(
        self, bytes_done: int, bytes_total: int | None = None
    ) -> StateUpdate:
        self.bytes_done = max(0, int(bytes_done))
        if bytes_total is not None and bytes_total > 0:
            self.bytes_total = int(bytes_total)
        return self._emit()

    def downloading_finished(self) -> StateUpdate:
        self._transition(ListeningState.LOADING)
        self.bytes_done = self.bytes_total or self.bytes_done
        return self._emit()

    def begin_loading(self, model: str | None = None) -> StateUpdate:
        if model:
            self.model = model
        self.last_error = None
        if self.state is ListeningState.IDLE:
            self._transition(ListeningState.LOADING)
        elif self.state is ListeningState.DOWNLOADING:
            self._transition(ListeningState.LOADING)
        return self._emit()

    def device_opened(self) -> StateUpdate:
        self._transition(ListeningState.OPENING_DEVICE)
        return self._emit()

    def first_chunk(self) -> StateUpdate:
        """Only a real audio chunk may move the UI to LISTENING."""
        self._transition(ListeningState.LISTENING)
        return self._emit()

    def cancel(self) -> bool:
        if self.state is not ListeningState.DOWNLOADING:
            return False
        self.cancel_event.set()
        return True

    def cancelled(self) -> StateUpdate:
        self._transition(ListeningState.IDLE)
        self.last_error = None
        self.bytes_done = 0
        return self._emit()

    def stop(self) -> StateUpdate:
        if self.state is ListeningState.LISTENING:
            self._transition(ListeningState.STOPPING)
        elif self.state in (
            ListeningState.LOADING,
            ListeningState.OPENING_DEVICE,
            ListeningState.DOWNLOADING,
        ):
            self.cancel_event.set()
        self._emit()
        self._transition(ListeningState.IDLE)
        return self._emit()

    def fail(self, message: str, *, return_to_idle: bool = True) -> StateUpdate:
        """Surface an error visibly, then return the UI to idle."""
        self.last_error = str(message).strip() or "unknown error"
        previous = self.state
        if previous is not ListeningState.ERROR:
            # ERROR is reachable from every state; bypass the transition table
            # for the terminal state so a half-open device cannot wedge the UI.
            self.state = ListeningState.ERROR
        self._emit()
        if return_to_idle:
            self.state = ListeningState.IDLE
            self.started_at = None
            self.listening_since = None
            self._emit()
        return self.snapshot()

    def reset(self) -> StateUpdate:
        self.state = ListeningState.IDLE
        self.model = None
        self.last_error = None
        self.bytes_done = 0
        self.bytes_total = None
        self.started_at = None
        self.listening_since = None
        return self._emit()

    # ------------------------------------------------------------- helpers
    @property
    def is_busy(self) -> bool:
        return self.state in (
            ListeningState.DOWNLOADING,
            ListeningState.LOADING,
            ListeningState.OPENING_DEVICE,
            ListeningState.STOPPING,
        )

    @property
    def can_listen(self) -> bool:
        return self.state is ListeningState.LISTENING

    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return max(0.0, self.clock() - self.started_at)


__all__ = [
    "DOWNLOADING_TEMPLATE",
    "ERROR_TEMPLATE",
    "LISTENING_TEMPLATE",
    "LOADING_TEMPLATE",
    "ListeningState",
    "ListeningStateMachine",
    "StateUpdate",
    "TransitionError",
    "format_bytes",
]
