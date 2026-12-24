"""Virtual sound card support for routing Zoom/Meet audio into audio-whisper.

Linux (PulseAudio and PipeWire's pulse compatibility) uses a ``module-null-sink``
named :data:`DEFAULT_CARD_NAME`.  The app records from the sink's
``.monitor`` source while the user hears nothing; an optional monitor
passthrough is **off by default**.

Windows cannot ship a signed virtual driver.  This module only *detects*
VB-CABLE/VoiceMeeter and gives the user legitimate setup guidance and the
official VB-CABLE link; it never bundles or downloads a driver.

Every command runner is injectable, so unit tests use mocked ``pactl`` output
and never touch the machine's audio server.  Platform dispatch uses
``sys.platform`` only.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, Sequence

DEFAULT_CARD_NAME = "AudioWhisper_Virtual"
DEFAULT_DESCRIPTION = "AudioWhisper Virtual"
MONITOR_SUFFIX = ".monitor"
VB_CABLE_URL = "https://vb-audio.com/Cable/"
VB_CABLE_LICENSE_NOTE = (
    "VB-CABLE is donationware (see its licence). It is not bundled or "
    "downloaded by audio-whisper; install it yourself from the official site."
)
PASSTHROUGH_OFF_WARNING = (
    "Silent capture is the default: the virtual sink is not connected to your "
    "speakers, so meeting audio is transcribed without being played back."
)


class VirtualAudioError(RuntimeError):
    """Virtual card operation failed."""


class UnsupportedPlatformError(VirtualAudioError):
    """Virtual audio is unavailable on this platform."""


@dataclass(frozen=True)
class CommandResult:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class CommandRunner(Protocol):
    def run(
        self, args: Sequence[str], timeout: float = 5.0
    ) -> CommandResult: ...


class SubprocessRunner:
    """Run commands without a shell; never raises for a non-zero exit."""

    def run(
        self, args: Sequence[str], timeout: float = 5.0
    ) -> CommandResult:
        try:
            result = subprocess.run(
                list(args),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return CommandResult(returncode=127, stderr=str(exc))
        return CommandResult(
            returncode=int(result.returncode),
            stdout=result.stdout or "",
            stderr=result.stderr or "",
        )


@dataclass
class VirtualCard:
    name: str = DEFAULT_CARD_NAME
    sink_name: str = DEFAULT_CARD_NAME
    monitor_source: str = DEFAULT_CARD_NAME + MONITOR_SUFFIX
    module_id: int | None = None
    backend: str = "pipewire-pulse"
    description: str = DEFAULT_DESCRIPTION
    created: bool = True
    passthrough: bool = False
    passthrough_module_id: int | None = None

    @property
    def label(self) -> str:
        state = "created" if self.created else "already present"
        return f"{self.sink_name} ({state})"


@dataclass(frozen=True)
class VirtualAudioStatus:
    supported: bool
    backend: str
    created: bool = False
    sink_name: str = DEFAULT_CARD_NAME
    monitor_source: str | None = None
    cables: tuple[str, ...] = ()
    message: str = ""
    guidance: str = ""
    passthrough: bool = False


# --------------------------------------------------------------- Linux
def pactl_available(runner: CommandRunner | None = None) -> bool:
    runner = runner or SubprocessRunner()
    if runner is SubprocessRunner and not shutil.which("pactl"):
        return False
    return runner.run(["pactl", "info"], timeout=3.0).ok


def _parse_short_list(text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append([field.strip() for field in line.split("\t")])
    return rows


def list_linux_sinks(runner: CommandRunner | None = None) -> list[str]:
    runner = runner or SubprocessRunner()
    result = runner.run(["pactl", "list", "short", "sinks"])
    if not result.ok:
        return []
    sinks: list[str] = []
    for fields in _parse_short_list(result.stdout):
        if len(fields) >= 2 and fields[1] and fields[1] not in sinks:
            sinks.append(fields[1])
    return sinks


def find_module_id(
    sink_name: str, runner: CommandRunner | None = None
) -> int | None:
    """Find the module-null-sink id whose ``sink_name=`` matches."""
    runner = runner or SubprocessRunner()
    result = runner.run(["pactl", "list", "short", "modules"])
    if not result.ok:
        return None
    for fields in _parse_short_list(result.stdout):
        if len(fields) < 3:
            continue
        module_name, arguments = fields[1], " ".join(fields[2:])
        if module_name != "module-null-sink":
            continue
        if f"sink_name={sink_name}" in arguments:
            try:
                return int(fields[0])
            except ValueError:
                continue
    return None


def create_linux_null_sink(
    name: str = DEFAULT_CARD_NAME,
    *,
    runner: CommandRunner | None = None,
    description: str = DEFAULT_DESCRIPTION,
    rate: int = 48000,
    channels: int = 2,
) -> VirtualCard:
    """Create a silent null sink and return its monitor source.

    Idempotent: when a sink with the same name exists, returns it with
    ``created=False`` instead of creating a duplicate.  Monitor passthrough is
    not loaded here (silent by default).
    """
    runner = runner or SubprocessRunner()
    sink_name = _safe_name(name)
    if sink_name in list_linux_sinks(runner):
        module_id = find_module_id(sink_name, runner)
        return VirtualCard(
            name=sink_name,
            sink_name=sink_name,
            monitor_source=sink_name + MONITOR_SUFFIX,
            module_id=module_id,
            description=description,
            created=False,
        )
    args = [
        "pactl",
        "load-module",
        "module-null-sink",
        f"sink_name={sink_name}",
        f"sink_properties=device.description={description}",
        f"rate={int(rate)}",
        f"channels={int(channels)}",
    ]
    result = runner.run(args, timeout=8.0)
    if not result.ok:
        raise VirtualAudioError(
            "Could not create the virtual sound card with pactl: "
            + (result.stderr.strip() or result.stdout.strip() or "unknown error")
        )
    module_id: int | None = None
    for token in result.stdout.split():
        try:
            module_id = int(token)
            break
        except ValueError:
            continue
    if module_id is None:
        module_id = find_module_id(sink_name, runner)
    if sink_name not in list_linux_sinks(runner) and module_id is None:
        raise VirtualAudioError(
            "pactl reported success but the null sink did not appear; "
            "check that PulseAudio/PipeWire is running"
        )
    return VirtualCard(
        name=sink_name,
        sink_name=sink_name,
        monitor_source=sink_name + MONITOR_SUFFIX,
        module_id=module_id,
        description=description,
        created=True,
    )


def _loopback_module_ids(
    sink_name: str, runner: CommandRunner
) -> list[int]:
    result = runner.run(["pactl", "list", "short", "modules"])
    if not result.ok:
        return []
    monitor = sink_name + MONITOR_SUFFIX
    ids: list[int] = []
    for fields in _parse_short_list(result.stdout):
        if len(fields) < 3 or fields[1] != "module-loopback":
            continue
        if f"source={monitor}" in " ".join(fields[2:]):
            try:
                ids.append(int(fields[0]))
            except ValueError:
                pass
    return ids


def remove_linux_null_sink(
    name: str = DEFAULT_CARD_NAME, *, runner: CommandRunner | None = None
) -> bool:
    """Unload the null sink and any monitor-passthrough loopback for *name*."""
    runner = runner or SubprocessRunner()
    sink_name = _safe_name(name)
    module_id = find_module_id(sink_name, runner)
    if module_id is None:
        return False
    # Remove optional passthrough modules first so nothing keeps the sink busy.
    for loopback_id in _loopback_module_ids(sink_name, runner):
        runner.run(["pactl", "unload-module", str(loopback_id)], timeout=5.0)
    result = runner.run(["pactl", "unload-module", str(module_id)], timeout=5.0)
    if not result.ok:
        raise VirtualAudioError(
            "Could not remove the virtual sound card: "
            + (result.stderr.strip() or "pactl unload-module failed")
        )
    return True


def enable_passthrough(
    card: VirtualCard, *, runner: CommandRunner | None = None
) -> VirtualCard:
    """Optional monitor passthrough (off unless the user explicitly asks)."""
    if card.passthrough:
        return card
    runner = runner or SubprocessRunner()
    default_sink = runner.run(["pactl", "get-default-sink"]).stdout.strip()
    args = [
        "pactl",
        "load-module",
        "module-loopback",
        f"source={card.monitor_source}",
        f"sink={default_sink or '@DEFAULT_SINK@'}",
        "latency_msec=60",
    ]
    result = runner.run(args, timeout=8.0)
    if not result.ok:
        raise VirtualAudioError(
            "Could not enable monitor passthrough: "
            + (result.stderr.strip() or "pactl failed")
        )
    module_id = None
    for token in result.stdout.split():
        try:
            module_id = int(token)
            break
        except ValueError:
            continue
    return replace(card, passthrough=True, passthrough_module_id=module_id)


def disable_passthrough(
    card: VirtualCard, *, runner: CommandRunner | None = None
) -> VirtualCard:
    if not card.passthrough:
        return replace(card, passthrough=False, passthrough_module_id=None)
    runner = runner or SubprocessRunner()
    module_id = card.passthrough_module_id
    if module_id is None:
        # Find module-loopback modules that point at our monitor.
        result = runner.run(["pactl", "list", "short", "modules"])
        if result.ok:
            for fields in _parse_short_list(result.stdout):
                if (
                    len(fields) >= 3
                    and fields[1] == "module-loopback"
                    and card.monitor_source in " ".join(fields[2:])
                ):
                    try:
                        module_id = int(fields[0])
                    except ValueError:
                        module_id = None
                    break
    if module_id is not None:
        runner.run(["pactl", "unload-module", str(module_id)], timeout=5.0)
    return replace(card, passthrough=False, passthrough_module_id=None)


def cleanup_virtual_cards(
    *, runner: CommandRunner | None = None, prefix: str = DEFAULT_CARD_NAME
) -> int:
    """Unload leftover audio-whisper null sinks (crash recovery)."""
    runner = runner or SubprocessRunner()
    result = runner.run(["pactl", "list", "short", "modules"])
    if not result.ok:
        return 0
    removed = 0
    for fields in _parse_short_list(result.stdout):
        if len(fields) < 3 or fields[1] != "module-null-sink":
            continue
        arguments = " ".join(fields[2:])
        if f"sink_name={prefix}" not in arguments:
            continue
        try:
            module_id = int(fields[0])
        except ValueError:
            continue
        sink_name = ""
        for token in arguments.split():
            if token.startswith("sink_name="):
                sink_name = token.split("=", 1)[1]
                break
        if sink_name:
            for loopback_id in _loopback_module_ids(sink_name, runner):
                runner.run(["pactl", "unload-module", str(loopback_id)])
        if runner.run(["pactl", "unload-module", str(module_id)]).ok:
            removed += 1
    return removed


def persistent_config_snippet(
    name: str = DEFAULT_CARD_NAME, *, rate: int = 48000, channels: int = 2
) -> tuple[str, str]:
    """Return (pipewire drop-in path, content) recreating the card at login."""
    sink_name = _safe_name(name)
    path = (
        "~/.config/pipewire/pipewire-pulse.conf.d/"
        "50-audio-whisper-virtual.conf"
    )
    content = (
        "# audio-whisper virtual sound card (PulseAudio compatibility)\n"
        "# Remove this file or the context.exec block to delete it at login.\n"
        "context.exec = [\n"
        '    { path = "pactl" args = "load-module module-null-sink '
        f'sink_name={sink_name} '
        'sink_properties=device.description=AudioWhisper_Virtual '
        f'rate={int(rate)} channels={int(channels)}" }}\n'
        "]\n"
    )
    return path, content


def pulse_default_pa_line(
    name: str = DEFAULT_CARD_NAME, *, rate: int = 48000, channels: int = 2
) -> str:
    sink_name = _safe_name(name)
    return (
        "load-module module-null-sink "
        f"sink_name={sink_name} "
        "sink_properties=device.description=AudioWhisper_Virtual "
        f"rate={int(rate)} channels={int(channels)}"
    )


def write_persistent_config(
    root: str | os.PathLike[str] | None = None,
    *,
    name: str = DEFAULT_CARD_NAME,
) -> Path:
    """Write the PipeWire drop-in (explicit user action from the GUI)."""
    relative, content = persistent_config_snippet(name)
    base = Path(root).expanduser() if root else Path.home()
    destination = base / relative[2:] if relative.startswith("~/") else base / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


# --------------------------------------------------------------- Windows
def _safe_name(name: str) -> str:
    text = "".join(
        char if char.isalnum() or char in "._-" else "_" for char in str(name)
    ).strip("._-")
    return text or DEFAULT_CARD_NAME


CABLE_KEYWORDS: tuple[str, ...] = (
    "cable input",
    "cable output",
    "vb-audio",
    "vb cable",
    "virtual cable",
    "voicemeeter",
    "virtual audio",
)


def windows_virtual_cable_names(
    device_names: Iterable[str] | None = None,
) -> list[str]:
    """Detect installed virtual-cable endpoints (Windows).

    When *device_names* is omitted, ``soundcard`` is used lazily; a missing
    soundcard module simply yields no detection.  Matching is name-based and
    never installs anything.
    """
    if device_names is None:
        names: list[str] = []
        try:
            import soundcard as sc  # type: ignore[import-not-found]

            for speaker in sc.all_speakers():
                names.append(str(getattr(speaker, "name", speaker)))
            for microphone in sc.all_microphones(include_loopback=True):
                names.append(str(getattr(microphone, "name", microphone)))
        except Exception:
            names = []
        device_names = names
    result: list[str] = []
    for name in device_names:
        text = str(name)
        folded = text.casefold()
        if any(keyword in folded for keyword in CABLE_KEYWORDS) and text not in result:
            result.append(text)
    return result


def windows_guidance() -> str:
    """Legitimate, user-consent guidance; no bundled or silent driver install."""
    return (
        "Windows needs a virtual audio cable because WASAPI loopback already "
        "captures the default speaker. Install VB-CABLE yourself from "
        f"{VB_CABLE_URL} (donationware), reboot, then in Zoom/Meet choose "
        "'CABLE Input (VB-Audio Virtual Cable)' as the speaker. In audio-whisper "
        "choose 'CABLE Output (VB-Audio Virtual Cable)' as the audio device. "
        "Silent capture is the default; leave monitor passthrough off unless "
        "you explicitly want to hear the meeting. " + VB_CABLE_LICENSE_NOTE
    )


def detect_windows_virtual_audio() -> VirtualAudioStatus:
    cables = windows_virtual_cable_names()
    if cables:
        capture = next(
            (name for name in cables if "output" in name.casefold()), cables[0]
        )
        return VirtualAudioStatus(
            supported=True,
            backend="wasapi",
            created=True,
            sink_name=capture,
            monitor_source=capture,
            cables=tuple(cables),
            message=(
                "Virtual cable detected. Select it as the audio device and set "
                "Zoom/Meet's speaker to the matching 'CABLE Input'."
            ),
            guidance=windows_guidance(),
        )
    return VirtualAudioStatus(
        supported=True,
        backend="wasapi",
        created=False,
        cables=(),
        message=(
            "No VB-CABLE/VoiceMeeter detected. WASAPI loopback still works for "
            "the system speaker; install a virtual cable only for silent "
            "meeting capture."
        ),
        guidance=windows_guidance(),
    )


# ---------------------------------------------------------------- dispatch
def detect_virtual_audio(
    *, platform: str | None = None, runner: CommandRunner | None = None
) -> VirtualAudioStatus:
    """Report support/state for the current platform (strict dispatch)."""
    platform = sys.platform if platform is None else platform
    if platform.startswith("linux"):
        runner = runner or SubprocessRunner()
        if not pactl_available(runner):
            return VirtualAudioStatus(
                supported=False,
                backend="pulse",
                message="pactl is not available; install pulseaudio-utils.",
                guidance=(
                    "Install PulseAudio or PipeWire tools: sudo apt install "
                    "pulseaudio-utils. Then reopen Settings → Virtual sound card."
                ),
            )
        sinks = list_linux_sinks(runner)
        existing = [name for name in sinks if name.startswith(DEFAULT_CARD_NAME)]
        if existing:
            sink = existing[0]
            return VirtualAudioStatus(
                supported=True,
                backend="pipewire-pulse",
                created=True,
                sink_name=sink,
                monitor_source=sink + MONITOR_SUFFIX,
                message=(
                    f"{sink} is ready. Select {sink}.monitor as the audio device "
                    "and the virtual sink as Zoom/Meet's speaker."
                ),
                guidance=PASSTHROUGH_OFF_WARNING,
            )
        return VirtualAudioStatus(
            supported=True,
            backend="pipewire-pulse",
            created=False,
            message=(
                "No virtual sound card yet. Create it here, then select "
                f"{DEFAULT_CARD_NAME}{MONITOR_SUFFIX} as the audio device."
            ),
            guidance=PASSTHROUGH_OFF_WARNING,
        )
    if platform.startswith("win"):
        return detect_windows_virtual_audio()
    return VirtualAudioStatus(
        supported=False,
        backend=platform or "unknown",
        message="Virtual audio setup is implemented for Linux and Windows only.",
        guidance="Use the system loopback device on this platform.",
    )


def create_virtual_card(
    name: str = DEFAULT_CARD_NAME,
    *,
    platform: str | None = None,
    runner: CommandRunner | None = None,
) -> VirtualCard:
    """Create a virtual capture device on Linux; guide on Windows."""
    platform = sys.platform if platform is None else platform
    if platform.startswith("linux"):
        return create_linux_null_sink(name, runner=runner)
    if platform.startswith("win"):
        raise UnsupportedPlatformError(windows_guidance())
    raise UnsupportedPlatformError(
        "Virtual sound cards are supported on Linux and Windows only."
    )


def remove_virtual_card(
    name: str = DEFAULT_CARD_NAME,
    *,
    platform: str | None = None,
    runner: CommandRunner | None = None,
) -> bool:
    platform = sys.platform if platform is None else platform
    if platform.startswith("linux"):
        return remove_linux_null_sink(name, runner=runner)
    if platform.startswith("win"):
        raise UnsupportedPlatformError(
            "audio-whisper does not uninstall virtual cable drivers; remove "
            "VB-CABLE from Windows Settings → Apps if you no longer need it."
        )
    raise UnsupportedPlatformError(
        "Virtual sound cards are supported on Linux and Windows only."
    )


@dataclass
class VirtualCardManager:
    """Tiny facade used by the GUI (all calls injectable/testable)."""

    name: str = DEFAULT_CARD_NAME
    runner: CommandRunner = field(default_factory=SubprocessRunner)
    platform: str | None = None
    card: VirtualCard | None = None

    def _platform(self) -> str:
        return self.platform or sys.platform

    def status(self) -> VirtualAudioStatus:
        return detect_virtual_audio(platform=self._platform(), runner=self.runner)

    def create(self) -> VirtualCard:
        self.card = create_virtual_card(
            self.name, platform=self._platform(), runner=self.runner
        )
        return self.card

    def remove(self) -> bool:
        removed = remove_virtual_card(
            self.name, platform=self._platform(), runner=self.runner
        )
        if removed:
            self.card = None
        return removed

    def set_passthrough(self, enabled: bool) -> VirtualCard:
        if self.card is None:
            raise VirtualAudioError("Create the virtual sound card first")
        self.card = (
            enable_passthrough(self.card, runner=self.runner)
            if enabled
            else disable_passthrough(self.card, runner=self.runner)
        )
        return self.card


__all__ = [
    "CABLE_KEYWORDS",
    "CommandResult",
    "CommandRunner",
    "DEFAULT_CARD_NAME",
    "DEFAULT_DESCRIPTION",
    "MONITOR_SUFFIX",
    "PASSTHROUGH_OFF_WARNING",
    "SubprocessRunner",
    "UnsupportedPlatformError",
    "VB_CABLE_LICENSE_NOTE",
    "VB_CABLE_URL",
    "VirtualAudioError",
    "VirtualAudioStatus",
    "VirtualCard",
    "VirtualCardManager",
    "cleanup_virtual_cards",
    "create_linux_null_sink",
    "create_virtual_card",
    "detect_virtual_audio",
    "detect_windows_virtual_audio",
    "disable_passthrough",
    "enable_passthrough",
    "find_module_id",
    "list_linux_sinks",
    "pactl_available",
    "persistent_config_snippet",
    "pulse_default_pa_line",
    "remove_linux_null_sink",
    "remove_virtual_card",
    "windows_guidance",
    "windows_virtual_cable_names",
    "write_persistent_config",
]
