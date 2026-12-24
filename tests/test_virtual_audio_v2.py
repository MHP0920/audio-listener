"""Virtual sound card tests with a mocked pactl (no real audio server)."""

from __future__ import annotations

import sys

import pytest

from audio_whisper import virtual_audio as va


class FakePactl:
    """In-memory pactl supporting sinks/modules and module-loopback."""

    def __init__(self, available: bool = True, default_sink: str = "alsa_output.speakers"):
        self.available = available
        self.default_sink = default_sink
        self.sinks: dict[str, int] = {}
        self.modules: dict[int, tuple[str, str]] = {}
        self.next_id = 10
        self.calls: list[list[str]] = []

    def _new_id(self) -> int:
        value = self.next_id
        self.next_id += 1
        return value

    def run(self, args, timeout=5.0):
        args = list(args)
        self.calls.append(args)
        if not self.available:
            return va.CommandResult(127, "", "pactl: not found")
        if args[:2] == ["pactl", "info"]:
            return va.CommandResult(0, "Server Name: PulseAudio\n", "")
        if args[:3] == ["pactl", "list", "short"] and args[3] == "sinks":
            rows = [
                f"{index}\t{name}\tmodule-null-sink\tidle"
                for index, name in enumerate(self.sinks)
            ]
            return va.CommandResult(0, "\n".join(rows), "")
        if args[:3] == ["pactl", "list", "short"] and args[3] == "modules":
            rows = [
                f"{module_id}\t{name}\t{arguments}"
                for module_id, (name, arguments) in self.modules.items()
            ]
            return va.CommandResult(0, "\n".join(rows), "")
        if args[:2] == ["pactl", "get-default-sink"]:
            return va.CommandResult(0, self.default_sink + "\n", "")
        if args[:2] == ["pactl", "load-module"]:
            kind = args[2]
            if kind == "module-null-sink":
                sink = next(
                    (item.split("=", 1)[1] for item in args if item.startswith("sink_name=")),
                    va.DEFAULT_CARD_NAME,
                )
                module_id = self._new_id()
                self.sinks[sink] = module_id
                self.modules[module_id] = (kind, " ".join(args[3:]))
                return va.CommandResult(0, f"{module_id}\n", "")
            if kind == "module-loopback":
                module_id = self._new_id()
                self.modules[module_id] = (kind, " ".join(args[3:]))
                return va.CommandResult(0, f"{module_id}\n", "")
            return va.CommandResult(1, "", "unsupported module")
        if args[:2] == ["pactl", "unload-module"]:
            module_id = int(args[2])
            module = self.modules.pop(module_id, None)
            if module is None:
                return va.CommandResult(1, "", "no such module")
            if module[0] == "module-null-sink":
                for sink, sink_module in list(self.sinks.items()):
                    if sink_module == module_id:
                        del self.sinks[sink]
            return va.CommandResult(0, "", "")
        return va.CommandResult(1, "", "unexpected command")


def test_create_null_sink_and_monitor():
    fake = FakePactl()
    card = va.create_linux_null_sink(runner=fake)
    assert card.created is True
    assert card.sink_name == va.DEFAULT_CARD_NAME
    assert card.monitor_source == va.DEFAULT_CARD_NAME + ".monitor"
    assert card.module_id is not None
    assert card.passthrough is False
    load = next(call for call in fake.calls if call[:3] == ["pactl", "load-module", "module-null-sink"])
    assert any(arg.startswith("sink_name=") for arg in load)
    assert "channels=2" in load
    assert not any(
        call[:3] == ["pactl", "load-module", "module-loopback"] for call in fake.calls
    ), "monitor passthrough must be off by default"


def test_create_is_idempotent():
    fake = FakePactl()
    first = va.create_linux_null_sink(runner=fake)
    second = va.create_linux_null_sink(runner=fake)
    assert first.created is True
    assert second.created is False
    assert second.module_id == first.module_id
    assert len(fake.sinks) == 1


def test_remove_null_sink_also_removes_passthrough():
    fake = FakePactl()
    card = va.create_linux_null_sink(runner=fake)
    card = va.enable_passthrough(card, runner=fake)
    assert any(name == "module-loopback" for name, _ in fake.modules.values())
    assert va.remove_linux_null_sink(runner=fake) is True
    assert fake.sinks == {}
    assert not any(name == "module-loopback" for name, _ in fake.modules.values())
    assert va.remove_linux_null_sink(runner=fake) is False
    assert card.module_id is not None


def test_detect_linux_reports_existing_card():
    fake = FakePactl()
    empty = va.detect_virtual_audio(platform="linux", runner=fake)
    assert empty.supported and not empty.created
    va.create_linux_null_sink(runner=fake)
    status = va.detect_virtual_audio(platform="linux", runner=fake)
    assert status.created is True
    assert status.monitor_source.endswith(".monitor")
    assert "silent" in status.guidance.casefold()


def test_detect_linux_without_pactl_is_unsupported():
    fake = FakePactl(available=False)
    status = va.detect_virtual_audio(platform="linux", runner=fake)
    assert status.supported is False
    assert "pulseaudio-utils" in status.guidance


def test_windows_dispatch_never_calls_pactl(monkeypatch):
    monkeypatch.setattr(
        va,
        "windows_virtual_cable_names",
        lambda names=None: [
            "CABLE Input (VB-Audio Virtual Cable)",
            "CABLE Output (VB-Audio Virtual Cable)",
        ],
    )

    class ExplodingRunner:
        def run(self, args, timeout=5.0):
            raise AssertionError("pactl must not be called on Windows")

    status = va.detect_virtual_audio(platform="win32", runner=ExplodingRunner())
    assert status.supported is True
    assert status.backend == "wasapi"
    assert status.created is True
    assert any("CABLE" in name for name in status.cables)
    assert "VB-CABLE" in status.guidance


def test_windows_without_cable_gives_guidance():
    monkeypatch_names = ["Speakers (Realtek)", "Microphone (Realtek)"]
    status = va.detect_windows_virtual_audio()
    assert status.supported is True
    assert status.created is False
    assert "VB-CABLE" in status.guidance
    assert va.VB_CABLE_URL in status.guidance
    assert "not bundled" in va.VB_CABLE_LICENSE_NOTE
    # Name matching is case/space insensitive.
    assert va.windows_virtual_cable_names(monkeypatch_names) == []
    assert va.windows_virtual_cable_names(
        ["CABLE Input (VB-Audio Virtual Cable)"]
    ) == ["CABLE Input (VB-Audio Virtual Cable)"]


def test_unsupported_platform_and_unknown_dispatch():
    status = va.detect_virtual_audio(platform="darwin")
    assert status.supported is False
    with pytest.raises(va.UnsupportedPlatformError):
        va.create_virtual_card(platform="win32")
    with pytest.raises(va.UnsupportedPlatformError):
        va.remove_virtual_card(platform="darwin")


def test_passthrough_is_opt_in_and_reversible():
    fake = FakePactl()
    card = va.create_linux_null_sink(runner=fake)
    assert card.passthrough is False
    with_passthrough = va.enable_passthrough(card, runner=fake)
    assert with_passthrough.passthrough is True
    load = next(
        call
        for call in fake.calls
        if call[:3] == ["pactl", "load-module", "module-loopback"]
    )
    assert f"source={card.monitor_source}" in load
    assert "sink=alsa_output.speakers" in load
    without = va.disable_passthrough(with_passthrough, runner=fake)
    assert without.passthrough is False
    assert not any(
        name == "module-loopback" for name, _args in fake.modules.values()
    )


def test_manager_create_status_remove():
    fake = FakePactl()
    manager = va.VirtualCardManager(platform="linux", runner=fake)
    assert manager.status().created is False
    card = manager.create()
    assert card.created is True
    assert manager.status().created is True
    assert manager.remove() is True
    assert manager.status().created is False


def test_cleanup_and_persistence_snippets():
    fake = FakePactl()
    va.create_linux_null_sink(runner=fake)
    fake.sinks["OtherApp_Sink"] = fake._new_id()
    fake.modules[fake.sinks["OtherApp_Sink"]] = (
        "module-null-sink",
        "sink_name=OtherApp_Sink",
    )
    assert va.cleanup_virtual_cards(runner=fake) == 1
    assert va.DEFAULT_CARD_NAME not in fake.sinks
    assert "OtherApp_Sink" in fake.sinks
    path, content = va.persistent_config_snippet()
    assert "pipewire-pulse.conf.d" in path
    assert va.DEFAULT_CARD_NAME in content
    assert "module-null-sink" in va.pulse_default_pa_line()
