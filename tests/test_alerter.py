"""Alerter tests: notification, three-ring cap, stop/mute semantics."""

from __future__ import annotations

import threading
import time

from audio_whisper.alerter import Alerter


class FakePlayer:
    def __init__(self) -> None:
        self.plays: list[str] = []
        self.stop_calls = 0
        self.first_play = threading.Event()
        self._lock = threading.Lock()

    def play(self, path) -> None:
        with self._lock:
            self.plays.append(str(path))
            count = len(self.plays)
        if count == 1:
            self.first_play.set()

    def stop(self) -> None:
        with self._lock:
            self.stop_calls += 1


def make_alerter(player=None, notifier=None, interval=0.0, max_rings=3):
    notifications: list[tuple[str, str]] = []

    def record(title: str, message: str) -> None:
        notifications.append((title, message))

    alerter = Alerter(
        bell_path="/tmp/bell.wav",
        player=player or FakePlayer(),
        notifier=notifier or record,
        max_rings=max_rings,
        ring_interval=interval,
    )
    return alerter, notifications


def test_rings_at_most_three_times():
    player = FakePlayer()
    alerter, notifications = make_alerter(player)
    rings = alerter.ring("khẩn cấp", "Có tình huống khẩn cấp", 0.95)
    assert rings == 3
    assert len(player.plays) == 3
    assert len(notifications) == 1
    assert "khẩn cấp" in notifications[0][1]


def test_max_rings_is_configurable_but_capped_by_constructor():
    player = FakePlayer()
    alerter, _ = make_alerter(player, max_rings=2)
    assert alerter.ring("xin chào", "xin chào") == 2
    assert len(player.plays) == 2


def test_manual_stop_halts_immediately_between_rings():
    player = FakePlayer()
    alerter, _ = make_alerter(player, interval=5.0)
    result: list[int] = []

    def run() -> None:
        result.append(alerter.ring("khẩn cấp", "khẩn cấp", 0.9))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert player.first_play.wait(1.0)
    started = time.monotonic()
    alerter.stop()
    thread.join(timeout=1.0)
    stopped_after = time.monotonic() - started
    assert not thread.is_alive()
    assert len(player.plays) == 1
    assert player.stop_calls >= 1
    assert stopped_after < 1.0
    assert result == [1]


def test_stop_without_mute_does_not_block_next_event():
    player = FakePlayer()
    alerter, _ = make_alerter(player)
    alerter.stop()
    assert alerter.ring("xin chào", "xin chào", 0.9) == 3


def test_mute_prevents_rings_and_notifications():
    player = FakePlayer()
    alerter, notifications = make_alerter(player)
    alerter.mute()
    assert alerter.muted is True
    assert alerter.ring("khẩn cấp", "khẩn cấp", 0.99) == 0
    assert player.plays == []
    assert notifications == []
    alerter.unmute()
    assert alerter.ring("khẩn cấp", "khẩn cấp", 0.99) == 3


def test_stop_with_mute_sets_muted_state():
    player = FakePlayer()
    alerter, _ = make_alerter(player)
    alerter.stop(mute=True)
    assert alerter.muted is True
    assert alerter.ring("xin chào", "xin chào", 0.9) == 0


def test_notifier_failure_is_swallowed():
    player = FakePlayer()

    def broken_notifier(title: str, message: str) -> None:
        raise RuntimeError("no notification daemon")

    alerter, _ = make_alerter(player, notifier=broken_notifier)
    assert alerter.ring("xin chào", "xin chào", 0.9) == 3
    assert len(player.plays) == 3


def test_player_failure_is_swallowed():
    class BrokenPlayer(FakePlayer):
        def play(self, path) -> None:
            raise RuntimeError("audio backend gone")

    alerter, _ = make_alerter(BrokenPlayer())
    assert alerter.ring("xin chào", "xin chào", 0.9) == 3


def test_async_alert_rings_three_times_and_notifies_once():
    player = FakePlayer()
    alerter, notifications = make_alerter(player)
    thread = alerter.alert_async("đường phố", "tai nạn đường phố", 0.88)
    assert thread is not None
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert len(player.plays) == 3
    assert len(notifications) == 1
    alerter.wait(1.0)


def test_async_stop_halts_immediately():
    player = FakePlayer()
    alerter, _ = make_alerter(player, interval=5.0)
    thread = alerter.alert_async("khẩn cấp", "khẩn cấp", 0.9)
    assert thread is not None
    assert player.first_play.wait(1.0)
    alerter.stop()
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert len(player.plays) == 1


def test_muted_async_returns_none():
    player = FakePlayer()
    alerter, notifications = make_alerter(player)
    alerter.mute()
    assert alerter.alert_async("xin chào", "xin chào", 0.9) is None
    assert player.plays == []
    assert notifications == []
