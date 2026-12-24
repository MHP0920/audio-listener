"""Live-worker coalescing and verdict-merge regressions for Discord alerts.

These tests use the real :class:`discord_notify.DiscordNotifier` and
:class:`discord_notify.DiscordMatch`; only the injected HTTP callable is a
fake, mirroring ``requests.post(url, data=None, files=None, json=None,
timeout=...)``.  Everything is deterministic and writes no tracked files.
"""
from __future__ import annotations

import json
import threading
import time

from audio_whisper import discord_notify

WEBHOOK = "https://discord.com/api/webhooks/1/token-a"
KEYWORD = "Cao Minh Quốc Thái"


class FakeResponse:
    def __init__(self, status_code=204, headers=None):
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return {}


class FakePost:
    """Records posts; the signature mirrors ``requests.post``."""

    def __init__(self):
        self.calls = []
        self.called = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, url, data=None, files=None, json=None, timeout=10):
        with self._lock:
            self.calls.append(
                {
                    "url": url,
                    "data": data,
                    "files": files,
                    "json": json,
                    "timeout": timeout,
                }
            )
        self.called.set()
        return FakeResponse(204)

    def snapshot(self):
        with self._lock:
            return list(self.calls)

    def wait_for(self, count, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.snapshot()) >= count:
                return True
            time.sleep(0.005)
        return False


def make_match(sentence, *, keyword=KEYWORD, level="xác nhận", sources=None):
    return discord_notify.DiscordMatch(
        keyword=keyword,
        sentence=sentence,
        level=level,
        sources=dict(sources or {"local": 0.9}),
    )


def payload_text(call):
    return json.dumps(call["json"], ensure_ascii=False)


def test_live_worker_coalesces_same_keyword_burst():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier(
        [WEBHOOK], post=post, coalesce_seconds=0.5, start_worker=True
    )
    try:
        for index in range(3):
            assert notifier.enqueue(make_match(f"câu {index}"))
            if index < 2:
                time.sleep(0.05)
        notifier.flush(timeout=5.0)
        calls = post.snapshot()
        assert len(calls) == 1, [payload_text(call) for call in calls]
        text = payload_text(calls[0])
        for index in range(3):
            assert f"câu {index}" in text
        assert notifier.pending_count == 0
    finally:
        notifier.close()


def test_live_worker_separates_matches_outside_window():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier(
        [WEBHOOK], post=post, coalesce_seconds=0.15, start_worker=True
    )
    try:
        assert notifier.enqueue(make_match("câu đầu"))
        assert post.wait_for(1, timeout=3.0), "first match was not posted"
        assert notifier.enqueue(make_match("câu sau"))
        notifier.flush(timeout=5.0)
        calls = post.snapshot()
        assert len(calls) == 2, [payload_text(call) for call in calls]
        assert "câu đầu" in payload_text(calls[0])
        assert "câu sau" in payload_text(calls[1])
    finally:
        notifier.close()


def test_merged_with_keeps_strongest_level_regardless_of_order():
    confirmed = make_match("xác nhận rồi", level="xác nhận", sources={"local": 0.8})
    possible = make_match("có thể thôi", level="có thể", sources={"groq": 0.9})

    forward = confirmed.merged_with(possible)
    assert forward.level == "xác nhận"
    assert forward.sources["local"] == 0.8 and forward.sources["groq"] == 0.9
    assert "xác nhận rồi" in forward.sentence and "có thể thôi" in forward.sentence

    reverse = possible.merged_with(confirmed)
    assert reverse.level == "xác nhận"
    assert reverse.sources["local"] == 0.8 and reverse.sources["groq"] == 0.9

    second_possible = make_match("cũng có thể", level="có thể")
    assert possible.merged_with(second_possible).level == "có thể"

    unknown = make_match("bỏ qua", level="bỏ qua")
    assert possible.merged_with(unknown).level == "có thể"
    assert unknown.merged_with(confirmed).level == "xác nhận"


def test_live_worker_mixed_confirmed_possible_burst_one_confirmed_post():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier(
        [WEBHOOK],
        post=post,
        coalesce_seconds=0.5,
        start_worker=True,
        send_possible=True,
    )
    try:
        assert notifier.enqueue(make_match("chắc chắn", level="xác nhận"))
        time.sleep(0.05)
        assert notifier.enqueue(make_match("có lẽ", level="có thể"))
        notifier.flush(timeout=5.0)
        calls = post.snapshot()
        assert len(calls) == 1, [payload_text(call) for call in calls]
        assert '"xác nhận"' in payload_text(calls[0])
    finally:
        notifier.close()


def test_send_test_live_worker_is_prompt_and_not_merged():
    post = FakePost()
    # A long window proves the test button does not wait for coalescing.
    notifier = discord_notify.DiscordNotifier(
        [], post=post, coalesce_seconds=5.0, start_worker=True
    )
    try:
        assert notifier.send_test(WEBHOOK)
        assert post.wait_for(1, timeout=2.0), "test notification was delayed"
        notifier.flush(timeout=2.0)
        calls = post.snapshot()
        assert len(calls) == 1
        assert calls[0]["url"] == WEBHOOK
        assert "TEST" in payload_text(calls[0])
    finally:
        notifier.close()


def test_close_drains_pending_immediately():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier(
        [WEBHOOK], post=post, coalesce_seconds=5.0, start_worker=True
    )
    try:
        assert notifier.enqueue(make_match("còn chờ"))
        notifier.close(timeout=5.0)
        calls = post.snapshot()
        assert len(calls) == 1, [payload_text(call) for call in calls]
        assert "còn chờ" in payload_text(calls[0])
        assert notifier.pending_count == 0
    finally:
        notifier.close()
