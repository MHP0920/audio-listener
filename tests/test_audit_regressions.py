"""Audit regressions: per-call hotword leakage and Discord send_test targets.

These tests use the real :class:`engines.LocalEngine`,
:class:`capture_pipeline.TranscribeParams` and
:class:`discord_notify.DiscordNotifier` with fakes whose signatures mirror
faster-whisper's ``WhisperModel.transcribe`` and ``requests.post``.
"""
from __future__ import annotations

import logging
import threading
import types

import numpy as np
import pytest

from audio_whisper import discord_notify, engines
from audio_whisper.capture_pipeline import TranscribeParams

HOTWORDS = "Cao Minh Quốc Thái, Nguyễn Văn An"
DIACRITIC_HOTWORDS = "Cao Minh Quốc Thái, thiếu vắng bóng em"
WEBHOOK_A = "https://discord.com/api/webhooks/1/token-a"
WEBHOOK_B = "https://discord.com/api/webhooks/2/token-b"


class FakeResponse:
    def __init__(self, status_code=204, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class FakePost:
    def __init__(self):
        self.calls = []
        self.called = threading.Event()

    def __call__(self, url, data=None, files=None, json=None, timeout=10):
        self.calls.append(
            {"url": url, "data": data, "files": files, "json": json, "timeout": timeout}
        )
        self.called.set()
        return FakeResponse(204)


class FakeWhisperModel:
    """Fake with the exact faster-whisper ``transcribe`` parameter list."""

    instances = []

    def __init__(self, model_ref, **kwargs):
        self.model_ref = model_ref
        self.load_kwargs = kwargs
        self.segments = []
        self.call_kwargs = {}
        FakeWhisperModel.instances.append(self)

    def transcribe(
        self,
        audio,
        language=None,
        beam_size=5,
        condition_on_previous_text=True,
        temperature=0.0,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        vad_filter=False,
        vad_parameters=None,
        word_timestamps=False,
        initial_prompt=None,
        hotwords=None,
    ):
        self.call_kwargs = {
            "audio_size": int(np.asarray(audio).size),
            "language": language,
            "beam_size": beam_size,
            "condition_on_previous_text": condition_on_previous_text,
            "temperature": temperature,
            "no_speech_threshold": no_speech_threshold,
            "log_prob_threshold": log_prob_threshold,
            "compression_ratio_threshold": compression_ratio_threshold,
            "vad_filter": vad_filter,
            "vad_parameters": vad_parameters,
            "word_timestamps": word_timestamps,
            "initial_prompt": initial_prompt,
            "hotwords": hotwords,
        }
        return iter(self.segments), types.SimpleNamespace(language=language or "vi")


def segment(text, **overrides):
    values = {
        "start": 0.0,
        "end": 5.0,
        "text": text,
        "avg_logprob": -0.3,
        "no_speech_prob": 0.02,
        "compression_ratio": 1.2,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def make_engine(tmp_path, **kwargs):
    FakeWhisperModel.instances.clear()
    engine = engines.LocalEngine(
        "small",
        model_factory=FakeWhisperModel,
        models_dir=str(tmp_path / "nomodels"),
        allow_download=True,
        **kwargs,
    )
    engine.load()
    return engine


def gui_style_params(hotwords):
    """Mirror MainWindow._transcribe_params (gui.py ~1920-1945)."""
    return TranscribeParams(
        language="vi",
        beam_size=5,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.4,
        vad_filter=False,
        word_timestamps=True,
        hotwords=hotwords,
        use_hotwords=True,
    )


@pytest.mark.parametrize("hotwords", [HOTWORDS, DIACRITIC_HOTWORDS])
def test_per_call_hotword_list_is_never_transcript(tmp_path, hotwords):
    """A per-call TranscribeParams hotword list must not leak as text."""
    engine = make_engine(tmp_path)
    FakeWhisperModel.instances[-1].segments = [segment(hotwords)]
    result = engine.transcribe(
        np.zeros(48000, dtype=np.float32) + 0.01,
        params=TranscribeParams(hotwords=hotwords, use_hotwords=True),
    )
    assert FakeWhisperModel.instances[-1].call_kwargs["hotwords"] == hotwords
    assert result.text == ""
    assert result.match_text == ""
    assert [item.text for item in result.segments] == [""]


def test_gui_style_params_hotword_list_is_never_transcript(tmp_path):
    """Same path the GUI uses: _transcribe_params -> engine.transcribe."""
    engine = make_engine(tmp_path)
    FakeWhisperModel.instances[-1].segments = [segment(HOTWORDS)]
    result = engine.transcribe(
        np.zeros(48000, dtype=np.float32) + 0.01,
        params=gui_style_params(HOTWORDS),
    )
    assert result.text == ""
    assert result.match_text == ""
    assert result.segments[0].text == ""


def test_per_call_hotwords_keep_real_speech(tmp_path):
    engine = make_engine(tmp_path)
    sentence = "Hôm nay Cao Minh Quốc Thái phát biểu"
    FakeWhisperModel.instances[-1].segments = [segment(sentence)]
    result = engine.transcribe(
        np.zeros(48000, dtype=np.float32) + 0.01,
        params=TranscribeParams(hotwords=HOTWORDS, use_hotwords=True),
    )
    assert result.text == sentence
    assert result.match_text == sentence


def test_engine_level_hotwords_still_sanitised(tmp_path):
    engine = make_engine(
        tmp_path, hotwords=DIACRITIC_HOTWORDS, use_hotwords=True
    )
    FakeWhisperModel.instances[-1].segments = [segment(DIACRITIC_HOTWORDS)]
    result = engine.transcribe(np.zeros(48000, dtype=np.float32) + 0.01)
    assert result.text == "" and result.match_text == ""


def test_send_test_explicit_webhook_posts_only_that_url():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier([], post=post, start_worker=False)
    assert notifier.send_test(WEBHOOK_A)
    assert notifier.process_pending() == 1
    assert [call["url"] for call in post.calls] == [WEBHOOK_A]


def test_send_test_explicit_webhook_with_worker_and_flush():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier([], post=post, start_worker=True)
    try:
        assert notifier.send_test(WEBHOOK_A)
        notifier.flush(timeout=2.0)
        assert [call["url"] for call in post.calls] == [WEBHOOK_A]
    finally:
        notifier.close()


def test_send_test_none_posts_to_all_configured_webhooks():
    post = FakePost()
    notifier = discord_notify.DiscordNotifier(
        [WEBHOOK_A, WEBHOOK_B], post=post, start_worker=False
    )
    assert notifier.send_test(None)
    assert notifier.process_pending() == 2
    assert [call["url"] for call in post.calls] == [WEBHOOK_A, WEBHOOK_B]


def test_webhook_url_never_logged(caplog):
    """Failure warnings must mask the webhook token."""
    def failing_post(url, **kwargs):
        raise RuntimeError("network down")

    notifier = discord_notify.DiscordNotifier([], post=failing_post, start_worker=False)
    with caplog.at_level(logging.WARNING):
        assert notifier.send_test(WEBHOOK_A)
        assert notifier.process_pending() == 0
    assert "token-a" not in caplog.text
    assert "***" in caplog.text
