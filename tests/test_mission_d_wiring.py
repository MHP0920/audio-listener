"""Wiring audit for v5 (items 1-7): real GUI/pipeline entries, fakes only for
model or network calls.

Every test here exercises the public MainWindow / ListeningWorker /
StreamingCapturePipeline path with ``QT_QPA_PLATFORM=offscreen``.  Provider
HTTP and the denoiser are the only fakes; they mirror the real signatures.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from audio_whisper import discord_notify, gui, models
from audio_whisper.engines import GroqEngine
from audio_whisper.capture_pipeline import (
    AudioChunk,
    StreamingCapturePipeline,
    TranscriptMerger,
)
from audio_whisper.stats import StatsTracker

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class RecordingAlerter:
    muted = False

    def __init__(self) -> None:
        self.alerts = 0

    def stop(self, mute: bool = False) -> None:
        pass

    def unmute(self) -> None:
        pass

    def alert_async(self, *args, **kwargs) -> None:
        self.alerts += 1


class SilentTranscriber:
    def transcribe(self, samples, params=None, *, language=None, prompt=None, merge_previous=False):
        return []


class SoundTranscriber:
    def __init__(self) -> None:
        self.samples = []

    def transcribe(self, audio, params=None, *, language=None, prompt=None, model=None):
        self.samples.append(np.asarray(audio, dtype=np.float32).copy())
        return []


def make_window(qapp, monkeypatch, tmp_path, alerter=None):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path / "ev")
    monkeypatch.setattr(gui, "default_quota_path", lambda: tmp_path / "verify-quota.json")
    return gui.MainWindow(
        transcriber_factory=lambda *a, **k: SilentTranscriber(),
        alerter=alerter or RecordingAlerter(),
        stats=StatsTracker(),
    )


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._payload


class FakeHttp:
    """Same signature as ``requests.post`` (what the providers call)."""

    def __init__(self, responses=None, error=None):
        self.calls = []
        self.responses = list(responses or [FakeResponse(200, {"text": "đường phố"})])
        self.error = error

    def post(self, url, headers=None, data=None, files=None, json=None, params=None, timeout=10):
        self.calls.append({"url": url, "headers": headers, "data": data, "files": files,
                           "json": json, "params": params, "timeout": timeout})
        if self.error is not None:
            raise self.error
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.sleeps = []

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.sleeps.append(float(seconds))
        self.value += float(seconds)


# --------------------------------------------------------------- settings
def test_settings_defaults_are_off_and_keys_masked(qapp, monkeypatch, tmp_path):
    window = make_window(qapp, monkeypatch, tmp_path)
    try:
        assert window.verify_consent_checkbox.isChecked() is False
        assert window.denoise_checkbox.isChecked() is False
        assert window.streaming_mode() is False
        assert window.streaming_mode_combo.currentData() == "fixed"
        assert window.send_possible_enabled() is False
        assert window.discord_notifier is None
        for name in ("groq", "google", "azure"):
            from PyQt6.QtWidgets import QLineEdit

            field = getattr(window, f"verify_{name}_key_input")
            assert field.echoMode() == QLineEdit.EchoMode.Password
        assert window.verification_config().enabled is False
        assert window._quota_store.path == tmp_path / "verify-quota.json"
        # Defaults keep the old 0.85 / 0.60 verdict boundaries.
        assert window.verify_confirm_spin.value() == pytest.approx(0.85)
        assert window.verify_possible_spin.value() == pytest.approx(0.60)
    finally:
        window.close()
        qapp.processEvents()


def test_runtime_usage_probe_source_scan():
    gui_source = (ROOT / "audio_whisper" / "gui.py").read_text(encoding="utf-8")
    pipeline_source = (ROOT / "audio_whisper" / "capture_pipeline.py").read_text(encoding="utf-8")
    for token in (
        "ThirdPartyVerifier(",
        "StreamingCapturePipeline(",
        "apply_denoise(",
        "set_discord_webhooks(",
        "self.stats.preview",
    ):
        assert token in gui_source, token
    assert "LocalAgreementStreamer" in pipeline_source
    for path in (ROOT / "audio_whisper").rglob("*.py"):
        assert "NOT " + "IMPLEMENTED" not in path.read_text(encoding="utf-8"), path.name


# --------------------------------------------------- third-party verification
def test_verification_is_off_by_default_and_sends_nothing(qapp, monkeypatch, tmp_path):
    window = make_window(qapp, monkeypatch, tmp_path)
    fake = FakeHttp()
    window._verifier_http_post = fake.post
    window.keyword_input.setPlainText("đường phố")
    window.verify_confirm_spin.setValue(0.90)
    chunk = AudioChunk(0, 0, 16000 * 12, np.zeros(16000 * 12, dtype=np.float32), 16000)
    try:
        window.feed_transcript("đường chố", chunk=chunk)
        assert fake.calls == []
        assert len(window.stats) == 0
        assert window.matches_table.rowCount() == 1
        assert window.matches_table.item(0, 7).text() == "có thể"
    finally:
        window.close()
        qapp.processEvents()


def test_verification_grey_zone_fuses_and_persists_quota(qapp, monkeypatch, tmp_path, caplog):
    window = make_window(qapp, monkeypatch, tmp_path)
    fake = FakeHttp()  # Groq returns "đường phố"
    window._verifier_http_post = fake.post
    window._quota_store = gui.verify_stt.QuotaStore(tmp_path / "verify-quota.json")
    window.keyword_input.setPlainText("đường phố")
    window.verify_confirm_spin.setValue(0.90)
    window.verify_consent_checkbox.setChecked(True)
    window.verify_groq_checkbox.setChecked(True)
    window.verify_groq_key_input.setText("gsk_secret_key_123456")
    window.verify_weight_spins["groq"].setValue(3.0)
    chunk = AudioChunk(0, 0, 16000 * 12, np.zeros(16000 * 12, dtype=np.float32), 16000)
    try:
        with caplog.at_level(logging.INFO):
            window.feed_transcript("đường chố", chunk=chunk)
        assert len(fake.calls) == 1
        assert "api.groq.com" in fake.calls[0]["url"]
        assert fake.calls[0]["files"]["file"][0] == "audio.wav"
        assert len(window.stats) == 1
        assert window.stats.detections[0].level == "xác nhận"
        assert window.stats.detections[0].sources  # includes local + groq
        assert window.matches_table.item(0, 7).text() == "xác nhận"
        assert "groq=" in window.matches_table.item(0, 8).text()
        quota = json.loads((tmp_path / "verify-quota.json").read_text())
        assert quota["providers"]["groq"]["seconds_day"] > 0
        assert "gsk_secret_key_123456" not in caplog.text
    finally:
        window.close()
        qapp.processEvents()


def test_verification_provider_failure_is_logged_and_marked_excluded(qapp, monkeypatch, tmp_path, caplog):
    window = make_window(qapp, monkeypatch, tmp_path)
    secret = "google-secret-key-98765"
    fake = FakeHttp(error=RuntimeError(f"POST https://speech.googleapis.com/v1/x?key={secret} failed"))
    window._verifier_http_post = fake.post
    window._quota_store = gui.verify_stt.QuotaStore(tmp_path / "verify-quota.json")
    window.keyword_input.setPlainText("đường phố")
    window.verify_confirm_spin.setValue(0.90)
    window.verify_consent_checkbox.setChecked(True)
    window.verify_google_checkbox.setChecked(True)
    window.verify_google_key_input.setText(secret)
    chunk = AudioChunk(0, 0, 16000 * 12, np.zeros(16000 * 12, dtype=np.float32), 16000)
    try:
        with caplog.at_level(logging.INFO):
            window.feed_transcript("đường chố", chunk=chunk)
        assert len(fake.calls) == 1
        assert "excluded from fusion" in caplog.text
        assert secret not in caplog.text
        sources = window.matches_table.item(0, 8).text()
        assert "google (failed)" in sources
        assert window.stats.detections == []  # failed sources never confirm
    finally:
        window.close()
        qapp.processEvents()


def test_level_gating_possible_and_ignored_through_feed_transcript(qapp, monkeypatch, tmp_path):
    alerter = RecordingAlerter()
    window = make_window(qapp, monkeypatch, tmp_path, alerter=alerter)
    window.keyword_input.setPlainText("đường phố")
    window.verify_confirm_spin.setValue(0.90)
    try:
        window.feed_transcript("đường chố")
        assert window.matches_table.item(0, 7).text() == "có thể"
        assert len(window.stats) == 0 and alerter.alerts == 0

        window.discord_send_possible_checkbox.setChecked(True)
        window._match_context = ""
        window.feed_transcript("đường chố")
        assert len(window.stats) == 1 and alerter.alerts == 1

        window.verify_possible_spin.setValue(0.90)
        window._match_context = ""
        window.feed_transcript("đường chố")
        assert window.matches_table.item(2, 7).text() == "bỏ qua"
        assert len(window.stats) == 1 and alerter.alerts == 1
    finally:
        window.close()
        qapp.processEvents()


# --------------------------------------------------------------- Discord
def test_discord_gui_masks_webhooks_and_sends_test(qapp, monkeypatch, tmp_path, caplog):
    window = make_window(qapp, monkeypatch, tmp_path)
    fake = FakeHttp([FakeResponse(204), FakeResponse(204)])
    window._discord_post = fake.post
    window._discord_start_worker = False
    url = "https://discord.com/api/webhooks/123/secret-token"
    try:
        window.discord_urls_input.setPlainText(url)
        with caplog.at_level(logging.WARNING):
            window.discord_apply_button.click()
        assert window.discord_notifier is not None
        assert window.discord_notifier.webhooks == [url]
        masked = window.discord_masked_label.text()
        assert "discord.com" in masked and "***" in masked
        assert "secret-token" not in masked and "secret-token" not in caplog.text

        assert window.discord_test_button.click() is None  # real button path
        assert window.discord_notifier.pending_count == 1
        window.discord_notifier.process_pending()
        assert fake.calls and "TEST" in json.dumps(fake.calls[-1]["json"], ensure_ascii=False)
    finally:
        window.close()
        qapp.processEvents()


def test_discord_rate_window_mutation_probe():
    """If the 5 req / 2 s window is disabled this test fails: no sleep happens."""
    clock = FakeClock()
    fake = FakeHttp([FakeResponse(204)] * 6)
    notifier = discord_notify.DiscordNotifier(
        ["https://discord.com/api/webhooks/1/t"],
        post=fake.post,
        clock=clock,
        sleeper=clock.sleep,
        start_worker=False,
    )
    for index in range(6):
        notifier.enqueue(discord_notify.DiscordMatch(keyword=f"k{index}", sentence="x"))
    assert notifier.process_pending() == 6
    assert len(fake.calls) == 6
    assert clock.sleeps and clock.sleeps[0] >= 1.9


# --------------------------------------------------------------- streaming
def test_streaming_mode_setting_and_30_repetitions_through_pipeline(qapp, monkeypatch, tmp_path):
    alerter = RecordingAlerter()
    window = make_window(qapp, monkeypatch, tmp_path, alerter=alerter)
    window.streaming_mode_combo.setCurrentIndex(1)
    window.streaming_buffer_spin.setValue(30.0)
    window.streaming_interval_spin.setValue(1.5)
    worker = gui.ListeningWorker(lambda: None, lambda: None)
    window._configure_worker(worker)
    assert worker.streaming_mode is True
    assert worker.streaming_buffer_seconds <= 30.0
    assert 1.0 <= worker.streaming_update_interval <= 2.0

    clock = FakeClock()
    pipeline = StreamingCapturePipeline(
        lambda samples: "bóng em " * 30,
        buffer_seconds=30.0,
        update_interval=1.5,
        clock=clock,
    )
    window.keyword_input.setPlainText("bóng em")
    window.threshold_spin.setValue(95)
    worker.chunk_ready.connect(window._on_chunk_ready)
    merger = TranscriptMerger()
    try:
        updates = []
        for _ in range(10):
            clock.value += 0.5
            updates.extend(pipeline.feed(np.ones(8000, dtype=np.float32)))
        final = pipeline.finish()
        if final is not None:
            updates.append(final)
        for update in updates:
            worker._apply_streaming_update(update, pipeline, merger)
        assert pipeline.buffer_seconds <= 30.0
        assert pipeline.committed_text.count("bóng em") == 30
        assert len(window.stats) == 30
        assert window.matches_table.rowCount() == 30
        assert alerter.alerts == 30
    finally:
        window.close()
        qapp.processEvents()


def test_tentative_text_is_shown_but_never_counted(qapp, monkeypatch, tmp_path):
    alerter = RecordingAlerter()
    window = make_window(qapp, monkeypatch, tmp_path, alerter=alerter)
    window.keyword_input.setPlainText("quốc thái")
    try:
        window._on_tentative("quốc thái")
        assert "quốc thái" in window.tentative_label.text()
        assert len(window.stats) == 0
        assert window.matches_table.rowCount() == 0
        assert alerter.alerts == 0
    finally:
        window.close()
        qapp.processEvents()


# ------------------------------------------------- signature-exact fake
def test_sound_transcriber_signature_matches_real_groq_engine(qapp):
    real = inspect.signature(GroqEngine.transcribe)
    fake = inspect.signature(SoundTranscriber.transcribe)

    def shape(signature):
        return [
            (name, parameter.kind, parameter.default)
            for name, parameter in signature.parameters.items()
        ]

    assert shape(fake) == shape(real)
    # The worker wiring must succeed with that exact signature: any extra
    # keyword would raise TypeError in the fake and record no audio.
    transcriber = SoundTranscriber()
    worker = gui.ListeningWorker(transcriber, lambda: None)
    chunk = AudioChunk(0, 0, 1600, np.ones(1600, dtype=np.float32), 16000)
    worker._infer_chunk(chunk)
    assert len(transcriber.samples) == 1


# ---------------------------------------------------------------- denoise
def test_denoise_module_not_imported_when_off():
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    environment["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [sys.executable, "-c", "import sys, audio_whisper.gui; "
         "assert 'audio_whisper.denoise' not in sys.modules; print('OFF_OK')"],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "OFF_OK" in result.stdout


def test_denoise_fake_is_applied_before_asr_when_on(qapp, monkeypatch, tmp_path):
    transcriber = SoundTranscriber()
    worker = gui.ListeningWorker(transcriber, lambda: None)
    calls = []

    class FakeDenoiser:
        def denoise(self, samples, sample_rate=16000):
            calls.append(int(sample_rate))
            return np.zeros_like(samples)

    worker._denoiser = FakeDenoiser()
    worker.denoise_enabled = True
    chunk = AudioChunk(0, 0, 1600, np.ones(1600, dtype=np.float32), 16000)
    worker._infer_chunk(chunk)
    assert calls == [16000]
    assert transcriber.samples and transcriber.samples[0].sum() == 0

    window = make_window(qapp, monkeypatch, tmp_path)
    try:
        worker2 = gui.ListeningWorker(transcriber, lambda: None)
        window._configure_worker(worker2)
        assert worker2.denoise_enabled is False
        window.denoise_checkbox.setChecked(True)
        window._configure_worker(worker2)
        assert worker2.denoise_enabled is True
    finally:
        window.close()
        qapp.processEvents()


# ------------------------------------------------- models except TypeError
def test_emit_uses_signature_not_exception_retry(tmp_path):
    modern, legacy = [], []
    models._emit(lambda done, total: modern.append((done, total)), 5, 10)
    models._emit(lambda done: legacy.append(done), 5, 10)
    assert modern == [(5, 10)] and legacy == [5]
    source = (ROOT / "audio_whisper" / "models.py").read_text(encoding="utf-8")
    assert "except (TypeError,):  # not a transcribe fallback" not in source
    assert "except " + "TypeError" not in source
