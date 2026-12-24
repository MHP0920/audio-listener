"""v2 engine tests: mocked HTTP only, no real keys, no network, no spending."""

from __future__ import annotations

import json
import os
import stat
import types

import numpy as np
import pytest

from audio_whisper import engines
from audio_whisper.engines import (
    AllKeysExhausted,
    AuthError,
    GroqEngine,
    HttpResponse,
    KeyPool,
    KeyStore,
    LocalEngine,
    ModelNotInstalled,
    OpenAICompatEngine,
    VadConfig,
    VadSegmenter,
    BoundedSegmentQueue,
    build_initial_prompt,
    is_hallucination,
    mask_key,
    split_for_upload,
    strip_overlap,
)


class ScriptedTransport:
    """Deterministic HttpTransport returning scripted responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def request(self, method, url, headers, body=None, timeout=60.0):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers),
                "body": body,
                "timeout": timeout,
            }
        )
        if not self.responses:
            raise AssertionError("unexpected extra HTTP request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class NoKeyring:
    def get_password(self, service, username):
        raise RuntimeError("keyring unavailable")

    def set_password(self, service, username, value):
        raise RuntimeError("keyring unavailable")

    def delete_password(self, service, username):
        raise RuntimeError("keyring unavailable")


def wav_response(text: str, status: int = 200, headers=None) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers=headers or {},
        body=json.dumps({"text": text}).encode(),
    )


# ------------------------------------------------------------------ keys
def test_key_file_is_0600_and_round_trips(tmp_path):
    path = tmp_path / "config" / "secrets.json"
    store = KeyStore(path, keyring_module=NoKeyring())
    keys = ["gsk_one_123456789", "gsk_two_987654321", "gsk_one_123456789"]
    result = store.save_groq_keys(keys)
    assert result == path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert store.load_groq_keys() == ["gsk_one_123456789", "gsk_two_987654321"]
    text = path.read_text()
    assert "gsk_one_123456789" in text  # stored, never logged
    assert "gsk_one_123456789" not in json.dumps(store.masked_keys(keys))


def test_keyring_is_preferred_and_masks(tmp_path):
    saved = {}

    class FakeKeyring:
        def get_password(self, service, username):
            return saved.get("value", "")

        def set_password(self, service, username, value):
            saved["value"] = value

        def delete_password(self, service, username):
            saved.pop("value", None)

    store = KeyStore(tmp_path / "secrets.json", keyring_module=FakeKeyring())
    assert store.save_groq_keys(["gsk_aaaa1111", "gsk_bbbb2222"]) is None
    assert store.load_groq_keys() == ["gsk_aaaa1111", "gsk_bbbb2222"]
    assert not (tmp_path / "secrets.json").exists()
    assert mask_key("gsk_aaaa1111").startswith("gsk_")
    assert "aaaa" not in mask_key("gsk_aaaa1111")


def test_key_pool_least_used_rotation_and_cooldown():
    now = [0.0]
    pool = KeyPool(["a", "b"], clock=lambda: now[0])
    first = pool.acquire()
    second = pool.acquire()
    third = pool.acquire()
    assert [first.key, second.key, third.key] == ["a", "b", "a"]
    delay = pool.record_rate_limit("a", 30.0)
    assert delay == 30.0
    assert pool.acquire().key == "b"
    assert pool.acquire().key == "b"
    pool.record_rate_limit("b", 5.0)
    assert pool.acquire() is None
    now[0] = 5.0
    assert pool.acquire().key == "b"
    now[0] = 30.0
    assert pool.acquire().key == "a"
    assert pool.statuses[0].failures == 1
    assert pool.statuses[1].uses >= 2


def test_key_pool_auth_failure_disables_key():
    pool = KeyPool(["a", "b"])
    pool.record_auth_failure("a")
    assert pool.acquire().key == "b"
    assert pool.acquire().key == "b"  # available key may be reused
    assert all(item.key != "a" for item in [pool.acquire()] if item)
    assert pool.statuses[0].disabled is True


def test_retry_after_and_rate_limit_headers_parse():
    assert engines.parse_retry_after({"Retry-After": "17"}) == 17.0
    assert engines.parse_retry_after({"x-ratelimit-reset-requests": "1m30s"}) == 90.0
    assert engines.parse_duration("2m59.5s") == 179.5


# ------------------------------------------------------------------ groq
def test_groq_rotates_on_429_then_succeeds():
    transport = ScriptedTransport(
        [
            HttpResponse(
                429,
                {"retry-after": "12", "x-ratelimit-remaining-requests": "0"},
                b'{"error":{"message":"rate limited"}}',
            ),
            wav_response("Xin chào các bạn"),
        ]
    )
    sleeps: list[float] = []
    engine = GroqEngine(
        ["gsk_key_one", "gsk_key_two"],
        transport=transport,
        sleeper=sleeps.append,
        max_retries=2,
    )
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == "Xin chào các bạn"
    assert len(transport.calls) == 2
    auth = [call["headers"]["Authorization"] for call in transport.calls]
    assert auth == ["Bearer gsk_key_one", "Bearer gsk_key_two"]
    statuses = engine.key_pool.statuses
    assert statuses[0].cooldown_until > 0
    assert statuses[1].successes == 1
    assert sleeps, "429 must trigger a bounded backoff sleep"


def test_groq_auth_failure_skips_key_and_never_logs_it(caplog):
    transport = ScriptedTransport(
        [HttpResponse(401, {}, b'{"error":{"message":"bad key"}}'), wav_response("ok")]
    )
    engine = GroqEngine(
        ["gsk_secret_one", "gsk_secret_two"], transport=transport, max_retries=2
    )
    caplog.set_level("DEBUG")
    assert engine.transcribe(np.zeros(1600, dtype=np.float32)).text == "ok"
    assert engine.key_pool.statuses[0].disabled is True
    assert "gsk_secret_one" not in caplog.text
    assert "gsk_secret_two" not in caplog.text


def test_groq_all_keys_exhausted_reports_cooldown():
    transport = ScriptedTransport(
        [
            HttpResponse(429, {"retry-after": "9"}, b"{}"),
            HttpResponse(429, {"retry-after": "9"}, b"{}"),
        ]
    )
    engine = GroqEngine(
        ["k1", "k2"], transport=transport, sleeper=lambda _s: None, max_retries=2
    )
    with pytest.raises(AllKeysExhausted) as error:
        engine.transcribe(np.zeros(1600, dtype=np.float32))
    assert error.value.seconds == pytest.approx(9.0, abs=0.5)


def test_groq_model_list_live_and_fallback():
    payload = {
        "data": [
            {"id": "whisper-large-v3-turbo"},
            {"id": "whisper-large-v3"},
            {"id": "llama-3.1-8b-instant"},
        ]
    }
    live = ScriptedTransport(
        [HttpResponse(200, {}, json.dumps(payload).encode())]
    )
    engine = GroqEngine(["k"], transport=live)
    assert engine.list_models() == ["whisper-large-v3", "whisper-large-v3-turbo"]
    assert live.calls[0]["url"].endswith("/models")

    failing = ScriptedTransport([HttpResponse(500, {}, b"{}")])
    engine2 = GroqEngine(["k"], transport=failing)
    assert engine2.list_models() == list(GroqEngine.static_models())


# ------------------------------------------------------- openai-compatible
def test_openai_compatible_success_url_and_fields():
    transport = ScriptedTransport([wav_response("xin chào")])
    engine = OpenAICompatEngine(
        base_url="http://localhost:9000",
        api_key="sk-local-secret",
        model="whisper-1",
        transport=transport,
    )
    result = engine.transcribe(np.zeros(1600, dtype=np.float32), prompt="khẩn cấp")
    assert result.text == "xin chào"
    call = transport.calls[0]
    assert call["url"] == "http://localhost:9000/v1/audio/transcriptions"
    assert call["headers"]["Authorization"] == "Bearer sk-local-secret"
    assert b'name="model"' in call["body"]
    assert b"whisper-1" in call["body"]
    assert b'name="prompt"' in call["body"]


def test_openai_compatible_retries_429_then_succeeds():
    transport = ScriptedTransport(
        [HttpResponse(429, {"retry-after": "3"}, b"{}"), wav_response("ok")]
    )
    sleeps: list[float] = []
    engine = OpenAICompatEngine(
        base_url="https://api.example.com/v1",
        api_key="sk-x",
        model="m",
        transport=transport,
        sleeper=sleeps.append,
        max_retries=3,
    )
    assert engine.transcribe(np.zeros(1600, dtype=np.float32)).text == "ok"
    assert sleeps == [3.0]


def test_openai_compatible_auth_error():
    transport = ScriptedTransport([HttpResponse(401, {}, b'{"error":"nope"}')])
    engine = OpenAICompatEngine(
        base_url="https://api.example.com",
        api_key="sk-x",
        model="m",
        transport=transport,
    )
    with pytest.raises(AuthError):
        engine.transcribe(np.zeros(1600, dtype=np.float32))


# --------------------------------------------------------------- text
def test_hallucination_filter_keeps_real_vietnamese():
    assert is_hallucination("Hãy subscribe cho kênh Ghiền Mì Gõ")
    assert is_hallucination("")
    assert is_hallucination("cảm ơn các bạn đã xem")
    assert is_hallucination("cảm ơn các bạn đã theo dõi")
    # Repetition alone is normal singing/chorus behaviour and never a
    # hallucination; it only becomes suspicious with low confidence.
    assert not is_hallucination("abc abc abc abc abc")
    assert is_hallucination(
        "abc abc abc abc abc", avg_logprob=-1.5, compression_ratio=3.0
    )
    assert not is_hallucination("Tình huống khẩn cấp cần xử lý ngay")
    assert not is_hallucination("xin chào các bạn")


def test_initial_prompt_and_overlap_dedupe():
    prompt = build_initial_prompt(["xin chào", "khẩn cấp", "xin chào"])
    assert "xin chào" in prompt and "khẩn cấp" in prompt
    assert prompt.count("xin chào") == 1
    assert len(build_initial_prompt(["từ " * 500]).split()) <= 201
    assert strip_overlap("xin chào các bạn", "các bạn hôm nay") == "hôm nay"
    assert strip_overlap("một hai", "ba bốn") == "ba bốn"


# --------------------------------------------------------------- local
def make_model_dir(root, name="small"):
    path = root / name
    path.mkdir(parents=True)
    (path / "model.bin").write_bytes(b"fake")
    (path / "config.json").write_text("{}")
    return path


class FakeWhisperModel:
    instances: list["FakeWhisperModel"] = []

    def __init__(self, model_ref, **kwargs):
        self.model_ref = model_ref
        self.kwargs = kwargs
        self.transcribe_kwargs: dict = {}
        FakeWhisperModel.instances.append(self)

    def transcribe(
        self,
        audio,
        language=None,
        task="transcribe",
        beam_size=5,
        best_of=5,
        patience=1.0,
        length_penalty=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        temperature=(0.0,),
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=True,
        prompt_reset_on_temperature=0.5,
        initial_prompt=None,
        prefix=None,
        suppress_blank=True,
        suppress_tokens=(-1,),
        without_timestamps=False,
        max_initial_timestamp=1.0,
        word_timestamps=False,
        prepend_punctuations="\"'“¿([{-",
        append_punctuations="\"'.。,，!！?？:：”)]}、",
        vad_filter=False,
        vad_parameters=None,
        max_new_tokens=None,
        chunk_length=30,
        clip_timestamps="0",
        hallucination_silence_threshold=None,
        hotwords=None,
        language_detection_threshold=None,
        language_detection_segments=1,
        log_progress=False,
        multilingual=False,
    ):
        self.transcribe_kwargs = {
            "language": language,
            "beam_size": beam_size,
            "temperature": temperature,
            "compression_ratio_threshold": compression_ratio_threshold,
            "log_prob_threshold": log_prob_threshold,
            "no_speech_threshold": no_speech_threshold,
            "condition_on_previous_text": condition_on_previous_text,
            "initial_prompt": initial_prompt,
            "word_timestamps": word_timestamps,
            "vad_filter": vad_filter,
            "vad_parameters": vad_parameters,
            "hotwords": hotwords,
        }
        segments = [
            types.SimpleNamespace(
                start=0.0,
                end=1.0,
                text="Xin chào các bạn",
                avg_logprob=-0.2,
                no_speech_prob=0.1,
                compression_ratio=1.1,
            ),
            types.SimpleNamespace(
                start=1.0,
                end=1.5,
                text="Hãy subscribe cho kênh Ghiền Mì Gõ",
                avg_logprob=-1.5,
                no_speech_prob=0.9,
                compression_ratio=3.5,
            ),
        ]
        return iter(segments), types.SimpleNamespace(language="vi")


def test_local_engine_refuses_to_download_when_model_missing(tmp_path):
    engine = LocalEngine("small", models_dir=tmp_path, allow_download=False)
    with pytest.raises(ModelNotInstalled) as error:
        engine.load()
    assert "not installed" in str(error.value)
    assert "audio_whisper.models install" in str(error.value)


def test_local_engine_offline_load_and_tuning(tmp_path):
    FakeWhisperModel.instances.clear()
    make_model_dir(tmp_path)
    ticks = iter([10.0, 10.5])
    engine = LocalEngine(
        "small",
        device="cpu",
        language="vi",
        keywords=["xin chào", "khẩn cấp"],
        models_dir=tmp_path,
        model_factory=FakeWhisperModel,
        clock=lambda: next(ticks),
    )
    engine.load()
    model = FakeWhisperModel.instances[-1]
    assert model.kwargs["local_files_only"] is True
    assert model.kwargs["compute_type"] == "int8"
    assert str(tmp_path / "small") == model.model_ref
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == "Xin chào các bạn"
    assert result.rtf == pytest.approx(0.5)
    kwargs = model.transcribe_kwargs
    assert kwargs["language"] == "vi"
    assert kwargs["vad_filter"] is False  # C1: no implicit VAD default
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["beam_size"] == 2
    assert kwargs["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    assert kwargs["no_speech_threshold"] == pytest.approx(0.6)
    assert kwargs["log_prob_threshold"] == pytest.approx(-1.0)
    assert kwargs["compression_ratio_threshold"] == pytest.approx(2.4)
    # C3: keywords must never leak into an implicit decoder prompt.
    assert not kwargs["initial_prompt"]
    assert engine.rtf == pytest.approx(0.5)


def test_local_engine_cuda_oom_falls_back(tmp_path):
    make_model_dir(tmp_path, "small")

    class OomThenOk:
        calls: list = []

        def __init__(self, model_ref, **kwargs):
            self.calls.append((model_ref, kwargs))
            if kwargs.get("device") == "cuda":
                raise RuntimeError("CUDA out of memory")
            self.transcribe = FakeWhisperModel(model_ref, **kwargs).transcribe

    engine = LocalEngine(
        "large-v3-turbo",
        device="cuda",
        compute_type="int8_float16",
        models_dir=tmp_path,
        model_factory=OomThenOk,
        fallback_chain=(("small", "int8", "cpu"),),
    )
    engine.load()
    assert engine.device == "cpu"
    assert engine.fallback_used is not None
    assert engine.loaded


def test_vad_segmenter_emits_utterances_once():
    config = VadConfig(
        min_speech_seconds=0.2,
        min_silence_seconds=0.2,
        max_segment_seconds=3.0,
        pad_seconds=0.0,
        overlap_seconds=0.0,
    )
    segmenter = VadSegmenter(config)
    rate = 16000
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate).astype(np.float32)
    silence = np.zeros(rate, dtype=np.float32)
    utterances = []
    for chunk in (tone[: rate // 2], silence[: rate // 4], tone[: rate // 2], silence[: rate // 4]):
        utterances.extend(segmenter.push(chunk))
    utterances.extend(segmenter.flush())
    assert len(utterances) >= 2
    total = sum(item.size for item in utterances)
    assert total <= 2 * rate + 1000, "audio must not be re-transcribed repeatedly"


def test_bounded_queue_drops_oldest_to_bound_latency():
    queue = BoundedSegmentQueue(max_items=2, max_seconds=4.0)
    for _ in range(4):
        queue.push(np.zeros(16000, dtype=np.float32))
    assert len(queue) == 2
    assert queue.dropped_items == 2
    assert queue.dropped_seconds == pytest.approx(2.0)


def test_split_for_upload_overlaps_chunks():
    samples = np.zeros(16000, dtype=np.float32)
    chunks = split_for_upload(samples, max_bytes=6000)
    assert len(chunks) >= 2
    assert sum(chunk.size for chunk in chunks) > samples.size  # overlap


def test_engine_from_settings_local_and_api(tmp_path):
    make_model_dir(tmp_path)
    local = engines.engine_from_settings(
        mode="local", model="small", models_dir=tmp_path, keywords=["a"]
    )
    assert isinstance(local, LocalEngine)
    groq = engines.engine_from_settings(
        mode="api", provider="groq", groq_keys=["k"], transport=ScriptedTransport([])
    )
    assert isinstance(groq, GroqEngine)
    openai = engines.engine_from_settings(
        mode="api",
        provider="openai",
        openai_base_url="http://x",
        openai_api_key="k",
        openai_model="m",
        transport=ScriptedTransport([]),
    )
    assert isinstance(openai, OpenAICompatEngine)


def test_groq_all_keys_disabled_is_auth_error():
    transport = ScriptedTransport(
        [HttpResponse(401, {}, b'{"error":{"message":"bad"}}')]
    )
    engine = GroqEngine(["only_bad_key"], transport=transport, max_retries=1)
    with pytest.raises(AuthError, match="rejected"):
        engine.transcribe(np.zeros(1600, dtype=np.float32))


def test_groq_no_keys_is_auth_error():
    engine = GroqEngine([], transport=ScriptedTransport([]))
    with pytest.raises(AuthError, match="No Groq API keys"):
        engine.transcribe(np.zeros(1600, dtype=np.float32))
