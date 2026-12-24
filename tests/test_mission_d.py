"""Mission D/v5 acceptance tests (fakes only; no network/model/audio spend)."""
from __future__ import annotations
import importlib.util, json, logging, sys, threading, types, wave
from pathlib import Path
import numpy as np
import pytest
from audio_whisper import denoise, discord_notify, engines, gui, presets, streaming, verify_stt
from audio_whisper.capture_pipeline import AudioChunk, RawTranscriptEntry
from audio_whisper.matcher import KeywordMatcher, KeywordSpec, VERDICT_CONFIRMED, VERDICT_IGNORED, VERDICT_POSSIBLE, VERDICTS, parse_keyword_specs, phonetic_syllable_score, verdict_for
from audio_whisper.stats import StatsTracker
@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
class FakeAlerter:
    muted = False
    def stop(self, mute=False): pass
    def unmute(self): pass
    def alert_async(self, *args, **kwargs): pass
class FakeTranscriber:
    def transcribe(self, samples, params=None, *, language=None, prompt=None, merge_previous=False): return []
def make_window(qapp):
    return gui.MainWindow(transcriber_factory=lambda *a, **k: FakeTranscriber(), alerter=FakeAlerter(), stats=StatsTracker())
def make_model_dir(root, name="small"):
    path = root/name; path.mkdir(parents=True, exist_ok=True); (path/"model.bin").write_bytes(b"fake"); (path/"config.json").write_text("{}"); return path
def fake_model_transcribe(self, audio, language=None, task="transcribe", beam_size=5, best_of=5, patience=1.0, length_penalty=1.0, repetition_penalty=1.0, no_repeat_ngram_size=0, temperature=(0.0,), compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6, condition_on_previous_text=True, prompt_reset_on_temperature=0.5, initial_prompt=None, prefix=None, suppress_blank=True, suppress_tokens=(-1,), without_timestamps=False, max_initial_timestamp=1.0, word_timestamps=False, prepend_punctuations="\"'“¿([{-", append_punctuations="\"'.,!?:”)]}、", vad_filter=False, vad_parameters=None, max_new_tokens=None, chunk_length=30, clip_timestamps="0", hallucination_silence_threshold=None, hotwords=None, language_detection_threshold=None, language_detection_segments=1, log_progress=False, multilingual=False):
    self.transcribe_kwargs = {"language": language, "vad_filter": vad_filter, "hotwords": hotwords, "initial_prompt": initial_prompt}
    return iter(self.segments), types.SimpleNamespace(language=language or "vi")
class FakeWhisperModel:
    instances = []
    def __init__(self, model_ref, **kwargs): self.model_ref = model_ref; self.kwargs = kwargs; self.segments = []; FakeWhisperModel.instances.append(self)
    transcribe = fake_model_transcribe
def segment(text, **overrides):
    values = {"start": 0.0, "end": 5.0, "text": text, "avg_logprob": -0.3, "no_speech_prob": 0.02, "compression_ratio": 1.2}; values.update(overrides); return types.SimpleNamespace(**values)
def test_zoom_preset_model_by_device_and_ram():
    assert presets.choose_model_for_preset(presets.PRESET_ZOOM, device="cuda", ram_mb=4096).key == "phowhisper-large-ct2"
    assert presets.choose_model_for_preset(presets.PRESET_ZOOM, device="cpu", ram_mb=16384).key == "phowhisper-medium-ct2"
    assert presets.choose_model_for_preset(presets.PRESET_ZOOM, device="cpu", ram_mb=4096).key == "phowhisper-small-ct2"
    assert presets.get_preset(presets.PRESET_ZOOM).vad_filter is True
def test_music_preset_and_original():
    music = presets.get_preset(presets.PRESET_MUSIC); assert music and music.model_key == "vietlyrics-large-v2" and music.vad_filter is False
    assert presets.card_for(music.model_key).convert is True
    assert presets.get_preset(presets.PRESET_ORIGINAL) and "whisper-original" in presets.get_preset(presets.PRESET_ORIGINAL).model_key
def test_licence_table():
    rows = presets.licence_rows(); assert rows and all(row["licence"] and row["licence_url"].startswith("https://") for row in rows); assert presets.LICENCE_CHECK_DATE
    assert presets.card_for("vietlyrics-large-v2").requires_in_app_download
def test_downloader_progress_cancel_conversion(tmp_path):
    calls = []
    def fetch(url, destination, progress, cancel):
        calls.append(url); destination.write_bytes(b"x"*10)
        if progress: progress(5,10); progress(10,10)
    values = []; target = presets.download_model("vietlyrics-small", tmp_path/"dl", files=("config.json",), fetch=fetch, progress=lambda d,t: values.append((d,t)))
    assert calls and "huggingface.co" in calls[0] and (target/"config.json").is_file() and values
    cancel = threading.Event(); cancel.set()
    with pytest.raises(presets.DownloadCancelled): presets.download_model("vietlyrics-small", tmp_path/"cancel", files=("config.json",), fetch=fetch, cancel=cancel)
    converted = []
    def converter(source, output, progress, cancel):
        converted.append(source); output.mkdir(parents=True, exist_ok=True); (output/"model.bin").write_bytes(b"ct2")
    result = presets.install_preset_model("vietlyrics-small", tmp_path/"installed", fetch=fetch, converter=converter, files=("config.json",))
    assert converted and result == tmp_path/"installed" and (result/"model.bin").is_file()
def test_matcher_partial_name_and_aliases():
    spec = KeywordSpec("Cao Minh Quốc Thái", aliases=("Quốc Thái",), partial_syllables=2, proper_name=True)
    matcher = KeywordMatcher(specs=[spec], threshold=0.80)
    for text in ("quốc tài", "quốc thái", "em cao mình"):
        matches = matcher.find_matches(text); assert matches, text; assert matches[0].keyword == "Cao Minh Quốc Thái"; assert matches[0].match_type in {"full","partial_last","partial_any"}
def test_matcher_anti_false_and_tone():
    matcher = KeywordMatcher(["cô gái"], threshold=0.80); assert matcher.find_matches("có gì cả") == [] and matcher.find_matches("con gái") == []
    matches = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.95).find_matches("thiêu văng bóng em")
    assert len(matches) == 1 and matches[0].matched_text == "thiêu văng bóng em"
def test_phonetic_confusables():
    tone_only = phonetic_syllable_score("thiếu", "thiêu"); confusable = phonetic_syllable_score("thái", "tài"); unrelated = phonetic_syllable_score("cô", "con")
    assert 0.90 <= tone_only < 1.0 and confusable > unrelated and confusable >= 0.70
def test_matcher_accent_fold_matches_diacriticless_asr():
    matcher = KeywordMatcher(["Cao Minh Quốc Thái"], threshold=0.80)
    for text in ("quoc tai", "em cao minh"):
        matches = matcher.find_matches(text); assert matches, text
    folded = KeywordMatcher(["Cao Minh Quoc Thai"], threshold=0.80)
    assert folded.find_matches("Cao Minh Quốc Thái")
    score = phonetic_syllable_score("Quốc", "quoc")
    assert 0.0 < score < 1.0 and score >= 0.90
def test_matcher_accent_fold_keeps_negatives_and_tone_variants():
    matcher = KeywordMatcher(["cô gái"], threshold=0.80)
    assert matcher.find_matches("co gi ca") == []
    assert matcher.find_matches("con gai") == []
    assert matcher.find_matches("co gai")
    matches = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.80).find_matches("thieu vang bong em")
    assert len(matches) == 1
def test_three_levels_sources():
    matcher = KeywordMatcher(["Cao Minh Quốc Thái"], threshold=0.80)
    row = matcher.match_rows("quốc tài", {"groq": 0.95, "google": {"Cao Minh Quốc Thái": 0.70}})[0]
    assert row.level in {VERDICT_CONFIRMED, VERDICT_POSSIBLE} and set(row.sources) >= {"local","groq","google"}
    assert matcher.match_rows("không liên quan", {"groq": 0.1})[0].level == VERDICT_IGNORED
def test_verdict_labels_are_literal_vietnamese():
    assert VERDICT_CONFIRMED == "xác nhận"
    assert VERDICT_POSSIBLE == "có thể"
    assert VERDICT_IGNORED == "bỏ qua"
    assert VERDICTS == ("xác nhận", "có thể", "bỏ qua")
def test_verdict_for_maps_scores_to_literal_strings():
    # fused >= confirm threshold -> xác nhận
    assert verdict_for(0.99) == "xác nhận"
    assert verdict_for(0.85, confirm_threshold=0.85) == "xác nhận"
    # grey zone 0.6 <= score < threshold -> có thể
    assert verdict_for(0.60, confirm_threshold=0.85, possible_threshold=0.60) == "có thể"
    assert verdict_for(0.74, confirm_threshold=0.85, possible_threshold=0.60) == "có thể"
    # below the grey floor -> bỏ qua
    assert verdict_for(0.59, confirm_threshold=0.85, possible_threshold=0.60) == "bỏ qua"
    assert verdict_for(0.10) == "bỏ qua"
def test_hotwords_passed_and_no_leak(tmp_path):
    make_model_dir(tmp_path); FakeWhisperModel.instances.clear()
    engine = engines.LocalEngine("small", models_dir=tmp_path, model_factory=FakeWhisperModel, hotwords="Cao Minh Quốc Thái", use_hotwords=True)
    engine.load(); FakeWhisperModel.instances[-1].segments = [segment("Cao Minh Quốc Thái")]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert FakeWhisperModel.instances[-1].transcribe_kwargs["hotwords"] == "Cao Minh Quốc Thái"
    assert result.text == "Cao Minh Quốc Thái" and result.segments[0].text == "Cao Minh Quốc Thái"
def test_hotword_sanitizer_keeps_single_name_and_confirms(tmp_path):
    make_model_dir(tmp_path); FakeWhisperModel.instances.clear()
    engine = engines.LocalEngine("small", models_dir=tmp_path, model_factory=FakeWhisperModel, hotwords="Cao Minh Quốc Thái", use_hotwords=True)
    engine.load(); FakeWhisperModel.instances[-1].segments = [segment("Cao Minh Quốc Thái")]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == "Cao Minh Quốc Thái"
    row = KeywordMatcher(["Cao Minh Quốc Thái"], threshold=0.80).match_rows(result.text)[0]
    assert row.level == VERDICT_CONFIRMED
    make_model_dir(tmp_path); FakeWhisperModel.instances.clear()
    engine = engines.LocalEngine("small", models_dir=tmp_path, model_factory=FakeWhisperModel, hotwords="thiếu vắng bóng em", use_hotwords=True)
    engine.load(); FakeWhisperModel.instances[-1].segments = [segment("thiêu văng bóng em")]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == "thiêu văng bóng em"
    row = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.80).match_rows(result.text)[0]
    assert row.level == VERDICT_CONFIRMED
def test_hotword_sanitizer_removes_full_prompt_list(tmp_path):
    make_model_dir(tmp_path); FakeWhisperModel.instances.clear()
    hotwords = "Cao Minh Quốc Thái, thiếu vắng bóng em"
    engine = engines.LocalEngine("small", models_dir=tmp_path, model_factory=FakeWhisperModel, hotwords=hotwords, use_hotwords=True)
    engine.load(); FakeWhisperModel.instances[-1].segments = [
        segment("Cao Minh Quốc Thái, thiếu vắng bóng em"),
        segment("Từ khóa cần chú ý: Cao Minh Quốc Thái, thiếu vắng bóng em"),
    ]
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert result.text == "" and [item.text for item in result.segments] == ["", ""]
def test_hotwords_keep_real_sentence(tmp_path):
    make_model_dir(tmp_path); FakeWhisperModel.instances.clear()
    engine = engines.LocalEngine("small", models_dir=tmp_path, model_factory=FakeWhisperModel, hotwords="Cao Minh Quốc Thái", use_hotwords=True)
    engine.load(); FakeWhisperModel.instances[-1].segments = [segment("Hôm nay Cao Minh Quốc Thái phát biểu")]
    assert "Cao Minh Quốc Thái" in engine.transcribe(np.zeros(16000, dtype=np.float32)).text
def test_drop_reason_and_loop():
    assert engines.window_drop_reason("xin chào", no_speech_prob=0.9).rule == "no_speech_prob"
    assert engines.window_drop_reason("xin chào", avg_logprob=-1.5).rule == "avg_logprob"
    assert engines.window_drop_reason("một câu", avg_logprob=-1.5, compression_ratio=3.0).rule == "compression_ratio"
    assert engines.window_drop_reason("đúng rồi đúng rồi đúng rồi", avg_logprob=-1.5, compression_ratio=3.0).rule == "loop"
    assert engines.window_drop_reason("bóng em "*30, avg_logprob=-0.3, compression_ratio=3.0) is None
def test_raw_entry_shows_drop():
    drop = engines.DropReason("no_speech_prob", "> 0.60", 0.9, -0.4, 1.1)
    line = RawTranscriptEntry(chunk_id=1, start=0.0, end=1.0, text="", segment_count=0, drop_reason=drop).format()
    assert "drop:" in line and "no_speech_prob" in line
def test_chunk_ready_appends_once(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "default_evidence_dir", lambda *a, **k: tmp_path/"ev")
    window = make_window(qapp)
    try:
        chunk = AudioChunk(0, 0, 16000, np.zeros(16000, dtype=np.float32), 16000)
        window._on_chunk_ready((chunk, "xin chào", "xin chào")); qapp.processEvents()
        assert window.transcript_view.toPlainText().count("xin chào") == 1
        emitted = {"transcript": 0, "chunk": 0}
        class SignalStub:
            def __init__(self, key): self.key = key
            def emit(self, *args): emitted[self.key] += 1
        class WorkerStub:
            raw_entry = SignalStub("raw")
            rtf_changed = SignalStub("rtf")
            chunk_ready = SignalStub("chunk")
            transcript_ready = SignalStub("transcript")
            _transcriber = types.SimpleNamespace(rtf=None)
        result = types.SimpleNamespace(segments=(), text="một câu", rtf=None)
        merger = types.SimpleNamespace(raw_entries=[], add_result=lambda c,r: [])
        gui.ListeningWorker._apply_chunk(WorkerStub(), chunk, result, merger)
        assert emitted["transcript"] == 0 and emitted["chunk"] == 1
    finally:
        window.close(); qapp.processEvents()
class GrowingTranscriber:
    def __init__(self, token="bóng em"): self.token = token
    def __call__(self, samples): return " ".join([self.token]*max(1, samples.size//3200))
def test_local_agreement_buffer_cadence_no_double_count():
    clock = {"now": 0.0}; streamer = streaming.LocalAgreementStreamer(GrowingTranscriber(), streaming.StreamingConfig(buffer_seconds=30.0, update_interval=1.5), clock=lambda: clock["now"])
    updates = []
    for _ in range(10): clock["now"] += 0.5; updates.extend(streamer.push(np.ones(16000, dtype=np.float32)))
    assert streamer.buffer_seconds <= 30.0
    final = streamer.flush(now=clock["now"]); assert final is not None
    assert streamer.committed_text.count("bóng em") >= 30
def test_streaming_interval_and_fixed_mode():
    clock = {"now": 0.0}; streamer = streaming.LocalAgreementStreamer(GrowingTranscriber(), streaming.StreamingConfig(update_interval=1.5), clock=lambda: clock["now"])
    assert streamer.push(np.ones(1600, dtype=np.float32)) != []; clock["now"] += 0.2; assert streamer.push(np.ones(1600, dtype=np.float32)) == []
    assert len(streaming.fixed_chunks(np.ones(16000*25, dtype=np.float32), 10.0)) >= 3
    assert streaming.FixedChunkStreamer(lambda samples: "ok", chunk_seconds=1.0).push(np.ones(16000*2, dtype=np.float32))
def test_denoise_off_no_import_and_fake_on():
    for name in ("df", "deepfilternet"): sys.modules.pop(name, None)
    assert denoise.load_denoiser(False) is None
    data = np.ones(1600, dtype=np.float32); assert np.array_equal(denoise.apply_denoise(data, enabled=False), data)
    assert "df" not in sys.modules and "deepfilternet" not in sys.modules
    calls = []
    class FakeDenoiser:
        def denoise(self, samples, sample_rate=16000): calls.append(int(sample_rate)); return np.zeros_like(samples)
    fake = FakeDenoiser(); assert denoise.apply_denoise(data, enabled=True, denoiser=fake).sum() == 0; assert calls == [16000]
    assert denoise.apply_denoise(data, enabled=False, denoiser=fake).sum() == 1600
class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""): self.status_code = status_code; self._payload = payload or {}; self.headers = headers or {}; self.text = text
    def json(self): return self._payload
class FakeHttp:
    def __init__(self, responses=None): self.calls = []; self.responses = list(responses or [FakeResponse(200, {"text": "quốc tài"})])
    def post(self, url, headers=None, data=None, files=None, json=None, params=None, timeout=10):
        self.calls.append({"url": url, "headers": headers, "data": data, "files": files, "json": json, "params": params, "timeout": timeout})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
def verify_config(**overrides):
    provider = verify_stt.ProviderConfig(name="groq", enabled=True, api_key="gsk_secret_key_123456", quota=verify_stt.QuotaPolicy(daily_seconds=1000, monthly_seconds=10000, requests_per_minute=10))
    values = {"enabled": True, "consent": True, "grey_low": 0.6, "grey_high": 0.95, "providers": {"groq": provider}, "weights": {"local": 1.0, "groq": 1.0}}; values.update(overrides); return verify_stt.VerificationConfig(**values)
def test_verify_default_off_consent_gate():
    fake = FakeHttp(); verifier = verify_stt.ThirdPartyVerifier(verify_stt.VerificationConfig(), http_post=fake.post)
    outcome = verifier.verify(np.zeros(16000, dtype=np.float32), local_score=0.9, threshold=0.95, phrases=["Cao Minh Quốc Thái"])
    assert outcome.attempted is False and outcome.reason == "disabled"
    consent = verify_stt.ThirdPartyVerifier(verify_config(consent=False), http_post=fake.post)
    assert consent.verify(np.zeros(16000, dtype=np.float32), local_score=0.9, threshold=0.95, phrases=["Cao Minh Quốc Thái"]).reason == "consent_required"
    assert fake.calls == []
def test_verify_grey_zone_fusion_masked_and_quota(tmp_path, caplog):
    fake = FakeHttp(); store = verify_stt.QuotaStore(tmp_path/"quota.json", clock=lambda: 1000.0)
    verifier = verify_stt.ThirdPartyVerifier(verify_config(), http_post=fake.post, quota_store=store)
    with caplog.at_level(logging.INFO): outcome = verifier.verify(np.zeros(16000*20, dtype=np.float32), local_score=0.9, threshold=0.95, phrases=["Cao Minh Quốc Thái"], center_seconds=10.0)
    assert outcome.attempted and outcome.sources["groq"] > 0 and outcome.verdict in {VERDICT_CONFIRMED, VERDICT_POSSIBLE}
    assert fake.calls and "api.groq.com" in fake.calls[0]["url"] and "gsk_secret_key_123456" not in caplog.text
    assert json.loads((tmp_path/"quota.json").read_text())["providers"]["groq"]["seconds_day"] > 0
def test_verify_quota_auto_stop_and_plugin(tmp_path):
    provider = verify_stt.ProviderConfig(name="plugin", enabled=True, api_key="plugin-key-123", quota=verify_stt.QuotaPolicy(daily_seconds=10, stop_fraction=0.9))
    class PluginProvider(verify_stt.SttProvider):
        name = "plugin"
        def transcribe(self, audio_wav, *, phrases=(), timeout=None): return "quốc tài"
    verify_stt.register_provider("plugin", PluginProvider); store = verify_stt.QuotaStore(tmp_path/"q.json", clock=lambda: 1000.0)
    verifier = verify_stt.ThirdPartyVerifier(verify_config(providers={"plugin": provider}), quota_store=store)
    audio = np.zeros(16000*20, dtype=np.float32)
    assert verifier.verify(audio, local_score=0.7, threshold=0.95, phrases=["Cao Minh Quốc Thái"]).attempted
    second = verifier.verify(audio, local_score=0.7, threshold=0.95, phrases=["Cao Minh Quốc Thái"])
    assert second.reason == "all_sources_failed" and any(item.error == "daily_quota" for item in second.results)
class FakeClock:
    def __init__(self): self.value = 0.0; self.sleeps = []
    def __call__(self): return self.value
    def sleep(self, seconds): self.sleeps.append(float(seconds)); self.value += float(seconds)
class DiscordHttp:
    def __init__(self, responses=None): self.calls = []; self.responses = list(responses or [])
    def post(self, url, data=None, files=None, json=None, timeout=10):
        self.calls.append({"url": url, "data": data, "files": files, "json": json})
        return self.responses.pop(0) if self.responses else FakeResponse(204)
def test_discord_payload_time_sources_coalescing():
    match = discord_notify.DiscordMatch(keyword="Cao Minh Quốc Thái", sentence="em cao mình", sources={"local":0.8,"groq":0.9})
    text = json.dumps(discord_notify.build_payload(match), ensure_ascii=False)
    assert "Cao Minh Quốc Thái" in text and "+07:00" in discord_notify.vietnam_time(match.timestamp) and "groq=0.90" in text
    clock = FakeClock(); http = DiscordHttp(); notifier = discord_notify.DiscordNotifier(["https://discord.com/api/webhooks/123/secret-token"], post=http.post, clock=clock, sleeper=clock.sleep, start_worker=False)
    notifier.enqueue(match); clock.value += 0.5
    notifier.enqueue(discord_notify.DiscordMatch(keyword="Cao Minh Quốc Thái", sentence="quốc tài", sources={"local":0.9}))
    assert notifier.pending_count == 1 and notifier.process_pending() == 1 and len(http.calls) == 1
    assert "quốc tài" in json.dumps(http.calls[0]["json"], ensure_ascii=False)
def test_discord_rate_limit_retry_after_masked(caplog):
    clock = FakeClock(); http = DiscordHttp([FakeResponse(429, headers={"Retry-After":"1"}), FakeResponse(204)])
    notifier = discord_notify.DiscordNotifier(["https://discord.com/api/webhooks/123/secret-token"], post=http.post, clock=clock, sleeper=clock.sleep, start_worker=False)
    with caplog.at_level(logging.WARNING):
        assert notifier.enqueue(discord_notify.DiscordMatch(keyword="A", sentence="a")); assert notifier.process_pending() == 1
    assert 1.0 in clock.sleeps and len(http.calls) == 2 and "secret-token" not in caplog.text
    clock2 = FakeClock(); http2 = DiscordHttp(); notifier2 = discord_notify.DiscordNotifier(["https://discord.com/api/webhooks/123/token2"], post=http2.post, clock=clock2, sleeper=clock2.sleep, start_worker=False)
    for index in range(6): notifier2.enqueue(discord_notify.DiscordMatch(keyword=f"k{index}", sentence="x"))
    assert notifier2.process_pending() == 6 and clock2.sleeps and clock2.sleeps[0] >= 1.9
def test_discord_wav_and_test_button(tmp_path):
    wav = tmp_path/"clip.wav"; wav.write_bytes(b"RIFF" + b"0"*100); http = DiscordHttp()
    notifier = discord_notify.DiscordNotifier(["https://discord.com/api/webhooks/1/t"], post=http.post, start_worker=False)
    notifier.enqueue(discord_notify.DiscordMatch(keyword="A", sentence="a", wav_path=str(wav)))
    assert notifier.process_pending() == 1 and http.calls[0]["files"]["file"][1] == wav.read_bytes()
    assert notifier.send_test() and notifier.process_pending() == 1 and "TEST" in json.dumps(http.calls[-1]["json"], ensure_ascii=False)
def _load_eval_module():
    path = Path(__file__).resolve().parents[1]/"tools"/"eval_offline.py"; spec = importlib.util.spec_from_file_location("eval_offline_mission_d", path)
    module = importlib.util.module_from_spec(spec); assert spec.loader is not None; sys.modules[spec.name] = module; spec.loader.exec_module(module); return module
def test_eval_metrics_and_mock_grid(tmp_path):
    module = _load_eval_module(); assert module.word_error_rate("a b c", "a b c") == 0.0 and module.word_error_rate("a b c", "a x c") == pytest.approx(1/3)
    entries, tts_status = module.build_synthetic_samples(tmp_path)
    samples = [module.EvalSample(entry["wav"], entry["reference"], tuple(entry["keywords"]), entry["snr_db"], entry["tts"]) for entry in entries]
    assert len(samples) == 3
    cells = module.run_grid(samples, simulate_real=True); assert cells and any(cell["status"] == "NOT MEASURED" for cell in cells)
    paths = module.write_outputs(tmp_path/"out", cells, samples=samples, tts_status=tts_status)
    assert paths["results"].is_file() and paths["csv"].is_file() and "NOT MEASURED" in paths["summary"].read_text(encoding="utf-8")
def test_eval_cli(tmp_path):
    module = _load_eval_module(); out = tmp_path/"cli-out"; assert module.main(["--out", str(out), "--mock", "--synthetic"]) == 0
    assert (out/"results.json").is_file() and (out/"summary.md").is_file() and (out/"per_cell.csv").is_file()
def test_counts_not_doubled_for_bell_stats_table_discord(qapp):
    class RecordingAlerter(FakeAlerter):
        def __init__(self): self.alerts = 0
        def alert_async(self, *args, **kwargs): self.alerts += 1
    class FakeNotifier:
        def __init__(self): self.items = []
        def enqueue(self, item): self.items.append(item); return True
    alerter = RecordingAlerter()
    window = gui.MainWindow(transcriber_factory=lambda *a, **k: FakeTranscriber(), alerter=alerter, stats=StatsTracker())
    try:
        notifier = FakeNotifier(); window.discord_notifier = notifier
        window.keyword_input.setPlainText("Cao Minh Quốc Thái")
        matches = window.feed_transcript("Cao Minh Quốc Thái phát biểu")
        assert len(matches) == 1
        assert window.stats.overall_counts() == {"Cao Minh Quốc Thái": 1}
        assert window.matches_table.rowCount() == 1
        assert alerter.alerts == 1 and len(notifier.items) == 1
    finally:
        window.close(); qapp.processEvents()
def test_streaming_thirty_genuine_repetitions_counted_once():
    streamer = streaming.LocalAgreementStreamer(lambda samples: "bóng em "*30, streaming.StreamingConfig(update_interval=1.0), clock=lambda: 1.0)
    streamer.push(np.ones(16000, dtype=np.float32))
    update = streamer.flush(now=2.0)
    assert update is not None
    assert streamer.committed_text.count("bóng em") == 30
def test_loop_is_labelled_and_counted_once_in_merger():
    from audio_whisper.capture_pipeline import TranscriptMerger
    from audio_whisper.engines import DropReason, SegmentResult, TranscriptionResult
    chunk = AudioChunk(0, 0, 16000, np.zeros(16000, dtype=np.float32), 16000)
    drop = DropReason("loop", "test", 0.1, -1.5, 3.0)
    segments = tuple(
        SegmentResult(0, 1, "đúng rồi", avg_logprob=-1.5, compression_ratio=3.0, drop_reason=drop)
        for _ in range(3)
    )
    merger = TranscriptMerger()
    new = merger.add_result(chunk, TranscriptionResult(text="", segments=segments))
    assert len(new) == 1
    assert [entry.post_filter_count for entry in merger.raw_entries] == [1, 0, 0]


def test_matcher_nodiac_negatives_all_accent_forms():
    """Unaccented keywords must reject coda/rhyme lookalikes too."""
    for keyword in ("co gai", "cô gái", "Co Gai"):
        matcher = KeywordMatcher([keyword], threshold=0.80)
        for text in ("co gi ca", "con gai", "cô gi ca", "con gái", "có gì cả"):
            assert matcher.find_matches(text) == [], (keyword, text)
            row = matcher.match_rows(text, candidate_floor=0.60)[0]
            assert row.level != VERDICT_CONFIRMED, (keyword, text, row.level)
        for text in ("co gai", "cô gái", "Co Gai"):
            assert matcher.find_matches(text), (keyword, text)
    phrase = KeywordMatcher(["thiếu vắng bóng em"], threshold=0.80)
    for text in (
        "thiêu văng bóng em",
        "thieu vang bong em",
        "thiu vang bong em",
        "tiếu vằng bóng đem",
    ):
        assert phrase.find_matches(text), text
    cuong = phrase.match_rows("thiếu vắng cuống em", candidate_floor=0.60)[0]
    assert cuong.level != VERDICT_CONFIRMED


def test_matcher_lowercase_partial_default_depends_on_syllables():
    """Typed lowercase names get the same partial default as capitalised ones."""
    for keyword in ("cao minh quốc thái", "Cao Minh Quốc Thái", "CAO MINH QUỐC THÁI"):
        matcher = KeywordMatcher([keyword], threshold=0.80)
        for text in ("quốc thái", "quốc tai", "em cao minh"):
            matches = matcher.find_matches(text)
            assert matches, (keyword, text)
            assert matches[0].keyword == keyword
    explicit = KeywordSpec("cao minh quốc thái", partial_syllables=0)
    assert KeywordMatcher(specs=[explicit], threshold=0.80).find_matches("quốc thái") == []
    short = KeywordMatcher(["co gai"], threshold=0.80)
    assert short.find_matches("co gai")
    assert short.find_matches("con gai") == []


def test_gui_keyword_syntax_alias_partial_and_plain(qapp):
    """The GUI keyword box parses aliases and partial=N, not only the API."""
    window = make_window(qapp)
    try:
        window._save_match_evidence = lambda *args, **kwargs: None
        window.keyword_input.setPlainText(
            "Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2"
        )
        tooltip = window.keyword_input.toolTip()
        placeholder = window.keyword_input.placeholderText()
        assert "alias:" in tooltip and "partial=N" in tooltip
        assert "alias:" in placeholder and "partial=2" in placeholder

        # The alias declared in the text box matches through the real
        # feed_transcript path and is counted exactly once.
        window._match_context = ""
        matches = window.feed_transcript("anh Tèo")
        assert isinstance(window.matcher, KeywordMatcher)
        assert len(matches) == 1
        assert matches[0].keyword == "Cao Minh Quốc Thái"
        assert matches[0].matched_alias == "anh Tèo"
        assert window.stats.overall_counts() == {"Cao Minh Quốc Thái": 1}
        assert window.matches_table.rowCount() == 1

        # partial=N from the box is honoured: a two-syllable keyword with no
        # partial rule never matches a single syllable, partial=1 does.
        window.keyword_input.setPlainText("Quốc Thái")
        window._match_context = ""
        assert window.feed_transcript("thái") == []
        window.keyword_input.setPlainText("Quốc Thái | partial=1")
        window._match_context = ""
        assert window.feed_transcript("thái")
        assert window.stats.overall_counts()["Quốc Thái"] == 1

        # Plain text without ``|`` keeps the old comma-separated parsing and
        # the old syllable-count defaults.
        window.keyword_input.setPlainText("quốc thái, thiếu vắng bóng em")
        specs = parse_keyword_specs(window.keyword_input.toPlainText())
        assert [
            (spec.text, spec.partial_syllables, spec.aliases)
            for spec in specs
        ] == [("quốc thái", 0, ()), ("thiếu vắng bóng em", 2, ())]
        window._match_context = ""
        assert window.feed_transcript("quốc thái")
        assert window.stats.overall_counts()["quốc thái"] == 1
    finally:
        window.close()
        qapp.processEvents()


def test_gui_keyword_syntax_hotwords_strip_options(qapp):
    """Hotwords receive only canonical keyword/alias text, never option syntax."""
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText(
            "Cao Minh Quốc Thái | alias: anh Tèo; Thái | partial=2"
        )
        # opt-in only: an unticked box must keep names out of the model prompt
        params = window._transcribe_params("vi")
        assert params.use_hotwords is False and params.hotwords == ""
        window.hotwords_checkbox.setChecked(True)
        params = window._transcribe_params("vi")
        assert params.use_hotwords is True
        assert params.hotwords == "Cao Minh Quốc Thái, anh Tèo, Thái"
        for marker in ("|", "alias:", "partial="):
            assert marker not in params.hotwords
    finally:
        window.close()
        qapp.processEvents()


def test_grey_reachable_feed_possible_row_not_counted_but_verified(qapp):
    """The GUI feed must expose 0.6..threshold hits as grey, not miss them."""
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("cao minh dinh mì")
        window.verify_grey_low_spin.setValue(0.60)
        window.verify_possible_spin.setValue(0.60)
        window.verify_confirm_spin.setValue(0.85)
        window._save_match_evidence = lambda *args, **kwargs: None
        verified = []

        def fake_verify(chunk, match, decision):
            verified.append((match.keyword, decision.score, decision.level))
            return None

        window._verify_grey_match = fake_verify
        chunk = AudioChunk(0, 0, 16000, np.zeros(16000, dtype=np.float32), 16000)
        matches = window.feed_transcript("ring my", chunk=chunk)
        assert len(matches) == 1
        assert matches[0].similarity == pytest.approx(0.648, abs=0.002)
        assert window.matches_table.rowCount() == 1
        assert window.matches_table.item(0, 7).text() == "có thể"
        assert window.stats.overall_counts() == {}
        assert verified and verified[0][0] == "cao minh dinh mì"

        # A score below the possible threshold is still shown, but ignored.
        window.verify_possible_spin.setValue(0.70)
        window._verify_grey_match = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ignored row must not be verified")
        )
        second = window.feed_transcript("ring my", chunk=chunk)
        assert len(second) == 1
        assert window.matches_table.rowCount() == 2
        assert window.matches_table.item(1, 7).text() == "bỏ qua"
        assert window.stats.overall_counts() == {}
    finally:
        window.close()
        qapp.processEvents()


def test_feed_transcript_level_is_per_occurrence_not_keyword_best(qapp):
    """A weak occurrence must not inherit the keyword's best (confirmed) row."""
    class RecordingAlerter(FakeAlerter):
        def __init__(self):
            self.alerts = 0
        def alert_async(self, *args, **kwargs):
            self.alerts += 1
    class FakeNotifier:
        def __init__(self):
            self.items = []
        def enqueue(self, item):
            self.items.append(item)
            return True
    alerter = RecordingAlerter()
    window = gui.MainWindow(
        transcriber_factory=lambda *a, **k: FakeTranscriber(),
        alerter=alerter, stats=StatsTracker(),
    )
    try:
        notifier = FakeNotifier()
        window.discord_notifier = notifier
        window.keyword_input.setPlainText("thiếu vắng bóng em")
        window.verify_confirm_spin.setValue(0.85)
        window.verify_possible_spin.setValue(0.60)
        window.verify_grey_low_spin.setValue(0.60)
        window._save_match_evidence = lambda *args, **kwargs: None
        verified = []
        def fake_verify(chunk, match, decision):
            verified.append((match.similarity, decision.level))
            return None
        window._verify_grey_match = fake_verify
        chunk = AudioChunk(0, 0, 16000, np.zeros(16000, dtype=np.float32), 16000)
        matches = window.feed_transcript(
            "thiếu vắng bóng em rồi thiếu vắng cuống em", chunk=chunk
        )
        assert isinstance(window.matcher, KeywordMatcher)
        assert [round(m.similarity, 2) for m in matches] == [1.0, 0.79]
        # The 0.79 occurrence is grey: shown and verified, but never counted.
        assert verified == [(pytest.approx(0.79), VERDICT_POSSIBLE)]
        assert window.matches_table.rowCount() == 2
        assert window.matches_table.item(0, 7).text() == "xác nhận"
        assert window.matches_table.item(1, 7).text() == "có thể"
        assert window.matches_table.item(0, 8).text() == "local=1.00"
        assert window.matches_table.item(1, 8).text() == "local=0.79"
        assert window.stats.overall_counts() == {"thiếu vắng bóng em": 1}
        assert alerter.alerts == 1
        assert len(notifier.items) == 1
        assert notifier.items[0].level == VERDICT_CONFIRMED
    finally:
        window.close()
        qapp.processEvents()


def test_gui_matches_table_literal_levels_one_row_each(qapp):
    """The matches table pins the literal Vietnamese labels, one row per level,
    each with its per-source score text."""
    window = make_window(qapp)
    try:
        window.keyword_input.setPlainText("thiếu vắng bóng em")
        window.verify_grey_low_spin.setValue(0.60)
        window.verify_possible_spin.setValue(0.60)
        window.verify_confirm_spin.setValue(0.85)
        window._save_match_evidence = lambda *args, **kwargs: None
        window._verify_grey_match = lambda *args, **kwargs: None
        chunk = AudioChunk(0, 0, 16000, np.zeros(16000, dtype=np.float32), 16000)
        # 1.0 >= 0.85 -> xác nhận
        window._match_context = ""
        window.feed_transcript("thiếu vắng bóng em", chunk=chunk)
        # 0.79 in grey zone [0.60, 0.85) -> có thể
        window._match_context = ""
        window.feed_transcript("thiếu vắng cuống em", chunk=chunk)
        # raise the possible threshold: 0.79 < 0.80 -> bỏ qua
        window.verify_possible_spin.setValue(0.80)
        window._match_context = ""
        window.feed_transcript("thiếu vắng cuống em", chunk=chunk)
        levels = [
            window.matches_table.item(row, 7).text()
            for row in range(window.matches_table.rowCount())
        ]
        assert levels == ["xác nhận", "có thể", "bỏ qua"]
        assert window.matches_table.item(0, 8).text() == "local=1.00"
        assert window.matches_table.item(1, 8).text() == "local=0.79"
        assert window.matches_table.item(2, 8).text() == "local=0.79"
    finally:
        window.close()
        qapp.processEvents()
