"""Optional third-party STT verification for grey-zone matches (v5)."""
from __future__ import annotations
import base64, io, json, logging, os, threading, time, wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence
import numpy as np
from .matcher import VERDICT_CONFIRMED, VERDICT_IGNORED, VERDICT_POSSIBLE, phonetic_phrase_score, verdict_for
logger = logging.getLogger(__name__)
DEFAULT_GREY_LOW = 0.60
DEFAULT_CLIP_BEFORE = 3.0
DEFAULT_CLIP_AFTER = 3.0
DEFAULT_MIN_CLIP_SECONDS = 10.0
DEFAULT_TIMEOUT = 15.0
class VerificationError(RuntimeError): pass
class ProviderError(VerificationError): pass
class ConsentRequired(VerificationError): pass
def mask_key(value):
    if not value: return ""
    text = str(value)
    return "*" * len(text) if len(text) <= 8 else f"{text[:4]}…{text[-4:]}"
def mask_url(url):
    if not url: return ""
    text = str(url); scheme, sep, rest = text.partition("://")
    if not sep: return "***"
    host, slash, _ = rest.partition("/")
    return f"{scheme}{sep}{host}{slash}***" if slash else f"{scheme}{sep}{host}"
@dataclass(frozen=True)
class QuotaPolicy:
    monthly_seconds: float = 0.0
    daily_seconds: float = 0.0
    requests_per_minute: int = 0
    stop_fraction: float = 0.9
@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    reason: str = ""
    warning: str = ""
class QuotaStore:
    def __init__(self, path=None, *, clock=time.time):
        self.path = Path(path).expanduser() if path else None
        self.clock = clock; self._lock = threading.RLock(); self._data = {"providers": {}}
        self._load()
    def _load(self):
        if self.path is None or not self.path.is_file(): return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict): self._data = payload
        except Exception as exc:
            logger.warning("quota file unreadable (%s): starting counters at 0", exc)
            self._data = {"providers": {}}
    def _save(self):
        if self.path is None: return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)
    def _provider(self, name):
        providers = self._data.setdefault("providers", {}); entry = providers.setdefault(str(name), {}); return entry
    def _rollover(self, entry):
        now = datetime.now(timezone.utc)
        day = now.strftime("%Y-%m-%d"); month = now.strftime("%Y-%m")
        if entry.get("day") != day: entry["day"] = day; entry["seconds_day"] = 0.0
        if entry.get("month") != month: entry["month"] = month; entry["seconds_month"] = 0.0
        requests = entry.get("requests") if isinstance(entry.get("requests"), list) else []
        cutoff = self.clock() - 60.0
        entry["requests"] = [float(item) for item in requests if float(item) >= cutoff]
    def decision(self, provider, seconds, policy):
        with self._lock:
            entry = self._provider(provider); self._rollover(entry)
            used_day = float(entry.get("seconds_day") or 0.0); used_month = float(entry.get("seconds_month") or 0.0)
            requests = list(entry.get("requests") or [])
            if policy.daily_seconds and used_day + seconds > policy.daily_seconds * policy.stop_fraction:
                return QuotaDecision(False, "daily_quota")
            if policy.monthly_seconds and used_month + seconds > policy.monthly_seconds * policy.stop_fraction:
                return QuotaDecision(False, "monthly_quota")
            if policy.requests_per_minute and len(requests) >= policy.requests_per_minute:
                return QuotaDecision(False, "requests_per_minute")
            warning = ""
            if policy.daily_seconds and used_day >= policy.daily_seconds * 0.8: warning = "daily quota is almost used"
            if policy.monthly_seconds and used_month >= policy.monthly_seconds * 0.8: warning = "monthly quota is almost used"
            return QuotaDecision(True, "", warning)
    def record(self, provider, seconds):
        with self._lock:
            entry = self._provider(provider); self._rollover(entry)
            entry["seconds_day"] = float(entry.get("seconds_day") or 0.0) + float(seconds)
            entry["seconds_month"] = float(entry.get("seconds_month") or 0.0) + float(seconds)
            requests = list(entry.get("requests") or []); requests.append(float(self.clock())); entry["requests"] = requests; self._save()
    def snapshot(self):
        with self._lock: return json.loads(json.dumps(self._data))
    def remaining(self, provider, policy):
        with self._lock:
            entry = self._provider(provider); self._rollover(entry)
            return {"seconds_day": max(0.0, policy.daily_seconds - float(entry.get("seconds_day") or 0.0)) if policy.daily_seconds else float("inf"),
                    "seconds_month": max(0.0, policy.monthly_seconds - float(entry.get("seconds_month") or 0.0)) if policy.monthly_seconds else float("inf")}
def _default_post(*args, **kwargs):
    import requests
    return requests.post(*args, **kwargs)
def _response_json(response):
    try: payload = response.json()
    except Exception as exc: raise ProviderError(f"provider returned non-JSON response: {exc}") from exc
    if not isinstance(payload, Mapping): raise ProviderError("provider returned an unexpected JSON payload")
    return payload
@dataclass(frozen=True)
class ProviderTranscript:
    provider: str
    text: str
    score: float = 0.0
    ok: bool = True
    error: str = ""
    billed_seconds: float = 0.0
@dataclass(frozen=True)
class ProviderConfig:
    name: str
    enabled: bool = False
    api_key: str = ""
    region: str = ""
    weight: float = 1.0
    quota: QuotaPolicy = field(default_factory=QuotaPolicy)
    @property
    def usable(self): return bool(self.enabled and self.api_key.strip())
def _window_phrase_score(phrase, transcript):
    phrase_tokens = phrase.split(); text_tokens = transcript.split(); size = len(phrase_tokens)
    if not size or not text_tokens: return 0.0
    best = 0.0
    if len(text_tokens) >= size:
        for index in range(0, len(text_tokens) - size + 1):
            best = max(best, phonetic_phrase_score(phrase, " ".join(text_tokens[index:index+size])))
    try:
        from .matcher import KeywordMatcher
        match = KeywordMatcher([phrase], threshold=0.55).best_match(transcript)
        if match is not None: best = max(best, match.similarity)
    except Exception as exc:
        logger.debug("secondary partial matcher failed for %r: %s", phrase, exc)
    return best
class SttProvider:
    name = "base"
    def __init__(self, api_key, *, http_post=None, timeout=DEFAULT_TIMEOUT, language="vi-VN", region=""):
        self.api_key = api_key; self.http_post = http_post or _default_post
        self.timeout = float(timeout); self.language = language; self.region = region
    def transcribe(self, audio_wav, *, phrases=(), timeout=None): raise NotImplementedError
    def _check(self, response):
        status = int(getattr(response, "status_code", 200))
        if status == 429: raise ProviderError("rate limited (429)")
        if status >= 400: raise ProviderError(f"HTTP {status}: {str(getattr(response, 'text', ''))[:200]}")
class GroqProvider(SttProvider):
    name = "groq"; endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"
    def transcribe(self, audio_wav, *, phrases=(), timeout=None):
        response = self.http_post(self.endpoint, headers={"Authorization": f"Bearer {self.api_key}"},
            data={"model": "whisper-large-v3", "language": "vi", "response_format": "json", "temperature": "0"},
            files={"file": ("audio.wav", audio_wav, "audio/wav")}, timeout=timeout or self.timeout)
        self._check(response); payload = _response_json(response); text = payload.get("text")
        if not isinstance(text, str): raise ProviderError("Groq response has no text")
        return text
class GoogleProvider(SttProvider):
    name = "google"; endpoint = "https://speech.googleapis.com/v1/speech:recognize"
    def transcribe(self, audio_wav, *, phrases=(), timeout=None):
        config = {"encoding": "LINEAR16", "sampleRateHertz": 16000, "languageCode": self.language or "vi-VN", "enableAutomaticPunctuation": True}
        if phrases: config["speechContexts"] = [{"phrases": list(phrases), "boost": 15.0}]
        payload = {"config": config, "audio": {"content": base64.b64encode(audio_wav).decode("ascii")}}
        response = self.http_post(self.endpoint, params={"key": self.api_key}, json=payload, timeout=timeout or self.timeout)
        self._check(response); body = _response_json(response); results = body.get("results") or []
        if not results: return ""
        alternatives = results[0].get("alternatives") or []
        return str(alternatives[0].get("transcript") or "") if alternatives else ""
class AzureProvider(SttProvider):
    name = "azure"; endpoint_template = "https://{region}.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1"
    def transcribe(self, audio_wav, *, phrases=(), timeout=None):
        endpoint = self.endpoint_template.format(region=self.region or "southeastasia")
        params = {"language": self.language or "vi-VN"}
        if phrases: params["phraseList"] = ";".join(phrases)
        response = self.http_post(endpoint, headers={"Ocp-Apim-Subscription-Key": self.api_key,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000", "Accept": "application/json",
            "X-Phrase-List": ";".join(phrases)}, params=params, data=audio_wav, timeout=timeout or self.timeout)
        self._check(response); body = _response_json(response)
        if "DisplayText" in body: return str(body.get("DisplayText") or "")
        results = body.get("results") or []
        return str(results[0].get("text") or "") if results else str(body.get("text") or "")
PROVIDER_REGISTRY = {"groq": GroqProvider, "google": GoogleProvider, "azure": AzureProvider}
def register_provider(name, provider):
    key = str(name).strip().casefold()
    if not key: raise ValueError("provider name must not be empty")
    PROVIDER_REGISTRY[key] = provider
def create_provider(config, http_post=None):
    try: cls = PROVIDER_REGISTRY[config.name.casefold()]
    except KeyError as exc: raise VerificationError(f"Unknown STT provider {config.name!r}") from exc
    return cls(config.api_key, http_post=http_post, region=config.region)
def cut_audio_window(samples, sample_rate, center_seconds, *, before=DEFAULT_CLIP_BEFORE, after=DEFAULT_CLIP_AFTER, min_seconds=DEFAULT_MIN_CLIP_SECONDS):
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0: return np.zeros(max(1, int(min_seconds * sample_rate)), dtype=np.float32)
    center = max(0.0, float(center_seconds)); start = int(round((center - before) * sample_rate)); end = int(round((center + after) * sample_rate))
    minimum = max(1, int(round(min_seconds * sample_rate)))
    if end - start < minimum:
        extra = minimum - (end - start); start -= extra // 2; end += extra - extra // 2
    left = max(0, -start); right = max(0, end - data.size); start = max(0, start); end = min(data.size, end)
    window = data[start:end]
    if left or right: window = np.pad(window, (left, right))
    return window.astype(np.float32, copy=False)
def samples_to_wav(samples, sample_rate=16000):
    data = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    encoded = (data * 32767.0).astype("<i2").tobytes(); buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(int(sample_rate)); handle.writeframes(encoded)
    return buffer.getvalue()
@dataclass(frozen=True)
class VerificationConfig:
    enabled: bool = False
    consent: bool = False
    grey_low: float = DEFAULT_GREY_LOW
    grey_high: float | None = None
    clip_before: float = DEFAULT_CLIP_BEFORE
    clip_after: float = DEFAULT_CLIP_AFTER
    min_clip_seconds: float = DEFAULT_MIN_CLIP_SECONDS
    providers: Mapping[str, ProviderConfig] = field(default_factory=dict)
    weights: Mapping[str, float] = field(default_factory=dict)
    timeout: float = DEFAULT_TIMEOUT
    def provider(self, name): return self.providers.get(name, ProviderConfig(name=name))
@dataclass(frozen=True)
class VerificationOutcome:
    attempted: bool
    reason: str = ""
    results: tuple[ProviderTranscript, ...] = ()
    fused_score: float = 0.0
    verdict: str = VERDICT_IGNORED
    sources: Mapping[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    @property
    def ok(self): return self.verdict == VERDICT_CONFIRMED
def _redacted_error(exc, provider_config):
    """Describe a provider failure without leaking the key or full URL."""
    text = f"{type(exc).__name__}: {exc}"[:200]
    key = str(getattr(provider_config, "api_key", "") or "").strip()
    if key:
        text = text.replace(key, mask_key(key))
    # requests errors embed the URL; Google puts the key in the query string.
    for marker in ("?key=", "key="):
        if marker in text:
            prefix, _, _rest = text.partition(marker)
            text = prefix + marker + "***"
            break
    return text
class ThirdPartyVerifier:
    def __init__(self, config=None, *, quota_store=None, http_post=None, clock=time.time, providers=None):
        self.config = config or VerificationConfig(); self.quota_store = quota_store or QuotaStore()
        self.http_post = http_post; self.clock = clock; self._providers = dict(providers or {}); self.last_warnings = []
    def _provider(self, config):
        existing = self._providers.get(config.name)
        if existing is not None: return existing
        provider = create_provider(config, self.http_post); self._providers[config.name] = provider; return provider
    def verify(self, audio, *, sample_rate=16000, local_score, threshold, phrases, center_seconds=0.0):
        config = self.config; self.last_warnings = []
        if not config.enabled: return VerificationOutcome(False, "disabled")
        if not config.consent: return VerificationOutcome(False, "consent_required")
        if not phrases: return VerificationOutcome(False, "no_phrases")
        high = float(threshold if config.grey_high is None else config.grey_high)
        if local_score < config.grey_low: return VerificationOutcome(False, "below_grey_zone")
        if local_score >= high: return VerificationOutcome(False, "already_confirmed")
        enabled = [item for item in config.providers.values() if item.enabled and item.api_key.strip()]
        if not enabled: return VerificationOutcome(False, "no_provider_enabled")
        clip = cut_audio_window(audio, sample_rate, center_seconds, before=config.clip_before, after=config.clip_after, min_seconds=config.min_clip_seconds)
        wav_bytes = samples_to_wav(clip, sample_rate); billed_seconds = clip.size / float(sample_rate); results = []
        for provider_config in enabled:
            decision = self.quota_store.decision(provider_config.name, billed_seconds, provider_config.quota)
            if decision.warning: self.last_warnings.append(f"{provider_config.name}: {decision.warning}")
            if not decision.allowed:
                results.append(ProviderTranscript(provider=provider_config.name, text="", ok=False, error=decision.reason)); continue
            provider = self._provider(provider_config)
            logger.info("third-party STT verification via %s (key %s), %.1f s audio", provider_config.name, mask_key(provider_config.api_key), billed_seconds)
            self.quota_store.record(provider_config.name, billed_seconds)
            try: text = provider.transcribe(wav_bytes, phrases=phrases, timeout=config.timeout)
            except Exception as exc:
                error = _redacted_error(exc, provider_config)
                logger.warning("third-party STT %s failed (excluded from fusion): %s", provider_config.name, error)
                results.append(ProviderTranscript(provider=provider_config.name, text="", ok=False, error=error, billed_seconds=billed_seconds)); continue
            score = max((_window_phrase_score(phrase, text) for phrase in phrases), default=0.0)
            results.append(ProviderTranscript(provider=provider_config.name, text=text, score=score, ok=True, billed_seconds=billed_seconds))
        successful = [item for item in results if item.ok]
        if not successful: return VerificationOutcome(True, "all_sources_failed", tuple(results), warnings=tuple(self.last_warnings))
        weights = {"local": 1.0}; weights.update({k: float(v) for k, v in config.weights.items()})
        numerator = weights.get("local", 1.0) * float(local_score); denominator = weights.get("local", 1.0)
        sources = {"local": round(float(local_score), 6)}
        for item in successful:
            weight = max(0.0, float(weights.get(item.provider, config.provider(item.provider).weight)))
            numerator += weight * item.score; denominator += weight; sources[item.provider] = round(item.score, 6)
        fused = numerator / denominator if denominator else 0.0
        verdict = verdict_for(fused, confirm_threshold=high if high > 0 else 0.85, possible_threshold=min(config.grey_low, high))
        return VerificationOutcome(True, "", tuple(results), fused_score=round(fused, 6), verdict=verdict, sources=sources, warnings=tuple(self.last_warnings))
__all__ = ["AzureProvider", "ConsentRequired", "DEFAULT_GREY_LOW", "GoogleProvider", "GroqProvider", "PROVIDER_REGISTRY", "ProviderConfig", "ProviderError", "ProviderTranscript", "QuotaDecision", "QuotaPolicy", "QuotaStore", "SttProvider", "ThirdPartyVerifier", "VerificationConfig", "VerificationError", "VerificationOutcome", "create_provider", "cut_audio_window", "mask_key", "mask_url", "register_provider", "samples_to_wav"]
