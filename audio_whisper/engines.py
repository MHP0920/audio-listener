"""Transcription engines: local faster-whisper, Groq and OpenAI-compatible.

All HTTP is behind an injectable :class:`HttpTransport`, so the unit tests use
mocked responses and never spend money or require real keys.  API keys are
stored through the OS keyring when available, otherwise in a user-only-readable
(0600) JSON file; they are masked in logs/GUI and never printed.

The local engine adds the v2 streaming pieces: silero/faster-whisper VAD,
utterance cutting at pauses with a short boundary overlap, bounded backpressure,
keyword initial prompts, hallucination filtering and an RTF (real-time factor)
estimate.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from . import gpu_setup
from . import models as model_registry
from .matcher import strip_accents

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_STATIC_MODELS: tuple[str, ...] = (
    "whisper-large-v3-turbo",
    "whisper-large-v3",
    "distil-whisper-large-v3-en",
)
DEFAULT_GROQ_MODEL = "whisper-large-v3-turbo"
KEYRING_SERVICE = "audio-whisper"
KEYRING_USERNAME = "groq"


class EngineError(RuntimeError):
    """Base class for transcription engine failures."""


class ModelNotInstalled(EngineError):
    """The local model is missing and listening is not allowed to download."""


class ApiError(EngineError):
    """A non-retryable API response."""


class RateLimitError(ApiError):
    """HTTP 429 / rate-limit response."""


class AuthError(ApiError):
    """HTTP 401/403 for every available key."""


class TransportError(EngineError):
    """The HTTP transport failed (network/DNS/TLS)."""


class AllKeysExhausted(EngineError):
    """Every Groq key is cooling down or disabled."""

    def __init__(self, seconds: float, message: str | None = None) -> None:
        self.seconds = max(0.0, float(seconds))
        if message is None:
            if math.isinf(self.seconds):
                message = (
                    "No Groq API key is currently available (all keys are "
                    "rate-limited or disabled)"
                )
            else:
                message = (
                    "All Groq API keys are rate-limited; next key is available "
                    f"in {self.seconds:.0f}s"
                )
        super().__init__(message)


# ------------------------------------------------------------------- HTTP
@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> object:
        try:
            return json.loads(self.text)
        except Exception as exc:
            logger.debug("HTTP response body was not JSON: %s", exc)
            return {}

    def header(self, name: str) -> str | None:
        wanted = name.casefold()
        for key, value in self.headers.items():
            if key.casefold() == wanted:
                return value
        return None


class HttpTransport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None = None,
        timeout: float = 60.0,
    ) -> HttpResponse: ...


class UrllibTransport:
    """Small stdlib transport (no requests dependency at runtime)."""

    def request(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None = None,
        timeout: float = 60.0,
    ) -> HttpResponse:
        request = urllib.request.Request(
            url, data=body, headers=dict(headers), method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return HttpResponse(
                    status=int(response.status),
                    headers={k: v for k, v in response.headers.items()},
                    body=response.read(),
                )
        except urllib.error.HTTPError as exc:
            try:
                payload = exc.read()
            except Exception as read_exc:
                logger.debug("Could not read HTTP error body: %s", read_exc)
                payload = b""
            return HttpResponse(
                status=int(exc.code),
                headers={k: v for k, v in (exc.headers or {}).items()},
                body=payload,
            )
        except Exception as exc:
            raise TransportError(f"HTTP request to {url} failed: {exc}") from exc


def encode_multipart(
    fields: Mapping[str, str],
    files: Mapping[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    """Encode an RFC 7578 multipart/form-data body."""
    boundary = f"----audio-whisper-{uuid.uuid4().hex}"
    lines: list[bytes] = []
    for name, value in fields.items():
        lines.append(f"--{boundary}\r\n".encode())
        lines.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        lines.append(str(value).encode("utf-8"))
        lines.append(b"\r\n")
    for name, (filename, payload, content_type) in files.items():
        lines.append(f"--{boundary}\r\n".encode())
        lines.append(
            (
                f'Content-Disposition: form-data; name="{name}"; '
                f'filename="{filename}"\r\n'
            ).encode()
        )
        lines.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        lines.append(payload)
        lines.append(b"\r\n")
    lines.append(f"--{boundary}--\r\n".encode())
    return b"".join(lines), f"multipart/form-data; boundary={boundary}"


def parse_duration(value: str | None) -> float | None:
    """Parse Groq/OpenAI style durations ("1s", "2m59.5s", "1h")."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    pattern = re.compile(
        r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>ms|s|m|h|d)", re.IGNORECASE
    )
    total = 0.0
    found = False
    for match in pattern.finditer(text):
        found = True
        number = float(match.group("value"))
        unit = match.group("unit").lower()
        factor = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
        total += number * factor
    return total if found else None


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Extract a cooldown from Retry-After or x-ratelimit-reset-* headers."""
    lowered = {str(k).casefold(): str(v) for k, v in headers.items()}
    for name in (
        "retry-after",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
    ):
        if name in lowered:
            raw = lowered[name]
            if name == "retry-after":
                try:
                    return max(0.0, float(raw))
                except ValueError:
                    try:
                        when = parsedate_to_datetime(raw)
                        if when.tzinfo is None:
                            when = when.replace(tzinfo=timezone.utc)
                        return max(
                            0.0,
                            (when - datetime.now(timezone.utc)).total_seconds(),
                        )
                    except Exception as exc:
                        logger.debug("Could not parse Retry-After %r: %s", raw, exc)
            seconds = parse_duration(raw)
            if seconds is not None:
                return seconds
    return None


# -------------------------------------------------------------- key store
class KeyStore:
    """Load/save Groq keys via keyring, else a 0600 JSON file.

    ``keyring_module`` is injectable for tests.  The file is created with mode
    0600 and its parent directory with 0700.  Keys are masked in every log and
    GUI string.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        keyring_module=None,  # noqa: ANN001 - injected module
        service: str = KEYRING_SERVICE,
        username: str = KEYRING_USERNAME,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.path = (
            Path(path).expanduser()
            if path is not None
            else model_registry.config_dir(env) / "secrets.json"
        )
        self.service = service
        self.username = username
        self._keyring = keyring_module
        self._keyring_checked = keyring_module is not None

    def _get_keyring(self):
        if not self._keyring_checked:
            self._keyring_checked = True
            try:
                import keyring  # type: ignore[import-not-found]

                self._keyring = keyring
            except Exception as exc:
                logger.debug("Optional keyring import failed: %s", exc)
                self._keyring = None
        return self._keyring

    def load_groq_keys(self) -> list[str]:
        keyring = self._get_keyring()
        if keyring is not None:
            try:
                value = keyring.get_password(self.service, self.username)
                keys = _parse_keys(value)
                if keys:
                    return keys
            except Exception:
                logger.warning("OS keyring read failed; falling back to the key file")
        return self._load_file()

    def _load_file(self) -> list[str]:
        if not self.path.is_file():
            return []
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not read key file: %s", exc)
            return []
        if self.path.suffix.casefold() == ".json" or text.lstrip().startswith("{"):
            try:
                payload = json.loads(text)
            except Exception as exc:
                logger.debug("Ignoring unreadable key file: %s", exc)
                return []
            if isinstance(payload, Mapping):
                value = payload.get("groq") or payload.get("keys") or []
                if isinstance(value, str):
                    return _parse_keys(value)
                if isinstance(value, Sequence):
                    return _dedupe_keys(str(item) for item in value)
            return []
        return _parse_keys(text)

    def save_groq_keys(self, keys: Iterable[str]) -> Path | None:
        cleaned = _dedupe_keys(keys)
        keyring = self._get_keyring()
        if keyring is not None:
            try:
                keyring.set_password(
                    self.service, self.username, "\n".join(cleaned)
                )
                return None
            except Exception:
                logger.warning("OS keyring write failed; using the 0600 key file")
        return self._save_file(cleaned)

    def _save_file(self, keys: Sequence[str]) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError as exc:
            logger.debug("Could not tighten key directory permissions: %s", exc)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps({"groq": list(keys)}, indent=2)
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.write("\n")
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
        finally:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError as exc:
                logger.debug("Could not remove temporary key file: %s", exc)
        return self.path

    def clear_groq_keys(self) -> None:
        keyring = self._get_keyring()
        if keyring is not None:
            try:
                keyring.delete_password(self.service, self.username)
            except Exception as exc:
                logger.debug("Keyring delete failed: %s", exc)
        try:
            if self.path.exists():
                self.path.unlink()
        except OSError as exc:
            logger.debug("Could not remove key file: %s", exc)

    @staticmethod
    def mask_key(key: str) -> str:
        return mask_key(key)

    @classmethod
    def masked_keys(cls, keys: Iterable[str]) -> list[str]:
        return [cls.mask_key(key) for key in keys]


def _parse_keys(value: str | None) -> list[str]:
    if not value:
        return []
    return _dedupe_keys(re.split(r"[\s,;]+", str(value)))


def _dedupe_keys(keys: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in keys:
        key = str(raw).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def mask_key(key: str) -> str:
    """Return a safe display form such as ``gsk_…a1b2``."""
    text = str(key or "").strip()
    if not text:
        return "(empty)"
    if len(text) <= 8:
        return text[:2] + "…" + text[-2:]
    return text[:4] + "…" + text[-4:]


# --------------------------------------------------------------- key pool
@dataclass
class KeyStatus:
    key: str
    uses: int = 0
    successes: int = 0
    failures: int = 0
    last_used: float | None = None
    cooldown_until: float = 0.0
    reason: str = ""
    disabled: bool = False

    @property
    def masked(self) -> str:
        return mask_key(self.key)

    def available(self, now: float) -> bool:
        return not self.disabled and now >= self.cooldown_until

    def snapshot(self, now: float) -> dict[str, object]:
        return {
            "masked": self.masked,
            "uses": self.uses,
            "successes": self.successes,
            "failures": self.failures,
            "cooldown_seconds": round(max(0.0, self.cooldown_until - now), 1),
            "reason": self.reason,
            "disabled": self.disabled,
        }


class KeyPool:
    """Least-used key rotation with per-key cooldown and auth-failure skip.

    Ties are broken round-robin by ``last_used`` so load is spread evenly.
    ``clock`` and ``sleeper`` are injectable for deterministic tests.
    """

    def __init__(
        self,
        keys: Iterable[str],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        default_cooldown: float = 60.0,
    ) -> None:
        self.clock = clock
        self.sleeper = sleeper
        self.default_cooldown = float(default_cooldown)
        self._statuses: list[KeyStatus] = [
            KeyStatus(key=key) for key in _dedupe_keys(keys)
        ]

    def __len__(self) -> int:
        return len(self._statuses)

    @property
    def statuses(self) -> list[KeyStatus]:
        return list(self._statuses)

    def _find(self, key: str) -> KeyStatus | None:
        for status in self._statuses:
            if status.key == key:
                return status
        return None

    def acquire(self, now: float | None = None) -> KeyStatus | None:
        now = self.clock() if now is None else now
        candidates = [status for status in self._statuses if status.available(now)]
        if not candidates:
            return None
        candidates.sort(
            key=lambda status: (
                status.uses,
                status.last_used if status.last_used is not None else -1.0,
            )
        )
        status = candidates[0]
        status.uses += 1
        status.last_used = now
        return status

    def record_success(
        self,
        key: str,
        *,
        usage_seconds: float = 0.0,
        headers: Mapping[str, str] | None = None,
        now: float | None = None,
    ) -> None:
        now = self.clock() if now is None else now
        status = self._find(key)
        if status is None:
            return
        status.successes += 1
        status.last_used = now
        status.cooldown_until = 0.0
        status.reason = ""
        if headers:
            self.apply_rate_headers(status, headers, now=now)

    def record_rate_limit(
        self,
        key: str,
        retry_after: float | None = None,
        *,
        reason: str = "HTTP 429",
        headers: Mapping[str, str] | None = None,
        now: float | None = None,
    ) -> float:
        now = self.clock() if now is None else now
        status = self._find(key)
        if status is None:
            return 0.0
        delay = retry_after
        if delay is None and headers:
            delay = parse_retry_after(headers)
        if delay is None or delay <= 0:
            delay = self.default_cooldown
        status.failures += 1
        status.cooldown_until = max(status.cooldown_until, now + float(delay))
        status.reason = reason
        return float(delay)

    def record_auth_failure(
        self, key: str, *, reason: str = "HTTP 401/403", now: float | None = None
    ) -> None:
        now = self.clock() if now is None else now
        status = self._find(key)
        if status is None:
            return
        status.failures += 1
        status.disabled = True
        status.reason = reason
        status.last_used = now

    def record_failure(
        self, key: str, *, reason: str = "request failed", now: float | None = None
    ) -> None:
        now = self.clock() if now is None else now
        status = self._find(key)
        if status is None:
            return
        status.failures += 1
        status.reason = reason
        status.last_used = now

    def apply_rate_headers(
        self,
        status: KeyStatus,
        headers: Mapping[str, str],
        *,
        now: float | None = None,
    ) -> None:
        now = self.clock() if now is None else now
        lowered = {str(k).casefold(): str(v) for k, v in headers.items()}
        remaining = lowered.get("x-ratelimit-remaining-requests")
        if remaining is not None:
            try:
                if int(float(remaining)) <= 0:
                    reset = (
                        parse_duration(lowered.get("x-ratelimit-reset-requests"))
                        or self.default_cooldown
                    )
                    status.cooldown_until = max(
                        status.cooldown_until, now + float(reset)
                    )
                    status.reason = "request quota exhausted"
            except ValueError:
                pass
        retry_after = parse_retry_after(headers)
        if retry_after and 0 < retry_after < 3600:
            status.cooldown_until = max(
                status.cooldown_until, now + float(retry_after)
            )

    @property
    def enabled_count(self) -> int:
        return sum(1 for status in self._statuses if not status.disabled)

    def next_available_in(self, now: float | None = None) -> float:
        now = self.clock() if now is None else now
        waits = [
            max(0.0, status.cooldown_until - now)
            for status in self._statuses
            if not status.disabled
        ]
        return min(waits) if waits else math.inf

    def summary(self, now: float | None = None) -> list[dict[str, object]]:
        now = self.clock() if now is None else now
        return [status.snapshot(now) for status in self._statuses]


# ---------------------------------------------------------- audio helpers
def samples_to_wav_bytes(
    samples: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE
) -> bytes:
    """Encode mono float32 PCM as a 16-bit WAV byte string."""
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm)
    return buffer.getvalue()


def load_audio_any(audio) -> tuple[np.ndarray, int]:  # noqa: ANN001
    """Normalise a path/bytes/numpy input to (float32 mono 16 kHz, rate)."""
    if isinstance(audio, (str, os.PathLike)):
        from .transcriber import load_wav

        return load_wav(audio), TARGET_SAMPLE_RATE
    if isinstance(audio, (bytes, bytearray)):
        with wave.open(io.BytesIO(bytes(audio)), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            raw = handle.readframes(handle.getnframes())
        if width != 2:
            raise EngineError(f"Only 16-bit WAV bytes are supported, got {width*8}-bit")
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        if rate != TARGET_SAMPLE_RATE:
            from .audio_capture import resample_audio

            data = resample_audio(data, rate, TARGET_SAMPLE_RATE)
        return data.reshape(-1), TARGET_SAMPLE_RATE
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.nan_to_num(data.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(data, -1.0, 1.0), TARGET_SAMPLE_RATE


def split_for_upload(
    samples: np.ndarray,
    max_bytes: int = 8 * 1024 * 1024,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[np.ndarray]:
    """Split long audio into WAV-sized chunks below an API upload limit.

    WAV adds a 44-byte header and 2 bytes per sample.  A 0.5 s overlap is kept
    between chunks so words at the boundary are not lost; callers merge the
    returned text and remove the duplicate boundary words.
    """
    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0:
        return []
    wav_overhead = 44
    max_samples = max(1, int((max_bytes - wav_overhead) / 2))
    if data.size <= max_samples:
        return [data]
    overlap = int(0.5 * sample_rate)
    stride = max(1, max_samples - overlap)
    chunks: list[np.ndarray] = []
    start = 0
    while start < data.size:
        end = min(data.size, start + max_samples)
        chunks.append(data[start:end])
        if end >= data.size:
            break
        start += stride
    return chunks


@dataclass(frozen=True)
class WordResult:
    """One word with chunk-relative timestamps (word_timestamps=True)."""

    word: str
    start: float
    end: float
    probability: float | None = None


@dataclass(frozen=True)
class SegmentResult:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    words: tuple[WordResult, ...] = ()
    hallucination_reason: str | None = None
    drop_reason: DropReason | None = None


@dataclass
class TranscriptionResult:
    text: str
    segments: tuple[SegmentResult, ...] = ()
    rtf: float | None = None
    engine: str = ""
    raw: object | None = None
    fallback_used: str | None = None
    match_text: str | None = None


def _json_text(response: HttpResponse) -> str:
    payload = response.json()
    if isinstance(payload, Mapping):
        value = payload.get("text")
        if isinstance(value, str):
            return value
    if response.text and not response.text.lstrip().startswith("{"):
        return response.text
    return ""


def _api_error_text(response: HttpResponse) -> str:
    payload = response.json()
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, Mapping):
            message = error.get("message")
            if message:
                return str(message)
        if isinstance(error, str):
            return error
        message = payload.get("message")
        if message:
            return str(message)
    return response.text[:500] or f"HTTP {response.status}"


def _backoff(attempt: int, base: float = 0.4, maximum: float = 8.0) -> float:
    return min(maximum, base * (2 ** max(0, attempt)))


def _auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


# ------------------------------------------------------------ Groq engine
class GroqEngine:
    """Groq Whisper transcription with multi-key rotation.

    Keys are chosen least-used (round-robin on ties).  HTTP 429 puts the key on
    cooldown using Retry-After / rate-limit reset headers; 401/403 disables the
    key for the session.  Every retry moves to another available key before
    backing off.  The transport is injectable for mocked tests.
    """

    def __init__(
        self,
        keys: Iterable[str] | str,
        *,
        model: str = DEFAULT_GROQ_MODEL,
        language: str = "vi",
        prompt: str = "",
        base_url: str = GROQ_BASE_URL,
        transport: HttpTransport | None = None,
        key_store: KeyStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        max_retries: int = 3,
        max_upload_bytes: int = 8 * 1024 * 1024,
        timeout: float = 60.0,
    ) -> None:
        if isinstance(keys, str):
            keys = re.split(r"[\s,;]+", keys)
        self.base_url = base_url.rstrip("/")
        self.model = model or DEFAULT_GROQ_MODEL
        self.language = language or "vi"
        self.prompt = prompt
        self.transport = transport or UrllibTransport()
        self.key_store = key_store
        self.clock = clock
        self.sleeper = sleeper
        self.max_retries = max(1, int(max_retries))
        self.max_upload_bytes = max(64 * 1024, int(max_upload_bytes))
        self.timeout = timeout
        self.key_pool = KeyPool(keys, clock=clock, sleeper=sleeper)
        self._model_cache: list[str] | None = None

    @property
    def keys(self) -> list[str]:
        return [status.key for status in self.key_pool.statuses]

    def add_keys(self, keys: Iterable[str]) -> None:
        existing = {status.key for status in self.key_pool.statuses}
        for key in _dedupe_keys(keys):
            if key not in existing:
                self.key_pool._statuses.append(KeyStatus(key=key))
                existing.add(key)

    def model_usage(self) -> list[dict[str, object]]:
        return self.key_pool.summary(now=self.clock())

    @staticmethod
    def static_models() -> list[str]:
        return list(GROQ_STATIC_MODELS)

    def list_models(self, *, timeout: float | None = None) -> list[str]:
        """Fetch the live Whisper model list, falling back to static names."""
        key_status = self.key_pool.acquire()
        if key_status is None:
            return self.static_models()
        try:
            response = self.transport.request(
                "GET",
                f"{self.base_url}/models",
                _auth_headers(key_status.key),
                timeout=timeout or self.timeout,
            )
        except TransportError:
            return self.static_models()
        if response.status == 200:
            payload = response.json()
            data = payload.get("data") if isinstance(payload, Mapping) else None
            models = [
                str(item.get("id"))
                for item in (data or [])
                if isinstance(item, Mapping)
                and "whisper" in str(item.get("id", "")).casefold()
            ]
            if models:
                self._model_cache = sorted(dict.fromkeys(models))
                self.key_pool.record_success(key_status.key)
                return list(self._model_cache)
            return self.static_models()
        if response.status == 429:
            self.key_pool.record_rate_limit(
                key_status.key, headers=response.headers
            )
        elif response.status in (401, 403):
            self.key_pool.record_auth_failure(key_status.key)
        return self.static_models()

    # --------------------------------------------------------- transcribe
    def _api_params(
        self,
        params,
        *,
        language: str | None,
        prompt: str | None,
        model: str | None,
    ) -> tuple[str, str, str]:
        """Return ``(language, prompt, model)``; log unsupported keys once."""
        from .capture_pipeline import TranscribeParams

        chosen = params or TranscribeParams(language=self.language)
        requested = chosen.kwargs()
        supported = {"language", "prompt", "model"}
        unsupported = sorted(set(requested) - supported)
        if unsupported and not getattr(self, "_unsupported_logged", False):
            logger.info(
                "GroqEngine ignores unsupported decoder parameters: %s",
                ", ".join(unsupported),
            )
            self._unsupported_logged = True
        chosen_language = language or getattr(chosen, "language", None) or self.language
        chosen_prompt = prompt if prompt is not None else (getattr(chosen, "initial_prompt", "") or self.prompt)
        chosen_model = model or self.model
        return chosen_language, chosen_prompt, chosen_model

    def transcribe(
        self,
        audio,  # noqa: ANN001
        params=None,  # noqa: ANN001 - TranscribeParams (lazy import)
        *,
        language: str | None = None,
        prompt: str | None = None,
        model: str | None = None,
    ) -> TranscriptionResult:
        chosen_language, chosen_prompt, chosen_model = self._api_params(
            params, language=language, prompt=prompt, model=model
        )
        samples, _rate = load_audio_any(audio)
        if samples.size == 0:
            return TranscriptionResult(text="", engine="groq")
        chunks = split_for_upload(samples, self.max_upload_bytes)
        pieces: list[str] = []
        for index, chunk in enumerate(chunks):
            wav = samples_to_wav_bytes(chunk)
            pieces.append(
                self._transcribe_chunk(
                    wav,
                    language=chosen_language,
                    prompt=chosen_prompt,
                    model=chosen_model,
                    chunk_index=index,
                )
            )
        text = join_transcript_parts(pieces) if len(pieces) > 1 else pieces[0]
        return TranscriptionResult(text=clean_transcript(text), engine="groq")

    def _transcribe_chunk(
        self,
        wav: bytes,
        *,
        language: str,
        prompt: str,
        model: str,
        chunk_index: int,
    ) -> str:
        last_error: str | None = None
        for attempt in range(self.max_retries + max(1, len(self.key_pool))):
            status = self.key_pool.acquire()
            if status is None:
                if len(self.key_pool) == 0:
                    raise AuthError(
                        "No Groq API keys configured. Paste one or more gsk_... "
                        "keys in Settings."
                    )
                if self.key_pool.enabled_count == 0:
                    raise AuthError(
                        "All Groq API keys were rejected (HTTP 401/403) and are "
                        "disabled for this session."
                    )
                raise AllKeysExhausted(
                    self.key_pool.next_available_in(now=self.clock())
                )
            fields = {
                "model": model,
                "language": language,
                "response_format": "verbose_json",
                "temperature": "0",
            }
            if prompt:
                fields["prompt"] = prompt
            body, content_type = encode_multipart(
                fields, {"file": (f"chunk-{chunk_index}.wav", wav, "audio/wav")}
            )
            headers = _auth_headers(status.key)
            headers["Content-Type"] = content_type
            try:
                response = self.transport.request(
                    "POST",
                    f"{self.base_url}/audio/transcriptions",
                    headers,
                    body,
                    self.timeout,
                )
            except TransportError as exc:
                last_error = str(exc)
                self.key_pool.record_failure(status.key, reason="transport")
                self.sleeper(_backoff(attempt))
                continue

            if response.status == 200:
                self.key_pool.record_success(
                    status.key, headers=response.headers
                )
                return _json_text(response)
            if response.status == 429:
                delay = self.key_pool.record_rate_limit(
                    status.key,
                    headers=response.headers,
                    reason=_api_error_text(response),
                )
                logger.info(
                    "Groq key %s rate-limited; cooling down %.1fs",
                    status.masked,
                    delay,
                )
                self.sleeper(min(delay, _backoff(attempt) + 0.5))
                last_error = f"HTTP 429: {_api_error_text(response)}"
                continue
            if response.status in (401, 403):
                self.key_pool.record_auth_failure(
                    status.key, reason=_api_error_text(response)
                )
                logger.warning(
                    "Groq key %s rejected (HTTP %s); skipped",
                    status.masked,
                    response.status,
                )
                last_error = f"HTTP {response.status}: {_api_error_text(response)}"
                continue
            if response.status >= 500:
                self.key_pool.record_failure(
                    status.key, reason=f"HTTP {response.status}"
                )
                self.sleeper(_backoff(attempt))
                last_error = f"HTTP {response.status}: {_api_error_text(response)}"
                continue
            raise ApiError(
                f"Groq transcription failed (HTTP {response.status}): "
                f"{_api_error_text(response)}"
            )
        raise AllKeysExhausted(
            self.key_pool.next_available_in(now=self.clock()),
            message=(
                "Groq transcription failed for every key"
                + (f": {last_error}" if last_error else "")
            ),
        )


# -------------------------------------------------- OpenAI-compatible engine
def transcriptions_url(base_url: str) -> str:
    """Normalise a base URL to ``.../v1/audio/transcriptions``."""
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise ApiError("OpenAI-compatible base URL is empty")
    if base.endswith("/audio/transcriptions"):
        return base
    if base.endswith("/v1"):
        return base + "/audio/transcriptions"
    return base + "/v1/audio/transcriptions"


class OpenAICompatEngine:
    """Generic OpenAI-compatible ``/v1/audio/transcriptions`` client.

    Works with OpenAI, Groq, local llama.cpp/whisper servers or any compatible
    gateway.  Retries retryable failures with exponential backoff; 429 honours
    Retry-After.  The transport is injectable so tests use mocked HTTP only.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        language: str = "vi",
        prompt: str = "",
        transport: HttpTransport | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        max_retries: int = 3,
        max_upload_bytes: int = 8 * 1024 * 1024,
        timeout: float = 90.0,
    ) -> None:
        self.base_url = str(base_url or "").strip()
        self.api_key = str(api_key or "").strip()
        self.model = str(model or "").strip()
        self.language = language or "vi"
        self.prompt = prompt
        self.transport = transport or UrllibTransport()
        self.sleeper = sleeper
        self.clock = clock
        self.max_retries = max(1, int(max_retries))
        self.max_upload_bytes = max(64 * 1024, int(max_upload_bytes))
        self.timeout = timeout
        self.url = transcriptions_url(self.base_url)
        if not self.api_key:
            raise ApiError("OpenAI-compatible API key is empty")
        if not self.model:
            raise ApiError("OpenAI-compatible model name is empty")

    def _api_params(
        self,
        params,
        *,
        language: str | None,
        prompt: str | None,
        model: str | None,
    ) -> tuple[str, str, str]:
        from .capture_pipeline import TranscribeParams

        chosen = params or TranscribeParams(language=self.language)
        requested = chosen.kwargs()
        supported = {"language", "prompt", "model"}
        unsupported = sorted(set(requested) - supported)
        if unsupported and not getattr(self, "_unsupported_logged", False):
            logger.info(
                "OpenAICompatEngine ignores unsupported decoder parameters: %s",
                ", ".join(unsupported),
            )
            self._unsupported_logged = True
        chosen_language = language or getattr(chosen, "language", None) or self.language
        chosen_prompt = prompt if prompt is not None else (getattr(chosen, "initial_prompt", "") or self.prompt)
        chosen_model = model or self.model
        return chosen_language, chosen_prompt, chosen_model

    def transcribe(
        self,
        audio,  # noqa: ANN001
        params=None,  # noqa: ANN001 - TranscribeParams (lazy import)
        *,
        language: str | None = None,
        prompt: str | None = None,
        model: str | None = None,
    ) -> TranscriptionResult:
        chosen_language, chosen_prompt, chosen_model = self._api_params(
            params, language=language, prompt=prompt, model=model
        )
        samples, _rate = load_audio_any(audio)
        if samples.size == 0:
            return TranscriptionResult(text="", engine="openai-compatible")
        chunks = split_for_upload(samples, self.max_upload_bytes)
        pieces = [
            self._transcribe_chunk(
                samples_to_wav_bytes(chunk),
                language=chosen_language,
                prompt=chosen_prompt,
                model=chosen_model,
                chunk_index=index,
            )
            for index, chunk in enumerate(chunks)
        ]
        text = join_transcript_parts(pieces) if len(pieces) > 1 else pieces[0]
        return TranscriptionResult(
            text=clean_transcript(text), engine="openai-compatible"
        )

    def _transcribe_chunk(
        self,
        wav: bytes,
        *,
        language: str,
        prompt: str,
        model: str,
        chunk_index: int,
    ) -> str:
        fields = {
            "model": model,
            "language": language,
            "response_format": "json",
            "temperature": "0",
        }
        if prompt:
            fields["prompt"] = prompt
        body, content_type = encode_multipart(
            fields, {"file": (f"chunk-{chunk_index}.wav", wav, "audio/wav")}
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": content_type,
        }
        last_error = "request failed"
        for attempt in range(self.max_retries):
            try:
                response = self.transport.request(
                    "POST", self.url, headers, body, self.timeout
                )
            except TransportError as exc:
                last_error = str(exc)
                if attempt + 1 >= self.max_retries:
                    break
                self.sleeper(_backoff(attempt))
                continue
            if response.status == 200:
                return _json_text(response)
            last_error = f"HTTP {response.status}: {_api_error_text(response)}"
            if response.status in (401, 403):
                raise AuthError(
                    f"OpenAI-compatible endpoint rejected the key ({last_error})"
                )
            if response.status == 429:
                delay = parse_retry_after(response.headers)
                if attempt + 1 >= self.max_retries:
                    raise RateLimitError(
                        f"OpenAI-compatible endpoint rate-limited: {last_error}"
                    )
                self.sleeper(min(delay if delay is not None else 5.0, 8.0))
                continue
            if response.status >= 500:
                if attempt + 1 >= self.max_retries:
                    break
                self.sleeper(_backoff(attempt))
                continue
            raise ApiError(f"Transcription failed: {last_error}")
        raise ApiError(
            f"Transcription failed after {self.max_retries} attempts: {last_error}"
        )


# ---------------------------------------------------- streaming (local VAD)
@dataclass(frozen=True)
class VadConfig:
    sample_rate: int = TARGET_SAMPLE_RATE
    frame_seconds: float = 0.03
    min_speech_seconds: float = 0.25
    min_silence_seconds: float = 0.45
    max_segment_seconds: float = 15.0
    pad_seconds: float = 0.20
    overlap_seconds: float = 0.30
    silence_threshold: float = 0.008
    adaptive_noise_multiplier: float = 3.0


def frame_energy(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


class VadSegmenter:
    """Energy-gated utterance segmenter for streaming 16 kHz mono audio.

    Audio is emitted exactly once as an utterance (no fixed sliding-window
    re-transcription); only a short boundary overlap is carried into the next
    utterance so words at a pause are not clipped.  The emitted text is
    de-duplicated by :func:`dedupe_overlap` in :class:`LocalEngine`.
    """

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self._frame_size = max(1, int(self.config.sample_rate * self.config.frame_seconds))
        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll: list[np.ndarray] = []
        self._pre_roll_frames = max(
            1, int(round(self.config.pad_seconds / self.config.frame_seconds))
        )
        self._current: list[np.ndarray] = []
        self._current_samples = 0
        self._speech_samples = 0
        self._silence_run = 0.0
        self._speech_run = 0.0
        self._noise_floor = 0.002
        self._last_tail = np.zeros(0, dtype=np.float32)
        self._overlap_samples = max(
            0, int(round(self.config.overlap_seconds * self.config.sample_rate))
        )

    @property
    def current_seconds(self) -> float:
        return self._current_samples / float(self.config.sample_rate)

    def _threshold(self) -> float:
        return max(
            self.config.silence_threshold,
            self._noise_floor * self.config.adaptive_noise_multiplier,
        )

    def _emit_current(self) -> np.ndarray | None:
        if not self._current:
            return None
        audio = np.concatenate(self._current).astype(np.float32, copy=False)
        if self._overlap_samples and audio.size > self._overlap_samples:
            self._last_tail = audio[-self._overlap_samples :].copy()
        else:
            self._last_tail = np.zeros(0, dtype=np.float32)
        self._current = []
        self._current_samples = 0
        self._speech_samples = 0
        self._silence_run = 0.0
        self._speech_run = 0.0
        if audio.size == 0:
            return None
        return audio

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        data = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if data.size:
            self._residual = (
                np.concatenate((self._residual, data))
                if self._residual.size
                else data.copy()
            )
        utterances: list[np.ndarray] = []
        while self._residual.size >= self._frame_size:
            frame = self._residual[: self._frame_size]
            self._residual = self._residual[self._frame_size :]
            result = self._push_frame(frame)
            if result is not None:
                utterances.append(result)
        return utterances

    def _push_frame(self, frame: np.ndarray) -> np.ndarray | None:
        energy = frame_energy(frame)
        speech = energy >= self._threshold()
        frame_seconds = self.config.frame_seconds
        if not speech:
            self._noise_floor = max(
                1e-6, 0.95 * self._noise_floor + 0.05 * energy
            )
        if speech:
            self._speech_run += frame_seconds
            self._silence_run = 0.0
            if not self._current and self._pre_roll:
                self._current.extend(self._pre_roll)
                self._current_samples += sum(frame.size for frame in self._pre_roll)
                self._pre_roll = []
            self._current.append(frame.copy())
            self._current_samples += frame.size
            self._speech_samples += frame.size
        else:
            if self._current:
                self._current.append(frame.copy())
                self._current_samples += frame.size
                self._silence_run += frame_seconds
                if (
                    self._silence_run >= self.config.min_silence_seconds
                    and self._speech_samples
                    >= self.config.min_speech_seconds * self.config.sample_rate
                ):
                    emitted = self._emit_current()
                    if emitted is not None:
                        self._prepare_overlap()
                        return emitted
            else:
                self._pre_roll.append(frame.copy())
                if len(self._pre_roll) > self._pre_roll_frames:
                    self._pre_roll.pop(0)
        if (
            self._current
            and self.current_seconds >= self.config.max_segment_seconds
            and self._speech_samples > 0
        ):
            emitted = self._emit_current()
            if emitted is not None:
                self._prepare_overlap()
                return emitted
        return None

    def _prepare_overlap(self) -> None:
        if self._last_tail.size:
            self._current = [self._last_tail.copy()]
            self._current_samples = self._last_tail.size
            self._speech_samples = self._last_tail.size
            self._silence_run = 0.0

    def flush(self) -> list[np.ndarray]:
        if self._residual.size:
            # Analyse the final partial frame by padding with silence.
            frame = np.zeros(self._frame_size, dtype=np.float32)
            frame[: self._residual.size] = self._residual
            self._residual = np.zeros(0, dtype=np.float32)
            result = self._push_frame(frame)
            if result is not None:
                return [result]
        if (
            self._current
            and self._speech_samples
            >= self.config.min_speech_seconds * self.config.sample_rate
        ):
            emitted = self._emit_current()
            return [emitted] if emitted is not None else []
        self._current = []
        self._current_samples = 0
        self._speech_samples = 0
        self._pre_roll = []
        return []

    def reset(self) -> None:
        self._residual = np.zeros(0, dtype=np.float32)
        self._pre_roll = []
        self._current = []
        self._current_samples = 0
        self._speech_samples = 0
        self._silence_run = 0.0
        self._speech_run = 0.0
        self._last_tail = np.zeros(0, dtype=np.float32)


class BoundedSegmentQueue:
    """Bounded backlog: drop the oldest utterance when the worker falls behind.

    ``drop_oldest`` keeps latency bounded instead of letting an ever-growing
    queue transcribe minutes-old audio.  Dropped audio is counted so the GUI can
    show "behind real-time".
    """

    def __init__(self, max_items: int = 3, max_seconds: float = 20.0) -> None:
        self.max_items = max(1, int(max_items))
        self.max_seconds = max(1.0, float(max_seconds))
        self._items: list[tuple[np.ndarray, float]] = []
        self.dropped_seconds = 0.0
        self.dropped_items = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def backlog_seconds(self) -> float:
        return sum(seconds for _audio, seconds in self._items)

    def push(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
        seconds = float(audio.size) / float(sample_rate)
        while self._items and (
            len(self._items) >= self.max_items
            or self.backlog_seconds + seconds > self.max_seconds
        ):
            _old, old_seconds = self._items.pop(0)
            self.dropped_items += 1
            self.dropped_seconds += old_seconds
        self._items.append((audio, seconds))

    def pop(self) -> np.ndarray | None:
        if not self._items:
            return None
        return self._items.pop(0)[0]

    def clear(self) -> None:
        self._items.clear()


# --------------------------------------------------- text / hallucination
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+", re.UNICODE)

# Whisper phantom phrases seen repeatedly on silence/music.  These only add a
# diagnostic label; a segment is never removed from the raw transcript.
HALLUCINATION_PHRASES: tuple[str, ...] = (
    "subscribe",
    "subscribe cho kênh",
    "hãy subscribe",
    "đăng ký kênh",
    "đừng quên đăng ký",
    "cảm ơn đã xem",
    "cảm ơn các bạn đã xem",
    "cảm ơn các bạn đã theo dõi",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "ghiền mì gõ",
    "amara.org",
    "subtitle by",
    "phụ đề bởi",
)

_REPEAT_TRIGRAM_LIMIT = 3
_COMPRESSION_RATIO_LIMIT = 2.4

@dataclass(frozen=True)
class DropReason:
    rule: str
    detail: str = ""
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    def format(self) -> str:
        return (f"{self.rule}: {self.detail} "
                f"(no_speech_prob={_fmt_optional(self.no_speech_prob)}, "
                f"avg_logprob={_fmt_optional(self.avg_logprob)}, "
                f"compression_ratio={_fmt_optional(self.compression_ratio)})")

def _fmt_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"

def _repeated_sentence(text: str, minimum: int = 3) -> bool:
    folded = normalise_text(text)
    if not folded:
        return False
    tokens = folded.split()
    if len(tokens) < minimum:
        return False
    for width in range(1, min(12, len(tokens) // minimum) + 1):
        chunks = [tuple(tokens[index:index + width]) for index in range(0, len(tokens) - width + 1, width)]
        if chunks and len(chunks) >= minimum:
            first = chunks[0]
            if first and all(chunk == first for chunk in chunks[:minimum]):
                return True
    return False

def window_drop_reason(text, *, no_speech_prob=None, avg_logprob=None, compression_ratio=None,
                       no_speech_threshold=0.6, log_prob_threshold=-1.0,
                       compression_ratio_threshold=_COMPRESSION_RATIO_LIMIT):
    raw = clean_transcript(text)
    if not raw:
        return DropReason("empty", "no transcript text", no_speech_prob, avg_logprob, compression_ratio)
    if no_speech_prob is not None and no_speech_prob > no_speech_threshold:
        return DropReason("no_speech_prob", f"> {no_speech_threshold:.2f}", no_speech_prob, avg_logprob, compression_ratio)
    low_confidence = (compression_ratio is not None and compression_ratio > compression_ratio_threshold
                      and avg_logprob is not None and avg_logprob < -1.0)
    if low_confidence and _repeated_sentence(raw, minimum=3):
        return DropReason("loop", "same sentence repeated >=3 times with high compression and low confidence", no_speech_prob, avg_logprob, compression_ratio)
    if low_confidence:
        return DropReason("compression_ratio", f"> {compression_ratio_threshold:.2f} with low log-probability", no_speech_prob, avg_logprob, compression_ratio)
    if avg_logprob is not None and avg_logprob < log_prob_threshold:
        return DropReason("avg_logprob", f"< {log_prob_threshold:.2f}", no_speech_prob, avg_logprob, compression_ratio)
    reason = hallucination_reason(raw, avg_logprob=avg_logprob, no_speech_prob=no_speech_prob, compression_ratio=compression_ratio)
    if reason:
        return DropReason("hallucination_rule", reason, no_speech_prob, avg_logprob, compression_ratio)
    return None

_HOTWORD_PROMPT_PREFIXES = ("từ khóa cần chú ý:", "tu khoa can chu y:", "keywords:")
def _prompt_fold(text) -> str:
    """Case/diacritic/punctuation-insensitive key for prompt-echo checks."""
    return normalise_text(strip_accents(str(text)))
def sanitize_hotword_leakage(text, hotwords):
    """Remove prompt/hotword-list echoes without erasing genuine name speech.

    Structural rule: a segment is leakage only when it reproduces the prompt
    as built -- the full joined hotword list (two or more distinct hotwords),
    the prompt prefix followed by that list, or two distinct hotwords joined
    by the list separator.  A single hotword/name spoken on its own is real
    speech and is kept (the old equality check erased it).
    """
    cleaned = clean_transcript(text)
    if not cleaned or not hotwords:
        return cleaned
    if isinstance(hotwords, str):
        raw_phrases = re.split(r"[,;\n\r]+", hotwords)
    else:
        raw_phrases = [str(item) for item in hotwords]
    phrases = []
    seen = set()
    for item in raw_phrases:
        phrase = clean_transcript(item)
        key = normalise_text(phrase)
        if not key or key in seen:
            continue
        seen.add(key)
        phrases.append(phrase)
    if not phrases:
        return cleaned
    folded = _prompt_fold(cleaned)

    def is_hotword_list_echo(value):
        if len(phrases) < 2:
            return False
        list_key = _prompt_fold(" ".join(phrases))
        if value == list_key:
            return True
        # Two or more distinct hotwords joined by the original list separator
        # (punctuation is dropped by the fold).
        for index, first in enumerate(phrases):
            for second in phrases[index + 1:]:
                if value == _prompt_fold(first + " " + second):
                    return True
        return False

    for prefix in _HOTWORD_PROMPT_PREFIXES:
        folded_prefix = _prompt_fold(prefix)
        if folded.startswith(folded_prefix):
            remainder = folded[len(folded_prefix):].strip()
            if not remainder:
                return ""
            if len(phrases) == 1 and remainder == _prompt_fold(phrases[0]):
                return ""
            if is_hotword_list_echo(remainder):
                return ""
            return cleaned
    if is_hotword_list_echo(folded):
        return ""
    return cleaned


def normalise_text(text: str) -> str:
    return _SPACE_RE.sub(" ", _PUNCT_RE.sub(" ", str(text).casefold())).strip()


def clean_transcript(text: str) -> str:
    """Collapse whitespace without touching Vietnamese diacritics."""
    return _SPACE_RE.sub(" ", str(text or "")).strip()


def hallucination_reason(
    text: str,
    *,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
    repeat_limit: int = _REPEAT_TRIGRAM_LIMIT,
) -> str | None:
    """Return a diagnostic reason, or ``None`` for plausible speech.

    This function is deliberately label-only.  Repetition by itself is normal
    singing/chorus behaviour and never marks a segment; a repeated n-gram only
    becomes suspicious when it is combined with low confidence (a high
    compression ratio **and** a poor average log-probability together — audit
    repair A: a high compression ratio alone also occurs on real repeated
    singing such as ``bóng em`` ×30 with a good ``avg_logprob``).
    """
    raw = clean_transcript(text)
    if not raw:
        return "empty segment"
    folded = normalise_text(raw)
    if len(folded.replace(" ", "")) < 2:
        return "too short"
    for phrase in HALLUCINATION_PHRASES:
        if phrase in folded:
            return "known phantom phrase"
    # Audit repair A: a high compression ratio alone is NOT low confidence —
    # real repeated singing ("bóng em " ×30) also compresses to ~3.0 while
    # avg_logprob stays good.  A confidence-based label now requires BOTH a
    # high compression ratio AND a poor average log-probability.
    low_confidence = (
        compression_ratio is not None
        and compression_ratio > _COMPRESSION_RATIO_LIMIT
        and avg_logprob is not None
        and avg_logprob < -1.0
    )
    tokens = folded.split()
    repeated = False
    if len(tokens) >= 6:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        repeated = any(trigrams.count(item) >= repeat_limit for item in set(trigrams))
    if not repeated and len(tokens) >= 4 and len(set(tokens)) == 1:
        repeated = True
    if repeated and low_confidence:
        return "repetition with low confidence"
    if (
        compression_ratio is not None
        and compression_ratio > _COMPRESSION_RATIO_LIMIT
        and avg_logprob is not None
        and avg_logprob < -1.0
    ):
        return "repetitive low-confidence output"
    if avg_logprob is not None and avg_logprob < -1.2 and len(folded) < 20:
        return "low-confidence short output"
    return None


def is_hallucination(
    text: str,
    *,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
    repeat_limit: int = _REPEAT_TRIGRAM_LIMIT,
) -> bool:
    """Backwards-compatible boolean wrapper around :func:`hallucination_reason`."""
    return (
        hallucination_reason(
            text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            compression_ratio=compression_ratio,
            repeat_limit=repeat_limit,
        )
        is not None
    )


def filter_segments(segments: Iterable[SegmentResult]) -> list[SegmentResult]:
    """Label suspected hallucinations; return every segment (never delete)."""
    labelled = []
    for segment in segments:
        reason = hallucination_reason(segment.text, avg_logprob=segment.avg_logprob,
            no_speech_prob=segment.no_speech_prob, compression_ratio=segment.compression_ratio)
        drop = segment.drop_reason or window_drop_reason(segment.text,
            no_speech_prob=segment.no_speech_prob, avg_logprob=segment.avg_logprob,
            compression_ratio=segment.compression_ratio)
        labelled.append(replace(segment, hallucination_reason=reason, drop_reason=drop))
    return labelled


def label_segments(segments: Iterable[SegmentResult]) -> list[SegmentResult]:
    """Explicit alias for :func:`filter_segments` (label-only, no filtering)."""
    return filter_segments(segments)


def strip_overlap(previous: str, new: str, max_words: int = 8) -> str:
    """Remove the word prefix of *new* that repeats the end of *previous*.

    Used for the short boundary overlap between streaming utterances and API
    chunks, so overlapping audio is not shown as duplicated text.
    """
    previous_words = clean_transcript(previous).casefold().split()
    new_text = clean_transcript(new)
    new_words = new_text.split()
    if not previous_words or not new_words:
        return new_text
    limit = min(max_words, len(previous_words), len(new_words))
    for size in range(limit, 0, -1):
        if previous_words[-size:] == [word.casefold() for word in new_words[:size]]:
            return " ".join(new_words[size:])
    return new_text


def join_transcript_parts(parts: Iterable[str]) -> str:
    result = ""
    for part in parts:
        cleaned = clean_transcript(part)
        if not cleaned:
            continue
        if not result:
            result = cleaned
        else:
            result = clean_transcript(result + " " + strip_overlap(result, cleaned))
    return result


def build_initial_prompt(
    keywords: Iterable[str], max_tokens: int = 200, language: str = "vi"
) -> str:
    """Bias Whisper toward the user's keywords with a capped initial prompt."""
    words: list[str] = []
    for keyword in keywords:
        text = clean_transcript(keyword)
        if text and text not in words:
            words.append(text)
    if not words:
        return ""
    prefix = "Từ khóa cần chú ý: " if language == "vi" else "Keywords: "
    prompt = prefix + ", ".join(words) + "."
    if len(prompt.split()) > max_tokens:
        kept: list[str] = []
        for word in prompt.split():
            if len(kept) >= max_tokens - 1:
                break
            kept.append(word)
        prompt = " ".join(kept) + " …"
    return prompt


# ------------------------------------------------------------ local engine
def _default_model_factory(model_ref: str, **kwargs):  # noqa: ANN001
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on install
        raise EngineError(
            "faster-whisper is not installed. Install requirements.txt and a "
            "ctranslate2 wheel for this Python version."
        ) from exc
    return WhisperModel(model_ref, **kwargs)


class LocalEngine:
    """faster-whisper engine with VAD segmentation and bounded latency.

    Model loading is explicit (:meth:`load`) so the GUI can show
    "Loading model X" before opening the audio device.  Listening never
    downloads: unless ``allow_download=True`` (only used by the installer or
    benchmark) the model must already exist in a bundled/user directory.
    """

    def __init__(
        self,
        model_name: str = model_registry.DEFAULT_MODEL_NAME,
        *,
        device: str = "cpu",
        compute_type: str | None = None,
        language: str = "vi",
        keywords: Iterable[str] = (),
        beam_size: int = 2,
        vad_filter: bool = False,
        condition_on_previous_text: bool = False,
        models_dir: str | os.PathLike[str] | None = None,
        allow_download: bool = False,
        model_factory: Callable[..., object] | None = None,
        fallback_chain: Sequence[tuple[str, str, str]] = (),
        cpu_threads: int = 0,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        use_hotwords: bool = False,
        clock: Callable[[], float] = time.monotonic,
        vad_config: VadConfig | None = None,
        device_index: int = 0,
        word_timestamps: bool = False,
    ) -> None:
        self.requested_model = model_name
        self.device = (device or "cpu").strip().lower()
        self.device_index = max(0, int(device_index))
        # ``auto`` is resolved from the compute capability and ctranslate2's
        # reported set when the model is loaded.  There is deliberately no
        # hard-coded fp16 compute type: Pascal/Maxwell cannot use it.
        self.requested_compute_type = (compute_type or "").strip().lower() or None
        if self.requested_compute_type:
            self.compute_type = self.requested_compute_type
        elif self.device.startswith("cuda"):
            self.compute_type = gpu_setup.AUTO
        else:
            self.compute_type = "int8"
        self.word_timestamps = bool(word_timestamps)
        self.language = (language or "vi").strip() or "vi"
        self.keywords = [str(item) for item in keywords]
        self.beam_size = max(1, int(beam_size))
        self.vad_filter = bool(vad_filter)
        self.condition_on_previous_text = False  # never carry hallucinations
        self.models_dir = models_dir
        self.allow_download = bool(allow_download)
        self.model_factory = model_factory or _default_model_factory
        self.fallback_chain = tuple(fallback_chain)
        self.cpu_threads = max(0, int(cpu_threads))
        # C3: no keyword-bearing initial prompt by default.  ``initial_prompt``
        # stays available for callers that explicitly ask for it; hotwords are
        # opt-in and only forwarded when the installed library supports them.
        self.prompt = initial_prompt or ""
        self.hotwords = hotwords or ""
        self.use_hotwords = bool(use_hotwords) and bool(self.hotwords.strip())
        self._dropped_param_keys: set[str] = set()
        self.clock = clock
        self.segmenter = VadSegmenter(vad_config)
        self.queue = BoundedSegmentQueue()
        self._model = None
        self._loaded_target: tuple[str, str, str] | None = None
        self.model_source = "missing"
        self.fallback_used: str | None = None
        self._rtf_ema: float | None = None
        self._last_text = ""
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def rtf(self) -> float | None:
        return self._rtf_ema

    def _targets(self) -> list[tuple[str, str, str]]:
        primary_resolved = model_registry.resolve_model(
            self.requested_model, root=self.models_dir
        )
        primary_name = (
            str(primary_resolved.local_path)
            if primary_resolved.installed and primary_resolved.local_path is not None
            else primary_resolved.repo_id
        )
        targets = [(primary_name, self.compute_type, self.device)]
        for model_name, compute, device in self.fallback_chain:
            resolved = model_registry.resolve_model(model_name, root=self.models_dir)
            if resolved.installed and resolved.local_path is not None:
                targets.append((str(resolved.local_path), compute, device))
            elif self.allow_download:
                targets.append((resolved.repo_id, compute, device))
        return targets

    def load(self, progress: Callable[[int, int], None] | None = None) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            errors: list[str] = []
            gpu_info: gpu_setup.GpuInfo | None = None
            gpu_devices: list[gpu_setup.GpuInfo] = []
            lib_report: gpu_setup.LibReport | None = None
            if self.device.startswith("cuda"):
                try:
                    gpu_devices = gpu_setup.detect_gpus()
                    if 0 <= self.device_index < len(gpu_devices):
                        gpu_info = gpu_devices[self.device_index]
                    # Load the optional pip NVIDIA runtime before ctranslate2
                    # tries to dlopen cublas/cuDNN.  A missing runtime is not
                    # fatal here: the real model load reports the exact name.
                    lib_report = gpu_setup.load_nvidia_libraries()
                    if not lib_report.ok:
                        logger.warning(
                            "NVIDIA runtime incomplete: %s (searched: %s)",
                            lib_report.message,
                            ", ".join(lib_report.directories) or "none",
                        )
                except Exception as exc:  # never block CPU fallback
                    logger.warning("GPU setup failed before model load: %s", exc)
                if self.compute_type == gpu_setup.AUTO:
                    try:
                        self.compute_type = gpu_setup.resolve_compute_type(
                            self.device_index,
                            requested=gpu_setup.AUTO,
                            gpus=gpu_devices,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Could not resolve compute type automatically; using float32: %s",
                            exc,
                        )
                        self.compute_type = "float32"
                logger.info(
                    "Local engine CUDA target: device_index=%s profile=%s "
                    "compute_type=%s driver=%s",
                    self.device_index,
                    gpu_info.profile if gpu_info is not None else "unknown",
                    self.compute_type,
                    gpu_info.driver_version if gpu_info is not None else "unknown",
                )
            targets = self._targets()
            for index, (target, compute, device) in enumerate(targets):
                is_path = Path(target).is_dir()
                if not is_path and not self.allow_download:
                    continue
                kwargs: dict[str, object] = {
                    "device": device,
                    "compute_type": compute,
                    "local_files_only": not self.allow_download,
                }
                if self.cpu_threads:
                    kwargs["cpu_threads"] = self.cpu_threads
                if self.allow_download:
                    kwargs["download_root"] = str(
                        Path(self.models_dir).expanduser()
                        if self.models_dir
                        else model_registry.models_root()
                    )
                if progress is not None:
                    try:
                        progress(0, 1)
                    except Exception as exc:
                        logger.debug("Model load progress callback failed: %s", exc)
                try:
                    model = self.model_factory(target, **kwargs)
                except Exception as exc:
                    message = str(exc)
                    errors.append(f"{target} ({device}/{compute}): {message}")
                    lowered = message.casefold()
                    retryable = any(
                        token in lowered
                        for token in (
                            "out of memory",
                            "cuda",
                            "cudnn",
                            "cublas",
                            "no kernel image",
                            "device",
                        )
                    )
                    if retryable and index + 1 < len(targets):
                        logger.warning(
                            "Model load failed on %s/%s; trying fallback %s",
                            device,
                            compute,
                            targets[index + 1],
                        )
                        continue
                    break
                self._model = model
                self.device = device
                self.compute_type = compute
                self._loaded_target = (target, device, compute)
                self.model_source = "local" if is_path else "downloaded"
                if index > 0:
                    self.fallback_used = f"{target} ({device}/{compute})"
                if progress is not None:
                    try:
                        progress(1, 1)
                    except Exception as exc:
                        logger.debug("Model load progress callback failed: %s", exc)
                return
            location = model_registry.resolve_model(
                self.requested_model, root=self.models_dir
            )
            if not location.installed and not self.allow_download:
                raise ModelNotInstalled(
                    f"Model '{self.requested_model}' is not installed locally. "
                    "Open Settings → Install model, or run: "
                    f"python3 -m audio_whisper.models install {location.name}"
                )
            hint = ""
            if self.device.startswith("cuda") or any(
                "cuda" in item.casefold() for item in errors
            ):
                last_error = errors[-1] if errors else "CUDA error"
                hint = " " + gpu_setup.describe_error(
                    last_error,
                    driver_version=(
                        gpu_info.driver_version if gpu_info is not None else ""
                    ),
                    required=(
                        gpu_setup.required_driver(
                            gpu_info.compute_cap, sys.platform
                        )
                        if gpu_info is not None
                        else None
                    ),
                )
            raise EngineError(
                "Could not load model '"
                + self.requested_model
                + "': "
                + ("; ".join(errors) if errors else "no usable local model")
                + "."
                + hint
            )

    # ---------------------------------------------------------- transcribe
    _SUPPORTED_LOCAL_PARAMS = frozenset(
        {
            "language",
            "beam_size",
            "condition_on_previous_text",
            "temperature",
            "no_speech_threshold",
            "log_prob_threshold",
            "compression_ratio_threshold",
            "vad_filter",
            "vad_parameters",
            "word_timestamps",
            "initial_prompt",
            "hotwords",
        }
    )

    def _transcribe_kwargs(
        self,
        params=None,  # noqa: ANN001 - TranscribeParams (lazy import)
        language: str | None = None,
        prompt: str | None = None,
    ) -> dict[str, object]:
        """Single source of truth for decoder parameters.

        Exactly the GUI ``TranscribeParams`` values are used; keys the local
        engine does not support are dropped deliberately and logged once.
        """
        from .capture_pipeline import TranscribeParams

        if params is None:
            effective = TranscribeParams(
                language=language or self.language,
                beam_size=self.beam_size,
                condition_on_previous_text=False,
                vad_filter=self.vad_filter,
                word_timestamps=self.word_timestamps,
                initial_prompt=self.prompt,
                hotwords=self.hotwords,
                use_hotwords=self.use_hotwords,
            )
        else:
            effective = params
            overrides: dict[str, object] = {}
            if language is not None:
                overrides["language"] = language
            if prompt is not None:
                overrides["initial_prompt"] = prompt
            if overrides:
                effective = effective.with_overrides(**overrides)
        requested = effective.kwargs()
        filtered = {
            key: value
            for key, value in requested.items()
            if key in self._SUPPORTED_LOCAL_PARAMS
        }
        dropped = set(requested) - set(filtered)
        new_keys = dropped - self._dropped_param_keys
        if new_keys:
            logger.info(
                "LocalEngine ignores unsupported decoder parameters: %s",
                ", ".join(sorted(new_keys)),
            )
            self._dropped_param_keys.update(dropped)
        return filtered

    def transcribe(
        self,
        audio,  # noqa: ANN001
        params=None,  # noqa: ANN001 - TranscribeParams (lazy import)
        *,
        language: str | None = None,
        prompt: str | None = None,
        merge_previous: bool = False,
    ) -> TranscriptionResult:
        samples, rate = load_audio_any(audio)
        if samples.size == 0:
            return TranscriptionResult(text="", engine="local")
        duration = max(1e-6, samples.size / float(rate))
        self.load()
        model = self._model
        assert model is not None  # for type checkers
        started = self.clock()
        transcribe_kwargs = self._transcribe_kwargs(params, language, prompt)
        hotwords = transcribe_kwargs.get("hotwords") or ""
        if not isinstance(hotwords, str):
            hotwords = ", ".join(str(item) for item in hotwords)
        try:
            segments_iter, _info = model.transcribe(  # type: ignore[attr-defined]
                samples, **transcribe_kwargs
            )
            raw_segments = list(segments_iter)
        except Exception as exc:
            raise EngineError(
                f"Local transcription failed on {self.device}/"
                f"{self.compute_type}: {exc}"
            ) from exc
        elapsed = max(0.0, self.clock() - started)
        instant_rtf = elapsed / duration
        self._rtf_ema = (
            instant_rtf
            if self._rtf_ema is None
            else 0.8 * self._rtf_ema + 0.2 * instant_rtf
        )
        segments = [
            SegmentResult(
                start=float(getattr(segment, "start", 0.0)),
                end=float(getattr(segment, "end", 0.0)),
                text=(
                    sanitize_hotword_leakage(getattr(segment, "text", ""), hotwords)
                    if hotwords
                    else clean_transcript(getattr(segment, "text", ""))
                ),
                avg_logprob=(
                    float(getattr(segment, "avg_logprob"))
                    if getattr(segment, "avg_logprob", None) is not None
                    else None
                ),
                no_speech_prob=(
                    float(getattr(segment, "no_speech_prob"))
                    if getattr(segment, "no_speech_prob", None) is not None
                    else None
                ),
                compression_ratio=(
                    float(getattr(segment, "compression_ratio"))
                    if getattr(segment, "compression_ratio", None) is not None
                    else None
                ),
                words=tuple(
                    WordResult(
                        word=str(getattr(word, "word", "")),
                        start=float(getattr(word, "start", 0.0)),
                        end=float(getattr(word, "end", 0.0)),
                        probability=(
                            float(getattr(word, "probability"))
                            if getattr(word, "probability", None) is not None
                            else None
                        ),
                    )
                    for word in (getattr(segment, "words", None) or ())
                    if str(getattr(word, "word", "")).strip()
                ),
            )
            for segment in raw_segments
        ]
        # C2: label suspected hallucinations, never delete a segment.  ``text``
        # is the post-filter view used for the normal transcript; every raw
        # segment (including labelled ones) stays in ``segments`` for the Raw
        # transcript and diagnostics.
        labelled = filter_segments(segments)
        kept_texts = []; seen_loops = set()
        for segment in labelled:
            if segment.hallucination_reason: continue
            if segment.drop_reason is not None and segment.drop_reason.rule == "loop":
                key = normalise_text(segment.text)
                if key in seen_loops: continue
                seen_loops.add(key)
            kept_texts.append(segment.text)
        match_text = clean_transcript(" ".join(kept_texts))
        text = match_text
        if merge_previous and self._last_text:
            text = strip_overlap(self._last_text, text)
        if merge_previous:
            self._last_text = clean_transcript(
                (self._last_text + " " + text).strip()
            )
        return TranscriptionResult(
            text=text,
            segments=tuple(labelled),
            rtf=self._rtf_ema,
            engine="local",
            fallback_used=self.fallback_used,
            match_text=match_text,
        )

    # ------------------------------------------------------------ streaming
    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        return self.segmenter.push(chunk)

    def flush(self) -> list[np.ndarray]:
        return self.segmenter.flush()

    def reset_stream(self) -> None:
        self.segmenter.reset()
        self.queue.clear()
        self._last_text = ""

    def set_keywords(self, keywords: Iterable[str]) -> None:
        self.keywords = [str(item) for item in keywords]
        # C3: keywords are for matching, never an implicit decoder prompt.

    def status(self) -> dict[str, object]:
        return {
            "model": self.requested_model,
            "device": self.device,
            "compute_type": self.compute_type,
            "loaded": self.loaded,
            "source": self.model_source,
            "rtf": self.rtf,
            "fallback": self.fallback_used,
            "prompt": self.prompt,
        }


# --------------------------------------------------------------- factories
def engine_from_settings(
    *,
    mode: str = "local",
    provider: str = "groq",
    model: str = model_registry.DEFAULT_MODEL_NAME,
    device: str = "cpu",
    compute_type: str | None = None,
    language: str = "vi",
    keywords: Iterable[str] = (),
    models_dir: str | os.PathLike[str] | None = None,
    groq_keys: Iterable[str] | str = (),
    groq_model: str = DEFAULT_GROQ_MODEL,
    openai_base_url: str = "",
    openai_api_key: str = "",
    openai_model: str = "",
    transport: HttpTransport | None = None,
    model_factory: Callable[..., object] | None = None,
) -> object:
    """Build an engine from GUI/CLI settings (used by the GUI and tests)."""
    # C3: never inject keywords as an implicit initial_prompt.
    prompt = ""
    if mode == "api":
        if provider == "groq":
            return GroqEngine(
                groq_keys,
                model=groq_model,
                language=language,
                prompt=prompt,
                transport=transport,
            )
        if provider in {"openai", "openai-compatible", "compatible"}:
            return OpenAICompatEngine(
                base_url=openai_base_url,
                api_key=openai_api_key,
                model=openai_model,
                language=language,
                prompt=prompt,
                transport=transport,
            )
        raise EngineError(f"Unknown API provider: {provider!r}")
    return LocalEngine(
        model,
        device=device,
        compute_type=compute_type,
        language=language,
        keywords=keywords,
        models_dir=models_dir,
        allow_download=False,
        model_factory=model_factory,
    )


__all__ = [
    "AllKeysExhausted",
    "ApiError",
    "AuthError",
    "BoundedSegmentQueue",
    "DEFAULT_GROQ_MODEL",
    "DropReason",
    "EngineError",
    "GROQ_BASE_URL",
    "GROQ_STATIC_MODELS",
    "GroqEngine",
    "HALLUCINATION_PHRASES",
    "HttpResponse",
    "HttpTransport",
    "KeyPool",
    "KeyStatus",
    "KeyStore",
    "LocalEngine",
    "ModelNotInstalled",
    "OpenAICompatEngine",
    "RateLimitError",
    "SegmentResult",
    "TransportError",
    "TranscriptionResult",
    "UrllibTransport",
    "VadConfig",
    "VadSegmenter",
    "WordResult",
    "build_initial_prompt",
    "clean_transcript",
    "encode_multipart",
    "engine_from_settings",
    "filter_segments",
    "hallucination_reason",
    "is_hallucination",
    "join_transcript_parts",
    "label_segments",
    "load_audio_any",
    "mask_key",
    "normalise_text",
    "parse_duration",
    "parse_retry_after",
    "samples_to_wav_bytes",
    "sanitize_hotword_leakage",
    "split_for_upload",
    "strip_overlap",
    "transcriptions_url",
    "window_drop_reason",
]
