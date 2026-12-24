"""Non-blocking Discord webhook notifications with rate limiting (v5)."""
from __future__ import annotations
import re
import json, logging, threading, time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
logger = logging.getLogger(__name__)
VN_TZ = timezone(timedelta(hours=7))
RATE_LIMIT_REQUESTS = 5
RATE_LIMIT_WINDOW = 2.0
DEFAULT_ATTACHMENT_LIMIT = 8 * 1024 * 1024
DEFAULT_COALESCE_SECONDS = 2.0
# Strongest verdict wins when merging; unknown levels rank below both known ones.
LEVEL_RANK = {"xác nhận": 2, "có thể": 1}


def level_rank(level):
    return LEVEL_RANK.get(str(level), 0)
def mask_webhook_url(url):
    if not url: return ""
    text = str(url); scheme, sep, rest = text.partition("://")
    if not sep: return "***"
    host, slash, _ = rest.partition("/")
    return f"{scheme}{sep}{host}{slash}***" if slash else f"{scheme}{sep}{host}"
def _safe_error(exc, webhook):
    """Exception text without the webhook secret (requests quotes the URL path)."""
    text = f"{type(exc).__name__}: {exc}"
    url = str(webhook or "")
    path = url.partition("://")[2].partition("/")[2]
    if url: text = text.replace(url, mask_webhook_url(url))
    if path: text = text.replace(path, "***")
    return re.sub(r"(/api/webhooks/)[^\s'\")]+", r"\1***", text)
def vietnam_time(value=None):
    if value is None: moment = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    else: moment = datetime.fromtimestamp(float(value), timezone.utc)
    return moment.astimezone(VN_TZ).isoformat(timespec="seconds")
@dataclass
class DiscordMatch:
    keyword: str
    sentence: str
    sources: dict[str, float] = field(default_factory=dict)
    level: str = "xác nhận"
    wav_path: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    count: int = 1
    targets: tuple[str, ...] = ()
    def merged_with(self, other):
        best = dict(self.sources)
        for source, score in other.sources.items(): best[source] = max(float(score), float(best.get(source, 0.0)))
        sentence = self.sentence
        if other.sentence and other.sentence not in sentence:
            sentence = f"{sentence} | {other.sentence}" if sentence else other.sentence
        level = self.level if level_rank(self.level) >= level_rank(other.level) else other.level
        return DiscordMatch(keyword=self.keyword, sentence=sentence, sources=best, level=level,
                            wav_path=other.wav_path or self.wav_path, timestamp=other.timestamp, count=self.count + other.count,
                            targets=other.targets or self.targets)
    def payload(self):
        source_text = ", ".join(f"{name}={float(score):.2f}" for name, score in self.sources.items())
        return {"username": "audio-whisper", "content": f"🔔 **{self.keyword}** — {self.level}",
                "embeds": [{"title": f"Keyword: {self.keyword}", "description": self.sentence[:1800],
                            "color": 0x2ECC71 if self.level == "xác nhận" else 0xF1C40F,
                            "fields": [{"name": "Level", "value": self.level, "inline": True},
                                       {"name": "Vietnam time", "value": vietnam_time(self.timestamp), "inline": True},
                                       {"name": "Sources", "value": source_text or "n/a", "inline": False},
                                       {"name": "Matches", "value": str(self.count), "inline": True}]}]}
def build_payload(match): return match.payload()
class DiscordNotifier:
    def __init__(self, webhooks, *, post=None, clock=time.monotonic, sleeper=time.sleep,
                 coalesce_seconds=DEFAULT_COALESCE_SECONDS, attachment_limit=DEFAULT_ATTACHMENT_LIMIT,
                 queue_limit=1000, start_worker=True, send_possible=False):
        values = [webhooks] if isinstance(webhooks, str) else list(webhooks or [])
        self.webhooks = [str(item) for item in values if str(item).strip()]
        self.post = post; self.clock = clock; self.sleeper = sleeper
        self.coalesce_seconds = float(coalesce_seconds); self.attachment_limit = int(attachment_limit)
        self.queue_limit = int(queue_limit); self.send_possible = bool(send_possible)
        self._pending = []; self._urgent = []; self._last_keyword = ""; self._last_enqueue_at = 0.0
        self._pending_since = None
        self._lock = threading.RLock(); self._wake = threading.Event(); self._stop = threading.Event()
        self._force = threading.Event()
        self._idle = threading.Event(); self._idle.set()
        self._sent_times = {url: [] for url in self.webhooks}; self.sent_count = 0; self.dropped_count = 0; self.last_error = ""
        self._worker = None
        if start_worker:
            self._worker = threading.Thread(target=self._run, name="discord-notifier", daemon=True); self._worker.start()
    @property
    def pending_count(self):
        with self._lock: return len(self._pending)
    def enqueue(self, match):
        targets = tuple(getattr(match, "targets", ()) or ())
        if not targets and not self.webhooks: return False
        if match.level not in {"xác nhận", "có thể"}: return False
        if match.level == "có thể" and not self.send_possible: return False
        with self._lock:
            if len(self._pending) >= self.queue_limit:
                self.dropped_count += 1; logger.warning("discord queue full; dropping oldest pending match"); self._pending.pop(0)
            now = self.clock()
            if self._pending and self._last_keyword == match.keyword and 0 <= now - self._last_enqueue_at <= self.coalesce_seconds:
                self._pending[-1] = self._pending[-1].merged_with(match); self._last_enqueue_at = now
            else:
                if not self._pending: self._pending_since = now
                self._pending.append(match); self._last_keyword = match.keyword; self._last_enqueue_at = now
            self._wake.set(); return True
    def send_test(self, webhook=None):
        targets = (str(webhook),) if webhook else ()
        if webhook: self._sent_times.setdefault(str(webhook), [])
        match = DiscordMatch(keyword="TEST", sentence="audio-whisper Discord test notification", sources={"test": 1.0}, level="xác nhận", targets=targets)
        # Test messages bypass the coalescing window and never merge with real
        # keyword matches, so the GUI test button feels immediate.
        if self._worker is not None:
            with self._lock: self._urgent.append(match)
            self._wake.set(); return True
        return self.enqueue(match)
    def _dispatch(self, batch):
        sent = 0
        for match in batch:
            targets = tuple(getattr(match, "targets", ()) or ()) or tuple(self.webhooks)
            for webhook in targets:
                if self._send(webhook, match): sent += 1
        self.sent_count += sent; return sent
    def process_pending(self):
        """Drain every queued item now, ignoring the coalescing window."""
        with self._lock:
            batch = self._urgent + self._pending
            self._urgent = []; self._pending = []
            self._last_keyword = ""; self._last_enqueue_at = 0.0; self._pending_since = None
            self._force.clear()
        return self._dispatch(batch)
    def flush(self, timeout=10.0):
        self._force.set(); self._wake.set()
        if self._worker is None:
            return self.process_pending()
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self.pending_count == 0 and not self._urgent and self._idle.is_set(): break
            time.sleep(0.005)
        return self.sent_count
    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                has_urgent = bool(self._urgent)
                has_pending = bool(self._pending)
                since = self._pending_since
            force = self._force.is_set()
            if not has_urgent and not has_pending:
                self._wake.wait(0.25); self._wake.clear(); continue
            if has_urgent:
                # send_test bypasses the window and never merges with or drains
                # pending keyword matches early.
                with self._lock: batch = self._urgent; self._urgent = []
                self._idle.clear()
                try: self._dispatch(batch)
                except Exception as exc:
                    self.last_error = str(exc); logger.warning("discord worker error: %s", exc)
                finally: self._idle.set()
                continue
            if not force:
                remaining = (since if since is not None else self.clock()) + self.coalesce_seconds - self.clock()
                if remaining > 0:
                    # Hold the group until the window measured from its first
                    # item has elapsed; new same-keyword matches still merge.
                    self._wake.wait(min(remaining, 0.25)); self._wake.clear(); continue
            self._idle.clear()
            try: self.process_pending()
            except Exception as exc:
                self.last_error = str(exc); logger.warning("discord worker error: %s", exc)
            finally: self._idle.set()
        # Shutdown: never lose queued items.
        self._idle.clear()
        try: self.process_pending()
        except Exception as exc:
            self.last_error = str(exc); logger.warning("discord worker shutdown error: %s", exc)
        finally: self._idle.set()
    def _respect_rate_limit(self, webhook):
        now = self.clock(); times = [t for t in self._sent_times.setdefault(webhook, []) if now - t < RATE_LIMIT_WINDOW]
        self._sent_times[webhook] = times
        if len(times) >= RATE_LIMIT_REQUESTS:
            wait = RATE_LIMIT_WINDOW - (now - times[0])
            if wait > 0:
                self.sleeper(wait)
                if self.clock() - now < wait: self._sent_times[webhook] = times[1:]
        self._sent_times.setdefault(webhook, []).append(self.clock())
    def _post_once(self, webhook, match):
        payload = build_payload(match); wav_path = match.wav_path
        if wav_path:
            path = Path(wav_path)
            try:
                if path.is_file() and path.stat().st_size <= self.attachment_limit:
                    data = path.read_bytes()
                    return (self.post or _default_post)(webhook, data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                                                         files={"file": (path.name, data, "audio/wav")}, timeout=10)
                logger.warning("discord attachment skipped (missing or > limit): %s", path.name)
            except OSError as exc: logger.warning("discord attachment failed: %s", exc)
        return (self.post or _default_post)(webhook, json=payload, timeout=10)
    def _send(self, webhook, match):
        self._respect_rate_limit(webhook)
        try: response = self._post_once(webhook, match)
        except Exception as exc:
            self.last_error = _safe_error(exc, webhook); logger.warning("discord post failed for %s: %s", mask_webhook_url(webhook), self.last_error); return False
        status = int(getattr(response, "status_code", 200))
        if status == 429:
            retry_after = _retry_after(response); logger.warning("discord 429 for %s; Retry-After %.1f s", mask_webhook_url(webhook), retry_after); self.sleeper(retry_after)
            try:
                response = self._post_once(webhook, match); status = int(getattr(response, "status_code", 200))
            except Exception as exc:
                self.last_error = _safe_error(exc, webhook); return False
        if status >= 400:
            self.last_error = f"HTTP {status}"; logger.warning("discord HTTP %s for %s", status, mask_webhook_url(webhook)); return False
        return True
    def close(self, timeout=2.0):
        self._stop.set(); self._force.set(); self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            if not self._worker.is_alive() and (self._pending or self._urgent):
                # The worker already drained on shutdown; this only guards the
                # never-started / already-finished edge case.
                self.process_pending()
        elif self._pending or self._urgent:
            self.process_pending()
def _retry_after(response):
    headers = getattr(response, "headers", {}) or {}
    try: value = headers.get("Retry-After") or headers.get("retry-after")
    except Exception: value = None
    if value is None:
        try:
            payload = response.json()
            if isinstance(payload, dict): value = payload.get("retry_after")
        except Exception: value = None
    try: return max(0.0, float(value))
    except (TypeError, ValueError): return 1.0
def _default_post(*args, **kwargs):
    import requests
    return requests.post(*args, **kwargs)
DiscordQueue = DiscordNotifier
__all__ = ["DEFAULT_ATTACHMENT_LIMIT", "DEFAULT_COALESCE_SECONDS", "DiscordMatch", "DiscordNotifier", "DiscordQueue", "LEVEL_RANK", "RATE_LIMIT_REQUESTS", "RATE_LIMIT_WINDOW", "VN_TZ", "build_payload", "level_rank", "mask_webhook_url", "vietnam_time"]
