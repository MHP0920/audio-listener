import logging
import subprocess
import sys
from pathlib import Path

from audio_whisper import discord_notify

ROOT = Path(__file__).resolve().parents[1]


def test_runtime_hook_replaces_missing_stdio(tmp_path):
    code = (
        "import os,sys,runpy;"
        f"os.environ['LOCALAPPDATA']={str(tmp_path)!r};"
        "sys.stdout=sys.stderr=None;"
        f"runpy.run_path({str(ROOT / 'packaging' / 'rthook_stdio.py')!r});"
        "sys.stderr.write('hello');sys.stderr.flush()"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    assert (tmp_path / "audio-whisper" / "logs" / "console.log").read_text() == "hello"


def test_both_specs_use_the_runtime_hook():
    for spec in ("standalone", "windows"):
        text = (ROOT / "packaging" / spec / "audio-whisper.spec").read_text()
        assert "rthook_stdio.py" in text and "learned_costs.json" in text


def test_webhook_secret_never_reaches_log_or_last_error(caplog):
    hook = "https://discord.com/api/webhooks/111/FAKE-SECRET-TOKEN"

    def post(url, **kwargs):
        raise OSError("Max retries exceeded with url: /api/webhooks/111/FAKE-SECRET-TOKEN")

    notifier = discord_notify.DiscordNotifier([hook], post=post)
    match = discord_notify.DiscordMatch(
        keyword="k", sentence="s", sources={"t": 1.0}, level="x"
    )
    with caplog.at_level(logging.WARNING):
        assert notifier._send(hook, match) is False
    assert "FAKE-SECRET-TOKEN" not in caplog.text + notifier.last_error
    assert "***" in notifier.last_error
