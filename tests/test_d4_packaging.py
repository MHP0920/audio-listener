"""D4: shared hidden imports, Start-Process smoke-test check, console option, smoke log."""
from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_both_specs_load_one_shared_hidden_imports_list():
    shared = ROOT / "packaging" / "hidden_imports.py"
    assert shared.is_file(), "packaging/hidden_imports.py must be the single shared list"
    namespace = runpy.run_path(str(shared))
    imports = list(namespace["HIDDEN_IMPORTS"])
    required = {
        "plyer.platforms.win.notification",
        "soundcard",
        "sounddevice",
        "pyaudiowpatch",
    }
    assert required <= set(imports), required - set(imports)
    for rel in (
        Path("packaging/standalone/audio-whisper.spec"),
        Path("packaging/windows/audio-whisper.spec"),
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "hidden_imports.py" in text, rel
        assert "HIDDEN_IMPORTS" in text, rel
        assert re.search(r"hiddenimports\s*=\s*.*HIDDEN_IMPORTS", text), rel


def test_specs_support_console_option():
    for rel in (
        Path("packaging/standalone/audio-whisper.spec"),
        Path("packaging/windows/audio-whisper.spec"),
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "AUDIO_WHISPER_CONSOLE" in text, rel
        assert re.search(r"console\s*=\s*CONSOLE", text), rel
        assert re.search(r"CONSOLE\s*=", text), rel


def test_build_windows_ps1_uses_start_process_wait_passthru_exitcode():
    ps1 = (
        ROOT / "packaging" / "standalone" / "build_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "Start-Process" in ps1
    assert "-Wait" in ps1
    assert "-PassThru" in ps1
    assert "ExitCode" in ps1
    assert "& $Bin --smoke-test" not in ps1
    assert re.search(
        r"Start-Process\s+-FilePath\s+\$Bin\s+-ArgumentList\s+['\"]--smoke-test['\"]"
        r"\s+-Wait\s+-PassThru",
        ps1,
    ), "smoke test must use Start-Process -Wait -PassThru"
    assert "-Console" in ps1
    assert "AUDIO_WHISPER_CONSOLE" in ps1


def test_build_md_documents_cmd_commands():
    text = (ROOT / "packaging" / "standalone" / "BUILD.md").read_text(encoding="utf-8")
    assert "AUDIO_WHISPER_GPU=1" in text
    assert "requirements-gpu.txt" in text
    assert "-Gpu" in text
    assert "-Console" in text
    assert "build_windows.ps1" in text
    assert "powershell" in text.lower() or "cmd" in text.lower()


def _smoke_env(tmp_path, fake_path: Path | None = None):
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["AUDIO_WHISPER_SMOKE_LOG"] = str(tmp_path / "smoke.log")
    if fake_path is None:
        env["PYTHONPATH"] = str(ROOT)
    else:
        env["PYTHONPATH"] = str(fake_path)
    return env


def test_entry_smoke_test_writes_log_and_exits_zero(tmp_path):
    log = tmp_path / "smoke.log"
    env = _smoke_env(tmp_path)
    result = subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "standalone" / "entry.py"), "--smoke-test"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "audio-whisper smoke-test OK" in result.stdout
    assert str(log) in result.stdout + result.stderr
    assert log.is_file() and "smoke-test OK" in log.read_text(encoding="utf-8")


def test_entry_smoke_test_failure_exits_nonzero_and_prints_log_path(tmp_path):
    log = tmp_path / "smoke.log"
    fake = tmp_path / "fake_site"
    pkg = fake / "audio_whisper"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "raise ImportError('broken smoke import marker')\n", encoding="utf-8"
    )
    env = _smoke_env(tmp_path, fake)
    result = subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "standalone" / "entry.py"), "--smoke-test"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert str(log) in combined, "the smoke-test log path must be printed"
    assert log.is_file(), "a failed smoke test must write a log file"
    log_text = log.read_text(encoding="utf-8")
    assert "broken smoke import marker" in log_text


def test_app_main_smoke_test_writes_log_and_exits_zero(tmp_path):
    log = tmp_path / "smoke.log"
    env = _smoke_env(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "audio_whisper.app", "--smoke-test"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "audio-whisper smoke-test OK" in result.stdout
    assert str(log) in result.stdout + result.stderr
    assert log.is_file()
