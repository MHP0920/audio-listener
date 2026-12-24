"""D7: every package/eval module imports with POSIX-only modules blocked."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_BLOCKED = ("resource", "fcntl", "pwd", "grp", "termios")

_IMPORT_SCRIPT = r"""
import importlib
import importlib.util
import pathlib
import pkgutil
import sys

ROOT = pathlib.Path(sys.argv[1]).resolve()
BLOCKED = set(sys.argv[2].split(","))
for name in BLOCKED:
    sys.modules[name] = None

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _import_one(modname, path=None):
    try:
        if path is not None:
            spec = importlib.util.spec_from_file_location(modname, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"no spec for {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[modname] = module
            spec.loader.exec_module(module)
            return module
        return importlib.import_module(modname)
    except ImportError as exc:
        text = f"{exc} {getattr(exc, 'name', '')}"
        if any(name in text for name in BLOCKED):
            raise AssertionError(f"blocked POSIX module imported while loading {modname}: {exc}") from exc
        optional = {"torch", "df", "faster_whisper", "ctranslate2", "librosa", "datasets", "soundfile", "keyring", "piper", "soundcard", "sounddevice", "pyaudiowpatch", "plyer"}
        missing = getattr(exc, "name", "") or ""
        if missing.split(".")[0] in optional:
            return None
        raise

import audio_whisper
modules = ["audio_whisper"]
for info in pkgutil.walk_packages(audio_whisper.__path__, "audio_whisper."):
    modules.append(info.name)
for modname in sorted(set(modules)):
    _import_one(modname)

index = 0
for folder in ("eval/mission_e", "eval/mission_f"):
    base = ROOT / folder
    if not base.is_dir():
        continue
    for path in sorted(base.glob("*.py")):
        index += 1
        _import_one(f"_d7_eval_{folder.replace('/', '_')}_{index}_{path.stem}", path)
print("D7_IMPORTS_OK")

if len(sys.argv) > 3:
    bad = pathlib.Path(sys.argv[3])
    try:
        _import_one("_d7_mutation_bad", bad)
    except AssertionError as exc:
        print("D7_MUTATION_KILLED:" + str(exc))
    except ImportError as exc:
        print("D7_MUTATION_IMPORT_ERROR:" + str(exc))
    else:
        raise SystemExit("mutation module with top-level 'import resource' was not rejected")
"""


def _run(script: str, cwd: Path, *extra: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-c", script, str(ROOT), ",".join(_BLOCKED), *extra],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def test_all_modules_import_with_posix_only_modules_blocked(tmp_path):
    result = _run(_IMPORT_SCRIPT, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "D7_IMPORTS_OK" in result.stdout


def test_mutation_self_check_rejects_top_level_resource_import(tmp_path):
    bad = tmp_path / "bad_module.py"
    bad.write_text("import resource\n", encoding="utf-8")
    result = _run(_IMPORT_SCRIPT, tmp_path, str(bad))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "D7_MUTATION_" in result.stdout, result.stdout + result.stderr
    assert "resource" in result.stdout
