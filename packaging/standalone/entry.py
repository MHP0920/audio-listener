#!/usr/bin/env python3
"""Standalone launcher used by the PyInstaller recipe.

``--smoke-test`` verifies bundled imports with QT_QPA_PLATFORM=offscreen, writes
a log file (path printed to stdout/stderr) and exits 0 on success or non-zero on
failure.  A log file is required because the default windowed (console=False)
executable has no visible console.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path


def _smoke_log_path() -> Path:
    env = os.environ.get("AUDIO_WHISPER_SMOKE_LOG")
    if env:
        return Path(env).expanduser()
    return Path(tempfile.gettempdir()) / "audio-whisper-smoke-test.log"


def main() -> int:
    if "--smoke-test" in sys.argv:
        log_path = _smoke_log_path()
        try:
            import audio_whisper
            from audio_whisper import calibration, diagnose, feedback, matcher, multihyp  # noqa: F401
            from audio_whisper import aliases, two_streams, acoustic_kws, cascade  # noqa: F401

            if getattr(sys, "frozen", False):
                # Prove the bundle can load the GUI, the model backends and, on
                # Windows, the loopback capture libraries (with their data files).
                import ctranslate2, faster_whisper, huggingface_hub, onnxruntime, tqdm  # noqa: E401,F401
                from audio_whisper import app, gui  # noqa: F401

                if sys.platform.startswith("win"):
                    import pyaudiowpatch, soundcard  # noqa: E401,F401
            message = f"audio-whisper smoke-test OK version={audio_whisper.__version__}"
        except Exception:
            details = traceback.format_exc()
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text(details, encoding="utf-8")
            except Exception:
                pass
            line = f"audio-whisper smoke-test FAILED; log={log_path}"
            print(line)
            print(line, file=sys.stderr)
            return 1
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(message + "\n", encoding="utf-8")
        except Exception:
            pass
        print(message)
        print(f"audio-whisper smoke-test log: {log_path}")
        return 0
    from audio_whisper.app import main as app_main

    return int(app_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
