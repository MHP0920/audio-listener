"""PyInstaller runtime hook: give a windowed (console=False) exe real stdio.

On Windows such an exe starts with sys.stdout/sys.stderr set to None, so any
library that writes to them (tqdm during "Install model", logging, warnings)
raises.  Send both to a per-user log file that is rewritten on every start.
"""
import os
import sys

if sys.stdout is None or sys.stderr is None:
    try:
        _base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        _dir = os.path.join(_base, "audio-whisper", "logs")
        os.makedirs(_dir, exist_ok=True)
        _stream = open(os.path.join(_dir, "console.log"), "w", encoding="utf-8",
                       errors="replace", buffering=1)
    except OSError:
        _stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _stream
    if sys.stderr is None:
        sys.stderr = _stream
