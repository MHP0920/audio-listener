"""Single shared PyInstaller hidden-imports list for every audio-whisper spec.

Plain Python (no PyInstaller import) so tests can load it without PyInstaller.
Both packaging/standalone/audio-whisper.spec and packaging/windows/audio-whisper.spec
load this file at build time.
"""
from __future__ import annotations

HIDDEN_IMPORTS = [
    # audio-whisper application modules used dynamically/by config
    "audio_whisper.app",
    "audio_whisper.diagnose",
    "audio_whisper.multihyp",
    "audio_whisper.calibration",
    "audio_whisper.feedback",
    "audio_whisper.two_streams",
    "audio_whisper.cascade",
    "audio_whisper.acoustic_kws",
    "audio_whisper.aliases",
    # transcription / audio backends
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "numpy",
    "requests",
    # Windows capture/notification/credential backends (harmless no-ops elsewhere)
    "soundcard",
    "sounddevice",
    "pyaudiowpatch",
    "plyer.platforms.win.notification",
    "keyring.backends.Windows",
]
