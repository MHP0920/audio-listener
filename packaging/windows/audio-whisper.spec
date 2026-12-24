# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for audio-whisper on Windows.

Windows behaviour is NOT_LIVE_VERIFIED (built/tested only on CI/Windows where
available; the reference development VM is Linux).  Run from packaging/windows:
    pyinstaller audio-whisper.spec

Environment switches:
  AUDIO_WHISPER_GPU=1      bundle NVIDIA cublas/cuDNN/cuda_nvrtc DLLs into app root
  AUDIO_WHISPER_CONSOLE=1  build with console=True
"""
import os
import runpy
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parents[1]
_SHARED = runpy.run_path(str(ROOT / "packaging" / "hidden_imports.py"))
GPU = os.environ.get("AUDIO_WHISPER_GPU", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
CONSOLE = os.environ.get("AUDIO_WHISPER_CONSOLE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

hiddenimports = list(_SHARED["HIDDEN_IMPORTS"])

datas = [
    (str(ROOT / "audio_whisper" / "assets"), "audio_whisper/assets"),
]
# Calibration / learned-cost tables read at runtime by runtime.py and multihyp.py.
for name in ("baseline_vs_new.json", "learned_costs.json"):
    datas.append((str(ROOT / "eval" / "mission_e" / "results" / name), "eval/mission_e/results"))
binaries = []
for package in ("ctranslate2", "onnxruntime", "faster_whisper"):
    try:
        binaries += collect_dynamic_libs(package)
        datas += collect_data_files(package)
    except Exception:
        pass
if GPU:
    for package in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        try:
            binaries += collect_dynamic_libs(package, destdir=".")
        except Exception:
            pass

a = Analysis(
    [str(ROOT / "audio_whisper" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[str(ROOT / "packaging" / "rthook_stdio.py")],
    excludes=["tkinter", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="audio-whisper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=CONSOLE,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="audio-whisper",
)
