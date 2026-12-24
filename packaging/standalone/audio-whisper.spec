# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone audio-whisper folder build.

Model weights are NOT included.  Build on Linux or Windows separately
(PyInstaller is not a cross-compiler); Windows artifacts remain NOT_LIVE_VERIFIED.

Optional environment switches:
  AUDIO_WHISPER_GPU=1     bundle NVIDIA cublas/cuDNN/cuda_nvrtc DLLs into the
                          application root (collect_dynamic_libs(..., destdir='.'))
  AUDIO_WHISPER_CONSOLE=1 build with a console window (diagnostics/smoke logs)
  AUDIO_WHISPER_ONEFILE=1 build one self-extracting exe instead of a folder
"""
import os
import runpy
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parents[1]
STANDALONE = Path(SPECPATH).resolve()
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

ONEFILE = os.environ.get("AUDIO_WHISPER_ONEFILE", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

datas = [(str(ROOT / "audio_whisper" / "assets"), "audio_whisper/assets")]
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
    # requirements-gpu.txt installs nvidia-cublas-cu12, nvidia-cudnn-cu12 and
    # (depending on ctranslate2) cuda-nvrtc.  Flatten their DLLs next to the
    # executable so gpu_setup.discover_nvidia_libs finds them when frozen.
    for package in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
        try:
            binaries += collect_dynamic_libs(package, destdir=".")
        except Exception:
            pass

hiddenimports = list(_SHARED["HIDDEN_IMPORTS"])

a = Analysis(
    [str(STANDALONE / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    runtime_hooks=[str(ROOT / "packaging" / "rthook_stdio.py")],
    excludes=["tkinter", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    *([a.binaries, a.datas] if ONEFILE else [[]]),
    exclude_binaries=not ONEFILE,
    name="audio-whisper",
    debug=False,
    strip=False,
    upx=False,
    console=CONSOLE,
)
if not ONEFILE:
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="audio-whisper-standalone",
    )
