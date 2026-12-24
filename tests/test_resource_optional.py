"""Windows compatibility: the POSIX-only ``resource`` module is optional."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_MISSING = object()


def _restore_module(key: str, saved: object) -> None:
    if saved is _MISSING:
        sys.modules.pop(key, None)
    else:
        sys.modules[key] = saved


def test_cascade_and_diagnose_import_without_resource() -> None:
    keys = (
        "resource",
        "audio_whisper",
        "audio_whisper.cascade",
        "audio_whisper.diagnose",
    )
    saved_modules = {key: sys.modules.get(key, _MISSING) for key in keys}

    package = saved_modules["audio_whisper"]
    if isinstance(package, type(sys)):
        saved_attrs = {
            name: package.__dict__.get(name, _MISSING) for name in ("cascade", "diagnose")
        }
    else:
        saved_attrs = None

    try:
        sys.modules["resource"] = None
        sys.modules.pop("audio_whisper.cascade", None)
        sys.modules.pop("audio_whisper.diagnose", None)

        cascade = importlib.import_module("audio_whisper.cascade")
        diagnose = importlib.import_module("audio_whisper.diagnose")

        assert cascade.resource is None
        assert diagnose.resource is None
        assert cascade._current_rss_mb() is None
        assert diagnose._rss_mb() is None
    finally:
        current_package = sys.modules.get("audio_whisper")
        if isinstance(current_package, type(sys)):
            if saved_attrs is not None and saved_modules["audio_whisper"] is current_package:
                for name, value in saved_attrs.items():
                    if value is _MISSING:
                        current_package.__dict__.pop(name, None)
                    else:
                        setattr(current_package, name, value)
            elif saved_modules["audio_whisper"] is _MISSING or saved_attrs is None:
                current_package.__dict__.pop("cascade", None)
                current_package.__dict__.pop("diagnose", None)
        for key, value in saved_modules.items():
            _restore_module(key, value)


def test_run_eval_imports_without_resource() -> None:
    probe_name = "run_eval_no_resource_probe"
    saved_resource = sys.modules.get("resource", _MISSING)
    saved_probe = sys.modules.get(probe_name, _MISSING)
    saved_path = list(sys.path)
    run_eval_path = (
        Path(__file__).resolve().parents[1] / "eval" / "mission_e" / "run_eval.py"
    )

    try:
        sys.modules["resource"] = None
        sys.modules.pop(probe_name, None)
        spec = importlib.util.spec_from_file_location(probe_name, run_eval_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert mod.resource is None
        assert mod._rss_mb() is None
    finally:
        _restore_module("resource", saved_resource)
        _restore_module(probe_name, saved_probe)
        sys.path[:] = saved_path
