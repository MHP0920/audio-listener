#!/usr/bin/env python3
"""Check Mission E / audio_whisper frozen tree hashes WITHOUT using git.

Compares every file under ``audio_whisper/`` and ``eval/mission_e/`` against
``frozen_hashes.json`` (sha256 captured from LKG dc3de0e).  Ignores Python
bytecode caches so pytest runs do not create false failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_MANIFEST = SCRIPT_DIR / "frozen_hashes.json"
WATCHED_DIRS = ("audio_whisper", "eval/mission_e")
IGNORED_PARTS = {"__pycache__", ".pytest_cache"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _current_files(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for rel_dir in WATCHED_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if any(part in IGNORED_PARTS for part in path.parts):
                continue
            if path.suffix in IGNORED_SUFFIXES:
                continue
            rel = path.relative_to(root).as_posix()
            found[rel] = _sha256(path)
    return found


def check(root: Path, manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"invalid frozen hash manifest: {manifest_path}")
    current = _current_files(root)
    missing = sorted(set(expected) - set(current))
    extra = sorted(set(current) - set(expected))
    modified = sorted(
        rel for rel in set(expected) & set(current) if expected[rel] != current[rel]
    )
    return {
        "passed": not (missing or extra or modified),
        "base_lkg": manifest.get("base_lkg", ""),
        "manifest_sha256": _sha256(manifest_path),
        "files_checked": len(expected),
        "missing": missing,
        "extra": extra,
        "modified": modified,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify frozen Mission E / audio_whisper files")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = parser.parse_args(argv)
    result = check(Path(args.root), Path(args.manifest))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
