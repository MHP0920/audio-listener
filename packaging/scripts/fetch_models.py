#!/usr/bin/env python3
"""Build-time helper: fetch CTranslate2 models into a bundle directory.

Distributions use this so the installed package is offline-ready.  Run it
explicitly at package build time (never while the GUI is listening)::

    python3 packaging/scripts/fetch_models.py --dest packaging/build/models \
        --models large-v3-turbo,small

Only models whose licence permits redistribution should be shipped.  Whisper
weights and the common CT2 conversions are MIT; verify the model card of any
third-party conversion before distributing a bundle.  A wheel stays small by
default; models are a separate installer/.deb/AppImage payload.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio_whisper import models  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        default="packaging/build/models",
        help="Bundle directory (becomes /usr/share/audio-whisper/models).",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated names (default: recommended + small).",
    )
    parser.add_argument(
        "--recommended",
        action="store_true",
        help="Use this machine's recommended model instead of the default list.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    destination = Path(args.dest).expanduser().resolve()
    if args.models:
        names = [item.strip() for item in args.models.split(",") if item.strip()]
    elif args.recommended:
        names = [models.recommend().model]
    else:
        names = ["small"]
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Bundling {', '.join(names)} into {destination}")
    for name in names:
        path = models.install_model(
            name,
            root=destination,
            progress=_progress(name),
        )
        print(f"  {name}: {path}")
        print(f"  licence: {models.get_spec(name).license}")
    return 0


def _progress(name: str):
    state = {"last": -1}

    def report(done: int, total: int) -> None:
        percent = int(done * 100 / total) if total else 0
        if percent == state["last"] and percent not in (0, 100):
            return
        state["last"] = percent
        sys.stderr.write(f"\r{name}: {percent:3d}%")
        if percent >= 100:
            sys.stderr.write("\n")
        sys.stderr.flush()

    return report


if __name__ == "__main__":
    raise SystemExit(main())
