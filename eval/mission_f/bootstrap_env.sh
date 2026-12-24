#!/usr/bin/env bash
# Mission F environment bootstrap: create/reuse a venv at
# ${AGENTOS_SCRATCH:-/tmp}/mf_venv, ensure required packages are importable,
# and print the venv python path on stdout (logs go to stderr).
set -euo pipefail

SCRATCH="${AGENTOS_SCRATCH:-/tmp}"
VENV="${SCRATCH}/mf_venv"
PY="${VENV}/bin/python"

needs_install() {
  "$PY" - <<'PY' >/dev/null 2>&1
import faster_whisper  # noqa: F401
import rapidfuzz  # noqa: F401
import numpy  # noqa: F401
import pytest  # noqa: F401
import PyQt6  # noqa: F401
import sounddevice  # noqa: F401
import plyer  # noqa: F401
import pulsectl  # noqa: F401
import piper  # noqa: F401
PY
}

if [ ! -x "$PY" ]; then
  mkdir -p "$SCRATCH"
  python3 -m venv "$VENV" >&2
fi

if ! needs_install; then
  "$PY" -m pip install --disable-pip-version-check -q \
    'faster-whisper>=1.1,<2' 'rapidfuzz>=3.6' numpy 'pytest>=8' \
    'PyQt6>=6.7,<7' 'sounddevice>=0.4.6' 'plyer>=2.1.0' 'pulsectl>=24.1.0' \
    'piper-tts==1.9.2' >&2
fi

if ! needs_install; then
  echo "bootstrap_env.sh: required packages are still not importable with $PY" >&2
  exit 1
fi

echo "$PY"
