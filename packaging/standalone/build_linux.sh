#!/usr/bin/env bash
# Build the Linux standalone folder with PyInstaller and smoke-test it.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${STANDALONE_BUILD_DIR:-$ROOT/packaging/build/standalone-linux}"
VENV_DIR="${STANDALONE_VENV_DIR:-$BUILD_DIR/venv}"
cd "$ROOT"
pin=""
if [ -n "${STANDALONE_PYTHON:-}" ]; then
  pin="$STANDALONE_PYTHON"
elif [ ! -x "$VENV_DIR/bin/python" ]; then
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r requirements.txt pyinstaller
fi
PY="${pin:-$VENV_DIR/bin/python}"
if ! "$PY" -c 'import PyInstaller' >/dev/null 2>&1; then
  "$PY" -m pip install pyinstaller
fi
"$PY" -m PyInstaller --noconfirm --clean \
  --distpath "$BUILD_DIR/dist" --workpath "$BUILD_DIR/work" \
  "$ROOT/packaging/standalone/audio-whisper.spec"
BIN="$BUILD_DIR/dist/audio-whisper-standalone/audio-whisper"
if [ ! -x "$BIN" ]; then
  echo "standalone binary missing: $BIN" >&2
  exit 1
fi
QT_QPA_PLATFORM=offscreen "$BIN" --smoke-test
if find "$BUILD_DIR/dist" -name 'model.bin' | grep -q .; then
  echo "model.bin must not be bundled" >&2
  exit 1
fi
du -sh "$BUILD_DIR/dist/audio-whisper-standalone"
echo "Linux standalone built and smoke-tested: $BIN"
