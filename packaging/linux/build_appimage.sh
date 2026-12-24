#!/usr/bin/env bash
# Build a portable AppDir/AppImage with the model bundle inside.
# appimagetool is optional; without it the AppDir is still produced.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
BUILD="$ROOT/packaging/build"
APPDIR="$BUILD/AudioWhisper.AppDir"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
  "$APPDIR/usr/share/audio-whisper/models"

python3 -m build --wheel --outdir "$BUILD/dist" >/dev/null
WHEEL="$(ls -1 "$BUILD"/dist/audio_whisper-*.whl 2>/dev/null | head -1 || true)"
if [ -z "$WHEEL" ]; then
  WHEEL="$(ls -1 "$BUILD"/dist/audio-whisper-*.whl | head -1)"
fi
python3 -m venv "$APPDIR/usr/venv"
"$APPDIR/usr/venv/bin/python3" -m pip install --upgrade pip >/dev/null
"$APPDIR/usr/venv/bin/python3" -m pip install --no-cache-dir "$WHEEL"

install -m 0644 packaging/linux/audio-whisper.desktop \
  "$APPDIR/usr/share/applications/audio-whisper.desktop"
install -m 0644 packaging/linux/audio-whisper.svg \
  "$APPDIR/usr/share/icons/hicolor/scalable/apps/audio-whisper.svg"

if [ "${AUDIO_WHISPER_BUNDLE_MODELS:-}" != "" ]; then
  AUDIO_WHISPER_MODELS="$APPDIR/usr/share/audio-whisper/models" \
    "$APPDIR/usr/venv/bin/python3" -m audio_whisper.models install \
      "${AUDIO_WHISPER_BUNDLE_MODELS%%,*}"
fi

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export AUDIO_WHISPER_BUNDLED_MODELS="$HERE/usr/share/audio-whisper/models"
export PATH="$HERE/usr/venv/bin:$PATH"
exec "$HERE/usr/venv/bin/audio-whisper" "$@"
EOF
chmod 0755 "$APPDIR/AppRun"

cp "$APPDIR/usr/share/applications/audio-whisper.desktop" "$APPDIR/"
cp "$APPDIR/usr/share/icons/hicolor/scalable/apps/audio-whisper.svg" "$APPDIR/audio-whisper.svg"

if command -v appimagetool >/dev/null 2>&1; then
  ARCH="$(uname -m)" appimagetool "$APPDIR" "$BUILD/AudioWhisper-${VERSION}-$(uname -m).AppImage"
  echo "Built AppImage"
else
  echo "AppDir ready at $APPDIR (install appimagetool to produce .AppImage)"
fi
