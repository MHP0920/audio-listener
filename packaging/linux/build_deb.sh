#!/usr/bin/env bash
# Build a Debian package with an optional offline model bundle.
#
#   ./packaging/linux/build_deb.sh                    # small wheel install
#   ./packaging/linux/build_deb.sh --with-models      # fetch models first
#
# Requires: python3, python3-venv, dpkg-deb, fakeroot, network at build time.
# Windows behaviour is NOT_LIVE_VERIFIED (see ../README.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PKG=audio-whisper
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
ARCH="$(dpkg --print-architecture)"
BUILD="$ROOT/packaging/build"
STAGE="$BUILD/${PKG}_${VERSION}_${ARCH}"
WITH_MODELS=0
MODEL_LIST="${AUDIO_WHISPER_BUNDLE_MODELS:-small}"

for arg in "$@"; do
  case "$arg" in
    --with-models) WITH_MODELS=1 ;;
    --models=*) MODEL_LIST="${arg#--models=}" ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" "$STAGE/opt/$PKG" "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" "$STAGE/usr/share/icons/hicolor/scalable/apps"

python3 -m build --wheel --outdir "$BUILD/dist" >/dev/null
WHEEL="$(ls -1 "$BUILD"/dist/${PKG}-${VERSION}-*.whl | head -1)"

python3 -m venv "$STAGE/opt/$PKG/venv"
"$STAGE/opt/$PKG/venv/bin/python3" -m pip install --upgrade pip >/dev/null
"$STAGE/opt/$PKG/venv/bin/python3" -m pip install --no-cache-dir "$WHEEL"

cat > "$STAGE/usr/bin/$PKG" <<EOF
#!/bin/sh
exec /opt/$PKG/venv/bin/audio-whisper "\$@"
EOF
chmod 0755 "$STAGE/usr/bin/$PKG"
install -m 0644 packaging/linux/audio-whisper.desktop \
  "$STAGE/usr/share/applications/audio-whisper.desktop"

if [ "$WITH_MODELS" = "1" ]; then
  MODELS_STAGE="$STAGE/usr/share/audio-whisper/models"
  mkdir -p "$MODELS_STAGE"
  AUDIO_WHISPER_MODELS="$MODELS_STAGE" \
    "$STAGE/opt/$PKG/venv/bin/python3" -m audio_whisper.models install \
      "${MODEL_LIST%%,*}"
  # Record licences next to the weights for redistribution compliance.
  "$STAGE/opt/$PKG/venv/bin/python3" - <<'PY' > "$MODELS_STAGE/LICENSES.txt"
from audio_whisper import models
for spec in models.list_models():
    print(f"{spec.name}: {spec.repo_id} — {spec.license}")
PY
fi

SIZE="$(du -sk "$STAGE" | cut -f1)"
cat > "$STAGE/DEBIAN/control" <<EOF
Package: $PKG
Version: $VERSION
Section: sound
Priority: optional
Architecture: $ARCH
Installed-Size: $SIZE
Depends: python3 (>=3.10), python3-venv, pulseaudio-utils, libportaudio2, libgl1, libegl1, libxkbcommon-x11-0, libdbus-1-3, libfontconfig1
Maintainer: audio-whisper contributors
Description: Offline-capable Vietnamese system-audio transcription
 Listen to PulseAudio/PipeWire monitor sources or WASAPI loopback, transcribe
 with faster-whisper (Vietnamese by default), fuzzy-match keywords and raise
 desktop/bell alerts.  Optional bundled models make it fully offline.
EOF

fakeroot dpkg-deb --build "$STAGE" "$BUILD/${PKG}_${VERSION}_${ARCH}.deb"
echo "Built $BUILD/${PKG}_${VERSION}_${ARCH}.deb"
