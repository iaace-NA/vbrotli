#!/usr/bin/env bash
# Downloads and unpacks the Silesia corpus into tests/vectors/silesia (gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/tests/vectors/silesia"
URL="https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip"
SHA256="0626e25f45c0ffb5dc801f13b7c82a3b75743ba07e3a71835a41e3d9f63c77af"
if [ -f "$DEST/dickens" ] && [ "$(ls "$DEST" | wc -l)" -ge 12 ]; then
  echo "Silesia already present in $DEST"; exit 0
fi
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
curl -fsSL --max-time 900 -o "$TMP/silesia.zip" "$URL"
echo "$SHA256  $TMP/silesia.zip" | sha256sum -c -
mkdir -p "$DEST"
unzip -oq "$TMP/silesia.zip" -d "$DEST"
echo "Unpacked $(ls "$DEST" | wc -l) files into $DEST"
