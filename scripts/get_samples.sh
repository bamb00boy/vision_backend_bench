#!/usr/bin/env bash
# The test video is downloaded into samples/, which is ignored by git: videos are never committed.
#
#   ./scripts/get_samples.sh
#
# samples/clip_1080p.mp4 is "Crowds of people cross a street junction" from Mixkit,
# https://mixkit.co/free-stock-video/crowds-of-people-cross-a-street-junction-4401/
# used under the Mixkit Stock Video Free License (https://mixkit.co/license/#videoFree), by which
# downloading, copying and distributing it are allowed without attribution. It is 1920x1080,
# 30 fps, H.264, 594 frames (19.8 s): more frames than that are timed when vbb is run with --loop.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILE="$ROOT/samples/clip_1080p.mp4"
URL=https://assets.mixkit.co/videos/4401/4401-1080.mp4
SHA256=b2afbc1c08ad7c93df5559b95072dbcd88d7ac0e20c93d9284244afc96392352

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi |
    cut -d' ' -f1
}

if [ -f "$FILE" ] && [ "$(sha256_of "$FILE")" = "$SHA256" ]; then
  echo "samples/clip_1080p.mp4 is already here"
  exit 0
fi

CURL=curl
if [ -x /usr/bin/curl ]; then CURL=/usr/bin/curl; fi
mkdir -p "$(dirname "$FILE")"
echo "==> downloading $URL"
"$CURL" --fail --location --retry 3 --silent --show-error --output "$FILE.part" "$URL"
actual="$(sha256_of "$FILE.part")"
if [ "$actual" != "$SHA256" ]; then
  rm -f "$FILE.part"
  echo "get_samples: checksum mismatch for $URL: $SHA256 was expected, $actual was found" >&2
  exit 1
fi
mv "$FILE.part" "$FILE"
echo "==> samples/clip_1080p.mp4 ($(du -h "$FILE" | cut -f1))"
