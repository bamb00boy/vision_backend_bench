#!/usr/bin/env bash
# The detection model is downloaded into models/, which is ignored by git: weights are never
# committed.
#
#   ./scripts/get_models.sh
#
# models/yolox_nano.onnx is YOLOX-Nano (416x416 input, the 80 COCO classes), as it was exported to
# ONNX by the YOLOX project for its 0.1.1rc0 release (https://github.com/Megvii-BaseDetection/YOLOX,
# Apache License 2.0). The box decoding and NMS aren't part of it: its output is the raw
# [1, 3549, 85] prediction, which is decoded by vbb itself.
#
# No checksum is published with the file, so the SHA-256 below was recorded when it was first
# downloaded from the release (its size, 3,659,407 bytes, was checked against the release's).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILE="$ROOT/models/yolox_nano.onnx"
URL=https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
SHA256=c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi |
    cut -d' ' -f1
}

if [ -f "$FILE" ] && [ "$(sha256_of "$FILE")" = "$SHA256" ]; then
  echo "models/yolox_nano.onnx is already here"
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
  echo "get_models: checksum mismatch for $URL: $SHA256 was expected, $actual was found" >&2
  exit 1
fi
mv "$FILE.part" "$FILE"
echo "==> models/yolox_nano.onnx ($(du -h "$FILE" | cut -f1))"
