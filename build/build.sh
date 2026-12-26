#!/bin/sh
# Rebuilds text_model_h32.onnx from pinned public sources and checks it against the release.
# Usage: build/build.sh [WORKDIR]   (needs python3.9 with build/requirements.txt, ~4 GB free)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${1:-work}
mkdir -p "$WORK"
SRC="$WORK/text_model.onnx"
URL="https://huggingface.co/onnx-community/siglip2-base-patch32-256-ONNX/resolve/7efccb86b5b6601bfe9e14326e1c11b40b68d44c/onnx/text_model.onnx"
[ -f "$SRC" ] || curl -fL -o "$SRC" "$URL"
echo "e8950ceb970ea302be3559055df99af8a1c5e1bf5a25e34d4ed0069340a3c8aa  $SRC" | shasum -a 256 -c -
python3 "$HERE/quant_text_layers.py" "$SRC" "$WORK/text_q4_layers.onnx"
python3 "$HERE/quant_word_table.py" "$WORK/text_q4_layers.onnx" "$WORK/text_model_h32.onnx" 4096
echo "0fd6fbccb4dc8c1984555c6cad93b24b7884e89fee244989248bc08e5a1a69c3  $WORK/text_model_h32.onnx" | shasum -a 256 -c -
