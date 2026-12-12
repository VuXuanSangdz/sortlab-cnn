#!/usr/bin/env bash
set -euo pipefail

# Exercise the deployed graphs before publishing them, with two TrashNet photographs.
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
npm install --prefix "$tmp" --no-save --no-audit --no-fund --loglevel=error @napi-rs/canvas@0.1.80 @sparticuz/chromium@133.0.0 puppeteer-core@24.2.1
cdn=https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.22.0
curl -fsSL --retry 3 "$cdn/ort.wasm.min.mjs" -o "$tmp/ort.mjs"
images=https://raw.githubusercontent.com/Ebuka24Stephen/trashnet-dataset/75e4f69eb6533f9a5e4dafb0461eb5bcd7c3a0f5
for material in metal plastic; do
  curl -fsSL --retry 3 "$images/$material/${material}1.jpg" -o "$tmp/$material.jpg"
done
NODE_PATH="$tmp/node_modules" node tests/check-detection.cjs "$tmp"
NODE_PATH="$tmp/node_modules" node tests/check-mobile-preview.cjs "$tmp"
