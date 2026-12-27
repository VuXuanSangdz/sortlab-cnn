#!/usr/bin/env bash
set -euo pipefail

cdn=https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.22.0
model=https://huggingface.co/sengtha/iany-waste-v1/resolve/dc47cfd41e0d50e86f866ea01cd02eca0f03115e/model.onnx
digest=67821bc4aa7e65f57d0e6db405dcc28ef7994370ef934284c227ce5095ffc4ca
mkdir -p dist/assets
rm -f dist/assets/detector.onnx dist/assets/material-features-v1.onnx dist/detector.js dist/learning.js
cp site/index.html site/style.css site/app.js site/vision.js site/tracking.js site/viewer.js dist/
cp site/studio.html site/studio.css site/studio.js site/cloud.js site/head.js dist/
cp site/phuong-phap.html site/colab.js dist/
for asset in ort.wasm.min.js ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$cdn/$asset" -o "dist/assets/$asset"
done
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 \
  https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/LICENSE -o dist/assets/onnxruntime-license.txt
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$model" -o dist/assets/model.onnx
printf '%s  dist/assets/model.onnx\n' "$digest" | sha256sum --check
foreground=https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$foreground" -o dist/assets/foreground.onnx
printf '%s  dist/assets/foreground.onnx\n' '309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8' | sha256sum --check
model_tools=$(mktemp -d)
trap 'rm -rf -- "$model_tools"' EXIT
npm install --prefix "$model_tools" --no-save --no-audit --no-fund --loglevel=error onnx-proto@8.0.1
NODE_PATH="$model_tools/node_modules" node scripts/expose-features.cjs dist/assets/model.onnx dist/assets/mobilenet-cnn.onnx dist/assets/foreground.onnx dist/assets/foreground-160.onnx
rm -f dist/assets/model.onnx dist/assets/foreground.onnx
bash scripts/check-detection.sh
