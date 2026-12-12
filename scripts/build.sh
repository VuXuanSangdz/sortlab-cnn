#!/usr/bin/env bash
set -euo pipefail

cdn=https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.22.0
model=https://huggingface.co/sengtha/iany-waste-v1/resolve/dc47cfd41e0d50e86f866ea01cd02eca0f03115e/model.onnx
digest=67821bc4aa7e65f57d0e6db405dcc28ef7994370ef934284c227ce5095ffc4ca
mkdir -p dist/assets
cp site/index.html site/style.css site/app.js dist/
for asset in ort.wasm.min.js ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$cdn/$asset" -o "dist/assets/$asset"
done
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 \
  https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/LICENSE -o dist/assets/onnxruntime-license.txt
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$model" -o dist/assets/model.onnx
printf '%s  dist/assets/model.onnx\n' "$digest" | sha256sum --check
