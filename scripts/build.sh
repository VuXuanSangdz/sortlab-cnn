#!/usr/bin/env bash
set -euo pipefail

cdn=https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.22.0
model=https://huggingface.co/sengtha/iany-waste-v1/resolve/dc47cfd41e0d50e86f866ea01cd02eca0f03115e/model.onnx
digest=67821bc4aa7e65f57d0e6db405dcc28ef7994370ef934284c227ce5095ffc4ca
mkdir -p dist/assets
rm -f dist/assets/mobilenet-cnn.onnx dist/assets/foreground-160.onnx dist/assets/detector.onnx dist/assets/material-features-v1.onnx dist/detector.js dist/learning.js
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
model_tools=$(mktemp -d)
trap 'rm -rf -- "$model_tools"' EXIT
archive="$model_tools/localizer.tar.gz"
localizer=https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/151_object_detection_mobile_object_localizer/resources.tar.gz
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 180 "$localizer" -o "$archive"
printf '%s  %s\n' '4f2c91baab9066fd66902186ea428685a3b6394422143d90af78540b6f1b291f' "$archive" | sha256sum --check
tar -xOzf "$archive" saved_model/model_float32.onnx > dist/assets/localizer.onnx
printf '%s  dist/assets/localizer.onnx\n' '4f6f761beb78e4c2aac0033e4792564cf4d2e00cd8c866878c74ee236b51c837' | sha256sum --check
curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 --max-time 90 \
  https://raw.githubusercontent.com/PINTO0309/PINTO_model_zoo/9b0752229962d3ad2d8c497cdb951419654f0503/151_object_detection_mobile_object_localizer/LICENSE -o dist/assets/localizer-license.txt
npm install --prefix "$model_tools" --no-save --no-audit --no-fund --loglevel=error onnx-proto@8.0.1
NODE_PATH="$model_tools/node_modules" node scripts/expose-features.cjs dist/assets/model.onnx dist/assets/mobilenet-field-v3.onnx dist/assets/localizer.onnx
NODE_PATH="$model_tools/node_modules" node scripts/localizer-v3.cjs dist/assets/localizer.onnx dist/assets/v3-localizer.onnx
rm -f dist/assets/model.onnx
bash scripts/check-detection.sh
