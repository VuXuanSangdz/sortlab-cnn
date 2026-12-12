"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");
const { createCanvas, loadImage } = require("@napi-rs/canvas");

async function main() {
  const tmp = process.argv[2];
  const ort = await import(pathToFileURL(path.join(tmp, "ort.mjs")).href);
  const assets = path.resolve("dist/assets");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { mjs: pathToFileURL(path.join(assets, "ort-wasm-simd-threaded.mjs")).href };
  ort.env.wasm.wasmBinary = fs.readFileSync(path.join(assets, "ort-wasm-simd-threaded.wasm"));
  const graph = name => ort.InferenceSession.create(fs.readFileSync(path.join(assets, name)), { executionProviders: ["wasm"] });
  const detector = await graph("detector.onnx");
  const classifier = await graph("material-features-v1.onnx");
  try {
    const vision = vm.runInNewContext(fs.readFileSync("site/vision.js", "utf8") +
      "\n;({detectObjects, materials})",
      { ort, Float32Array });
    assert.equal(new Set(vision.materials.map(material => material.color)).size, 7);
    const scene = createCanvas(1024, 384);
    const ctx = scene.getContext("2d");
    const metal = await loadImage(path.join(tmp, "metal.jpg"));
    const plastic = await loadImage(path.join(tmp, "plastic.jpg"));
    ctx.drawImage(metal, 0, 0, 512, 384);
    ctx.drawImage(plastic, 512, 0, 512, 384);
    const objects = await vision.detectObjects({ detector, classifier }, scene,
      createCanvas(1, 1).getContext("2d"), createCanvas(224, 224).getContext("2d"), () => true);
    console.log("Two-photo scene:", objects.map(obj => ({
      material: vision.materials[obj.index].name, percent: Math.round(100 * obj.score),
      centerX: ((obj.left + obj.right) / 2).toFixed(2)
    })));
    assert.ok(objects.some(obj => (obj.left + obj.right) / 2 < 0.5), "left-hand object");
    assert.ok(objects.some(obj => (obj.left + obj.right) / 2 > 0.5), "right-hand object");
    for (const obj of objects) {
      assert.equal(obj.values.length, 7);
      assert.ok(obj.feature.length >= 16 && obj.feature.length <= 8192);
      assert.ok(Math.abs(obj.feature.reduce((n, v) => n + v*v, 0) - 1) < 0.001);
      assert.ok(obj.left >= 0 && obj.right <= 1 && obj.top >= 0 && obj.bottom <= 1);
    }
    console.log("Multiple objects, seven scores and frame coordinates verified.");
  } finally {
    await classifier.release();
    await detector.release();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
