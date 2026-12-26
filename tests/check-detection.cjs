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
      "\n" + fs.readFileSync("site/tracking.js", "utf8") +
      "\n;({detectObjects, materials, selectBoxes, associateObjects, stabilize, recoveryBoxes, decodeBoxes, spansNeighbors, verifiedCandidate})",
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
    assert.equal(objects.length, 2, "Weak subregions must not duplicate a detected object");
    for (const obj of objects) {
      assert.equal(obj.values.length, 7);
      assert.ok(obj.feature.length >= 16 && obj.feature.length <= 8192);
      assert.ok(Math.abs(obj.feature.reduce((n, v) => n + v*v, 0) - 1) < 0.001);
      assert.ok(obj.left >= 0 && obj.right <= 1 && obj.top >= 0 && obj.bottom <= 1);
    }
    console.log("Multiple objects, seven scores and frame coordinates verified.");
    const center = { x: 0.5, y: 0.5 };
    assert.equal(vision.selectBoxes([], center, scene).length, 0);
    const side = { left: 0, right: 0.2, top: 0, bottom: 0.2 };
    const middle = { left: 0.3, right: 0.7, top: 0.4, bottom: 0.6 };
    assert.equal(vision.selectBoxes([side, middle], center, scene)[0], middle);
    assert.equal(vision.selectBoxes([side, middle], { x: 0.22, y: 0.1 }, scene)[0], side);
    let calls = 0;
    const counted = {
      inputNames: classifier.inputNames, outputNames: classifier.outputNames,
      run(input) {
        calls++;
        return classifier.run(input);
      }
    };
    for (const x of [0.25, 0.75]) {
      const selected = await vision.detectObjects({ detector, classifier: counted }, scene,
        createCanvas(1, 1).getContext("2d"), createCanvas(224, 224).getContext("2d"), () => true,
        { x, y: 0.5 });
      assert.equal(selected.length, 1);
      assert.ok(Math.abs((selected[0].left + selected[0].right) / 2 - x) < 0.15);
    }
    assert.equal(calls, 2, "Only the chosen region should be classified on each single-object pass");
    console.log("Single-object selection and one CNN classification per frame verified.");

    // When two boxes overlap and their detection order reverses, preserve
    // each visual identity instead of averaging scores across different objects.
    const left = { left: 0.1, top: 0.2, right: 0.6, bottom: 0.8, area: 0.3, feature: [1, 0],
      values: [0.76, 0.24], index: 0, score: 0.76, reliable: true };
    const right = { ...left, left: 0.27, right: 0.77, feature: [0, 1], values: [0.1, 0.9], index: 1, score: 0.9 };
    const newLeft = { ...left, left: 0.22, right: 0.72, values: [0.47, 0.53], index: 1, score: 0.53 };
    const newRight = { ...right, left: 0.18, right: 0.68 };
    const matches = vision.associateObjects([newRight, newLeft], [left, right]);
    assert.equal(matches.get(newRight), right);
    assert.equal(matches.get(newLeft), left);
    assert.equal(vision.stabilize(newLeft, left).index, 0);
    const foundAgain = vision.stabilize(newLeft, { ...left, lost: true });
    assert.equal(foundAgain.index, left.index);
    assert.equal(foundAgain.left, newLeft.left);
    assert.equal(foundAgain.right, newLeft.right);
    assert.equal(vision.associateObjects([newLeft, { ...newLeft }], [left]).size, 1);
    assert.equal(vision.recoveryBoxes([left], []).length, 1);
    assert.equal(vision.recoveryBoxes([{ ...left, recoveries: 2 }], []).length, 0);
    assert.equal(vision.recoveryBoxes([{ ...left, reliable: false }], []).length, 0);
    const geometry = { x: 0, y: 0, w: 100, h: 100 };
    const own = vision.decodeBoxes({dims:[1,11,1],data:new Float32Array(
      [35,45,22,35,0,0,0,0,0,0.93,0])},geometry);
    assert.equal(own[0].detectedLabel,5);
    assert.equal(own[0].group,3);
    const proposal = { dims: [1, 9, 3], data: new Float32Array([
      38, 51, 39, 50, 50, 50, 46, 46, 46, 55, 55, 55,
      0.87, 0, 0, 0, 0.85, 0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ]) };
    assert.equal(vision.decodeBoxes(proposal, geometry, 0.08).length, 2,
      "Keep neighboring materials while suppressing a second label at the same center");
    const merged = { left: 0.05, right: 0.85, top: 0.15, bottom: 0.85, area: 0.56 };
    assert.equal(vision.spansNeighbors(merged, [left, right]), true);
    assert.equal(vision.spansNeighbors(merged, [left]), false);
    const borderline = { ...right, reliable: false, tentative: true, group: 0 };
    assert.equal(vision.verifiedCandidate([left, borderline], [], borderline, right.feature, 4), false);
    assert.equal(vision.verifiedCandidate([left, borderline], [], borderline, right.feature, 1), true);
    assert.equal(vision.verifiedCandidate([left, right], [], borderline, right.feature, 4), true);
    const misleading = { ...left, index: 1, score: 0.99, values: [0.01, 0.99] };
    let stable = left;
    for (let frame = 0; frame < 3; frame++) {
      stable = vision.stabilize(misleading, stable, true);
      assert.equal(stable.index, left.index);
    }
    stable = vision.stabilize(misleading, stable, false);
    assert.equal(stable.index, 1, "Repeated clean evidence can correct the original label");
    console.log("Overlap, label stability and bounded recovery verified.");
  } finally {
    await classifier.release();
    await detector.release();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
