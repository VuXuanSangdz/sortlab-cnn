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
  const detector = await graph("foreground-160.onnx");
  const classifier = await graph("mobilenet-cnn.onnx");
  try {
    const vision = vm.runInNewContext(fs.readFileSync("site/vision.js", "utf8") +
      "\n" + fs.readFileSync("site/tracking.js", "utf8") +
      "\n;({detectObjects, materials, selectBoxes, cnnInputs, regionsFromMask, materialTensor})",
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
      const crop = vision.materialTensor(createCanvas(224,224).getContext("2d"), scene, obj);
      const output = await classifier.run(vision.cnnInputs(classifier, crop));
      const head = require("../site/head.js");
      const w = Array.from({length:8960}, (_,i)=>Math.sin(i*0.027)*0.1);
      const adapted = await classifier.run(vision.cnnInputs(classifier, crop, w));
      const raw = output.sortlab_features.data;
      const norm = Math.hypot(...raw);
      const feat = Array.from(raw, x=>x/norm);
      const expected = head.predict(output[classifier.outputNames[0]].data, feat, w);
      assert.ok(expected.every((p,i)=>Math.abs(p-adapted.sortlab_prob.data[i])<1e-5));
      assert.deepEqual(Array.from(obj.values), Array.from(output[classifier.outputNames[0]].data));
      assert.equal(obj.score, Math.max(...obj.values));
      assert.equal(obj.index, obj.values.indexOf(obj.score));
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

    const mask = { dims: [1,1,160,160], data: new Float32Array(160 * 160) };
    mask.data.fill(0.49);
    assert.equal(vision.regionsFromMask(mask).length, 0);
    for (let y = 0; y < 32; y++) {
      mask.data.fill(0.91, y*160, y*160+16);
      mask.data.fill(0.84, y*160+17, y*160+35);
    }
    mask.data[159] = 1;
    assert.equal(vision.regionsFromMask(mask).length, 2, "Keep separate components, suppress isolated pixels");
    mask.data.fill(0);
    for (let y=20; y<75; y++) mask.data.fill(1,y*160+15,y*160+70);
    for (let y=65; y<120; y++) mask.data.fill(1,y*160+60,y*160+115);
    assert.equal(vision.regionsFromMask(mask).length,2,"Separate two lobes joined by a narrow bridge");
    assert.throws(() => vision.regionsFromMask({dims:[1,7],data:[]}));
  } finally {
    await classifier.release();
    await detector.release();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
