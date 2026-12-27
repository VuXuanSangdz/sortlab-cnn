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
  const detector = await graph("localizer.onnx");
  const classifier = await graph("mobilenet-field-v2.onnx");
  try {
    const vision = vm.runInNewContext(fs.readFileSync("site/vision.js", "utf8") +
      "\n" + fs.readFileSync("site/tracking.js", "utf8") +
      "\n;({detectObjects, materials, selectBoxes, cnnInputs, combineViews, remap, decodeProposals, materialTensor, boxIoU, keepRegion})",
      { ort, Float32Array });
    assert.equal(new Set(vision.materials.map(material => material.color)).size, 7);
    assert.throws(()=>vision.keepRegion(NaN));
    assert.throws(()=>vision.keepRegion(undefined));
    assert.equal(vision.keepRegion(0,.99,1),false);
    assert.equal(vision.keepRegion(1,.5,.7),true);
    assert.equal(vision.keepRegion(.5,.25,.25),false);
    assert.equal(vision.keepRegion(.8,.25,.6),true);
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
      const q = require("../models/field-v2.json").quality;
      const expectedQuality = 1/(1+Math.exp(-feat.reduce((s,x,i)=>s+x*q[i],q[1280])));
      assert.ok(Math.abs(obj.quality-expectedQuality)<1e-5);
      assert.equal(obj.quality,output.field_quality.data[0]);
      const expected = head.predict(output[classifier.outputNames[0]].data, feat, w);
      assert.ok(expected.every((p,i)=>Math.abs(p-adapted.sortlab_prob.data[i])<1e-5));
      assert.deepEqual(Array.from(obj.values), Array.from(output.field_prob.data));
      const field=require("../server/train.cjs").fieldScores(output[classifier.outputNames[0]].data,feat);
      assert.ok(field.every((p,i)=>Math.abs(p-obj.values[i])<1e-5));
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
      assert.equal(selected[0].quality,null);
      assert.ok(Math.abs((selected[0].left + selected[0].right) / 2 - x) < 0.15);
    }
    assert.equal(calls, 2, "Only the chosen region should be classified on each single-object pass");
    console.log("Single-object selection and one CNN classification per frame verified.");

    const box=(left,right,confidence,view=0)=>({left,top:.1,right,bottom:.8,
      area:(right-left)*.7,confidence,view});
    const pair=vision.combineViews([box(.08,.92,.91),box(.08,.51,.58),
      box(.46,.92,.41),box(.47,.91,.45,1)]);
    assert.equal(pair.length,2,"Remove parent and fuse duplicates, preserve overlap");
    assert.ok(pair.every(b=>b.area<.36));
    assert.equal(vision.combineViews([box(.1,.6,.8),box(.15,.44,.29)]).length,1);
    assert.equal(vision.combineViews([box(.1,.2,.14)]).length,0);
    assert.equal(vision.remap(box(0,.5,.8),[.35,0,.65,.65],2),null,
      "Ignore fragments at artificial tile boundaries");
    assert.ok(vision.remap(box(0,.5,.8),[0,0,1,1],0));
    assert.throws(()=>vision.decodeProposals(detector,{},0));
    const joined=createCanvas(640,480), ctx2=joined.getContext("2d");
    const cropContext=createCanvas(224,224).getContext("2d");
    const ctx3=createCanvas(192,192).getContext("2d");
    const scan=(detailed=false)=>vision.detectObjects({detector,classifier},joined,ctx3,cropContext,()=>true,null,detailed);
    for (const gap of [10,0,-50]) {
      ctx2.fillStyle="#aaa";
      ctx2.fillRect(0,0,640,480);
      const x=96-gap/2,y=320+gap/2;
      ctx2.drawImage(metal,0,0,330,296,x,134,224,182);
      ctx2.drawImage(plastic,76,74,382,237,y,164,224,182);
      const truth=[[x,134],[y,164]].map(([l,t])=>({left:l/640,right:(l+224)/640,
        top:t/480,bottom:(t+182)/480,area:224*182/(640*480)}));
      for (const detailed of [false,true]){
        const found=await scan(detailed);
        assert.equal(found.length,2,JSON.stringify({gap,detailed,found}));
        found.forEach((b,i)=>{
          assert.ok(vision.boxIoU(b,truth[i])>=.5);
          assert.equal(b.detailed,detailed);
          assert.ok(b.locationScore>0 && b.locationScore<=1);
        });
      }
    }
    let slices=0;
    const interrupted={inputNames:detector.inputNames,outputNames:detector.outputNames,
      run(input){slices++;return detector.run(input);}};
    const stale=await vision.detectObjects({detector:interrupted,classifier},joined,ctx3,cropContext,()=>slices<2,null,true);
    assert.equal(stale.length,0);
    assert.equal(slices,2,"Stop scanning tiles on a stale frame");
    console.log("Nearby, touching and partially overlapping crops, deduplication and cancellation verified.");
  } finally {
    await classifier.release();
    await detector.release();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
