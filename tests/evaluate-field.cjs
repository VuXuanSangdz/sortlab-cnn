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

  const sets=[[3,9,20,27,28,33,43,44,45,46,62,63,68,90,706,709,784,797,805,850,852,874,875,924,1008,1081,1103,1110,1143,1160,1193,1197,1199,1200,1307,1336,1338,1497],[5,12,15,23,35,41,67,75,84,88,89,98,99,104,112,139,687,693,703,710,715,737,758,783,803,815,838,839,864,866,887,964,1022,1029,1046,1057,1064,1069,1084,1101,1113,1120,1121,1122,1140,1147,1159,1222,1234,1240,1246,1248,1253,1328,1335,1340,1366,1372,1373,1388,1397,1408,1494]];
  const sources = new Set(fs.readFileSync("models/field-v2-sources.csv","utf8").trim().split(/\r?\n/).slice(1).map(line=>line.split(",")[0]));
  const taco=JSON.parse(fs.readFileSync(process.argv[3]));
  const labels=[[10,12],[6,23,26],[25],[],[20,30,31,32,33,34],[4,5],[21,22,24,27,29]];
  const scenes=[];
  for(const [group,ids] of sets.entries()){
    for(const id of ids){
      assert.ok(!sources.has(String(id)));
      const {width:w,height:h}=taco.images.find(x=>x.id===id);
      const truth=[];
      for(const {category_id:k,bbox:[x,y,W,H]} of taco.annotations.filter(a=>a.image_id===id)){
        const label=labels.findIndex(l=>l.includes(k));
        if(label>=0 && W*H/(w*h)>(group ? .005 : .01))truth.push([x/w,y/h,(x+W)/w,(y+H)/h,label]);
      }
      scenes.push({id,truth,group});
    }
  }
  assert.equal(scenes.reduce((s,a)=>s+a.truth.length,0),256);
  const detector=await graph("v3-localizer.onnx");
  const classifier=await graph("mobilenet-field-v3.onnx");
  const src=fs.readFileSync("site/vision.js","utf8");
  const vision=vm.runInNewContext(src+"\n;({detectObjects})",{ort,Float32Array});
  const det=createCanvas(192,192).getContext("2d"), mat=createCanvas(224,224).getContext("2d");
  const out=[];
  for(const [i,{id,truth,group}] of scenes.entries()){
    if(i%Number(process.env.PARTS||1)!==Number(process.env.PART||0))continue;
    const img=await loadImage(path.join(process.argv[4+group],id+".jpg"));
    const scene=createCanvas(img.width,img.height);
    scene.getContext("2d").drawImage(img,0,0);
    for(const detailed of [false,true]){
      const obs=await vision.detectObjects({detector,classifier},scene,det,mat,()=>true,null,detailed);
      const predictions=obs.map(a=>[a.left,a.top,a.right,a.bottom,a.index,a.score,a.unresolved]);
      out.push({id,truth,group,detailed,predictions,...measure(truth,predictions)});
    }
  }
  fs.writeFileSync(process.argv[6],JSON.stringify(out),{flag:"wx"});
  await detector.release();await classifier.release();
}

function measure(truth,predictions){
  const area=([l,t,r,b])=>(r-l)*(b-t);
  const pairs=[];
  for(const a of truth)for(const b of predictions){
    const w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]));
    const h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
    const iou=w*h/(area(a)+area(b)-w*h);
    if(iou>=.5)pairs.push({a,b,iou});
  }
  const used=new Set();
  const close=truth.filter(a=>truth.some(b=>b!==a &&
    Math.min(a[2],b[2])-Math.max(a[0],b[0])>=-.025 &&
    Math.min(a[3],b[3])-Math.max(a[1],b[1])>=-.025));
  let found=0,correct=0,nearFound=0,nearCorrect=0,abstain=0,namedCorrect=0;
  for(const {a,b} of pairs.sort((a,b)=>b.iou-a.iou)){
    if(used.has(a)||used.has(b))continue;
    found++;
    correct+=Number(a[4]===b[4]);
    if(close.includes(a)){
      nearFound++;
      nearCorrect+=Number(a[4]===b[4]);
    }
    if(b[6])abstain++;
    else namedCorrect+=Number(a[4]===b[4]);
    used.add(a);used.add(b);
  }
  return {found,correct,wrong:found-correct,unmatched:predictions.length-found,
    close:close.length,nearFound,nearCorrect,abstain,namedCorrect,namedWrong:found-abstain-namedCorrect};
}
if(require.main===module)main().catch(error=>{console.error(error);process.exitCode=1;});
module.exports={measure};
