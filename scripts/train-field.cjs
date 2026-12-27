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


  const classifier=await graph("mobilenet-field-v2.onnx");
  const {materialTensor,cnnInputs}=vm.runInNewContext(fs.readFileSync('site/vision.js','utf8')+'\n;({materialTensor,cnnInputs})',{ort,Float32Array});
  const c=createCanvas(224,224).getContext("2d");
  const dir=process.argv[3];
  const entries=require("../models/field-sources.json");
  const data=[];
  for(const {split,source,file,label,sha256,box:[left,top,right,bottom]} of entries){
    const bytes=fs.readFileSync(path.join(dir,file));
    assert.equal(require("node:crypto").createHash("sha256").update(bytes).digest("hex"),sha256,file);
    const image=await loadImage(bytes);
    const crop=materialTensor(c,image,{left,top,right,bottom});
    const result=await classifier.run(cnnInputs(classifier,crop));
    const raw=result.sortlab_features.data;
    const norm=Math.hypot(...raw);
    assert.ok(norm>0);
    data.push({source,split,label,values:Array.from(result.output_0.data),
      feature:Array.from(raw,x=>+(x/norm).toFixed(7))});
  }
  await classifier.release();
  const logScale=.12;
  const weights=fit(data,logScale);
  fs.writeFileSync(process.argv[4], JSON.stringify({logScale,weights})+"\n",{flag:"wx"});
}

function fit(rows,scale) {
  const train=rows.filter(x=>x.split==="train");
  const val=rows.filter(x=>x.split==="val");
  const counts=Array(7).fill(0);
  for (const b of train) counts[b.label]++;
  const softmax = z=>{const peak=Math.max(...z);const ex=z.map(v=>Math.exp(v-peak));const sum=ex.reduce((a,b)=>a+b);return ex.map(x=>x/sum)};
  const predict=(b,w,scale)=>softmax(b.values.map((p,c)=>{
   let dot=0;
   for(let i=0,k=c*1280;i<1280;i++)dot+=b.feature[i]*w[k+i];
   return scale*Math.log(Math.max(p,1e-6))+Math.max(-10, Math.min(10,dot));
  }));
  const weights=new Float64Array(8960);
  for(let epoch=1;epoch<=96;epoch++){
    const g=new Float64Array(8960);
    for (const b of train){
      const sc=predict(b,weights,scale);
      for(let c=0;c<7;c++){
        const coeff=(sc[c]-Number(c===b.label))/(7*counts[b.label]);
        for(let i=0,k=c*1280;i<1280;i++)g[k+i]+=coeff*b.feature[i];
      }
    }
    for(let i=0;i<8960;i++)weights[i]-=(12/(1+epoch/45))*(g[i]+.0007*weights[i]);
    if(epoch===96){
      const correct=Array(7).fill(0);
      let loss=0;
      for(const b of val){
        const p=predict(b,weights,scale);
        loss-=Math.log(p[b.label])/val.length;
        correct[b.label]+=Number(p.indexOf(Math.max(...p))===b.label);
      }
      console.log({train:train.length,val:val.length,correct,loss});
    }
  }
  return Array.from(weights,x=>+x.toFixed(5));
}
main().catch(error=>{console.error(error);process.exitCode=1;});
