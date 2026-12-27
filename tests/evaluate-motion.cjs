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



  const {measure}=require("./evaluate-field.cjs");
  const files=JSON.parse(fs.readFileSync(process.argv[3])).filter((s,i)=>i%10===0);
  const version=Number(process.argv[4]);
  const root=process.argv[5];
  const detector=await graph(version===2?"localizer.onnx":"v3-localizer.onnx");
  const classifier=await graph("mobilenet-field-v"+version+".onnx");
  const code=["vision","tracking"].map(k=>fs.readFileSync(path.join(root,k+".js"),"utf8")).join("\n");
  const v=vm.runInNewContext(code+"\n;({detectObjects,MotionTracker})",{
    ort,Float32Array,document:{createElement:()=>createCanvas(1,1)}});
  const c=createCanvas(192,192).getContext("2d"),m=createCanvas(224,224).getContext("2d");
  const rows=[];
  for(const p of files){
    const im=await loadImage(path.join(tmp,p.group?"taco-extra":"taco-test",p.id+".jpg"));
    const w=im.width,h=im.height;
    const frame=createCanvas(w,h),tracker=new v.MotionTracker();
    const ctx=frame.getContext("2d");
    for(let i=0;i<6;i++){
      const x=(i-2.5)*.009-.03,y=((i%3)-1)*.012-.03,z=1.06;
      ctx.drawImage(im,x*w,y*h,w*z,h*z);
      const truth=p.truth.map(([l,t,r,b,k])=>[Math.max(0,l*z+x),Math.max(0,t*z+y),
        Math.min(1,r*z+x),Math.min(1,b*z+y),k]).filter(a=>a[0]<a[2]&&a[1]<a[3]);
      const start=Date.now();
      tracker.capture(frame);
      const samples=await v.detectObjects({detector,classifier},frame,c,m,()=>true,null,false,
        tracker.confirmedPositions?.() || []);
      const visible=tracker.commit(samples,true);
      const elapsed=Date.now()-start;
      const predictions=visible.map(a=>[a.left,a.top,a.right,a.bottom,a.index,a.score,!!a.unresolved]);
      rows.push({id:p.id,frame:i,n:truth.length,elapsed,held:samples.length-visible.length,...measure(truth,predictions)});
    }
  }
  fs.writeFileSync(process.argv[6],JSON.stringify(rows)+"\n",{flag:"wx"});
  console.log(version,rows.length,Object.fromEntries(Object.keys(rows[0]).slice(2).map(k=>[k,rows.reduce((s,r)=>s+r[k],0)])));
  await detector.release(); await classifier.release();
}
main().catch(e=>{console.error(e);process.exitCode=1});
