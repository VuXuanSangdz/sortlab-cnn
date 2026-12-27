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



  const classifier=await graph(process.argv[6]||"mobilenet-field-v3.onnx");
  const {materialTensor,cnnInputs}=vm.runInNewContext(fs.readFileSync("site/vision.js","utf8")+
    "\n;({materialTensor,cnnInputs})",{ort,Float32Array});
  const taco=JSON.parse(fs.readFileSync(process.argv[4]));
  const groups=[[10,11,12],[6,23,26,9],[25],[1,51,53,59],[13,14,15,16,17,18,19,20,30,31,32,33,34,56],
    [4,5],[7,21,22,24,27,29,36,37,38,39,40,41,42,43,44,45,46,47,48,49,54,55,57]];
  const entries=fs.readFileSync("models/field-v2-sources.csv","utf8").trim().split(/\r?\n/).slice(1)
    .map(line=>line.split(",")).filter(([source,,split])=>split==="train" && /^\d+$/.test(source));
  const dir=process.argv[5];
  fs.mkdirSync(dir,{recursive:true});
  const c=createCanvas(224,224).getContext("2d");
  const make=()=>createCanvas(224,224).getContext("2d");
  const target=make();
  const scenes=[make(),make(),make(),make(),make(),make(),make()];
  const seen=new Set();
  for(const [source,file,,sha] of entries){
    const photo=fs.readFileSync(path.join(process.argv[3],file));
    assert.equal(require('node:crypto').createHash('sha256').update(photo).digest('hex'),sha);
    const {id,width:w,height:h}=taco.images.find(im=>im.id===Number(source));
    const boxes=taco.annotations.filter(a=>a.image_id===id).map(({category_id:k,bbox:[x,y,W,H],area})=>({
      x:x/w,y:y/h,w:W/w,h:H/h,label:groups.findIndex(l=>l.includes(k)),
      big:W*H>=.0025*w*h && Math.min(W/w,H/h)>=.026 && area/(W*H)>.16
    })).filter(a=>a.big && a.label>=0);
    const img=await loadImage(photo);
    const crops=[];
    const output=path.join(dir,source+".json");
    for(const [j,b] of boxes.entries()){
      const tile=scenes[b.label];
      tile.drawImage(img,b.x*img.width,b.y*img.height,b.w*img.width,b.h*img.height,0,0,224,224);
      seen.add(b.label);
      const candidates=[...seen].filter(k=>k!==b.label);
      if(!candidates.length)continue;
      // Occlude one edge of this crop with a different material from the training partition.
      const other=scenes[candidates[(id*13+j)%candidates.length]].canvas;
      const size=32+((id*17+j*11)%38);
      const side=(id+j)%4;
      const x=side===0?size-224:side===1?224-size:0;
      const y=side===2?size-224:side===3?224-size:0;
      c.drawImage(tile.canvas,0,0);
      c.drawImage(other,x,y);
      const crop=materialTensor(target,c.canvas,{left:0,top:0,right:1,bottom:1});
      const res=await classifier.run(cnnInputs(classifier,crop),["sortlab_features","output_0"]);
      const raw=res.sortlab_features.data,norm=Math.hypot(...raw);
      crops.push({label:b.label,feature:Array.from(raw,x=>+(x/norm).toFixed(7)),values:Array.from(res.output_0.data)});
    }
    fs.writeFileSync(output,JSON.stringify(crops));
  }
  await classifier.release();
}
main().catch(error=>{console.error(error);process.exitCode=1;});
