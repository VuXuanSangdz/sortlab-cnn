"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");
const { createCanvas, loadImage } = require("@napi-rs/canvas");


const groups=[[10,11,12],[6,23,26,9],[25],[1,51,53,59],[13,14,15,16,17,18,19,20,30,31,32,33,34,56],
    [4,5],[7,21,22,24,27,29,36,37,38,39,40,41,42,43,44,45,46,47,48,49,54,55,57]];
const views=[[0,0,1,1],[.17,.17,.66,.66],[0,0,.65,.65],[.35,0,.65,.65],[0,.35,.65,.65],[.35,.35,.65,.65],[0,0,.62,1],[.38,0,.62,1],[0,0,1,.62],[0,.38,1,.62],
 [.25,.25,.5,.5],[0,0,.52,.52],[.48,0,.52,.52],[0,.48,.52,.52],[.48,.48,.52,.52],
 [.25,0,.5,.5],[.25,.5,.5,.5],[0,.25,.5,.5],[.5,.25,.5,.5]];

// Bilinear pooling over the inner half of a proposal avoids adjacent objects.
function poolRegion(map,channels,b,[x,y,w,h],scale=1){
  const values=new Float64Array(channels);
  for(const u of [.25,.5,.75])for(const v of [.25,.5,.75]){
    const X=Math.max(0,Math.min(11,(b.left+u*(b.right-b.left)-x)*12/w-.5));
    const Y=Math.max(0,Math.min(11,(b.top+v*(b.bottom-b.top)-y)*12/h-.5));
    const a=Math.floor(X),c=Math.floor(Y);
    for(let i=a;i<=Math.min(11,a+1);i++)for(let j=c;j<=Math.min(11,c+1);j++){
      const weight=(1-Math.abs(i-X))*(1-Math.abs(j-Y))*scale/9;
      for(let k=0,t=j*12+i;k<channels;k++,t+=144)values[k]+=weight*map[t];
    }
  }
  return values;
}


function examples(r,gt,ids,maps,v){
 const samples=[];
 const pool=(b,k)=>poolRegion(maps.get(k),432,b,views[k],1/510);
 function push(b,k,a,iou,kind){
   const crowded=gt.some(z=>z!==a && Math.min(z.right,a.right)-Math.max(z.left,a.left)>-.025 && Math.min(z.bottom,a.bottom)-Math.max(z.top,a.top)>-.025);
   samples.push({label:iou>=.5?a.label:-1,positive:iou>=.5,kind,crowded,feature:pool(b,k)});
 }
 for(const k of ids){
   const [x,y,w,h]=views[k];
   for(const a of gt)if(a.big && a.label>=0 && a.left>x-.01&&a.top>y-.01&&a.right<x+w+.01&&a.bottom<y+h+.01)push(a,k,a,1,'gt');
   let neg=0;
   const kept=[];
   for(const b of r.filter(b=>b.view===k)){
     if(kept.some(m=>v.boxIoU(m,b)>.55))continue;
     kept.push(b);
     const a=gt.reduce((a,z)=>v.boxIoU(a,b)>v.boxIoU(z,b)?a:z);
     const iou=v.boxIoU(a,b);
     if(iou>=.5)push(b,k,a,iou,'hit');
     else if(iou<.22 && neg++<4)push(b,k,a,iou,'miss');
   }
 }
 return samples;
}


// Full-batch logistic loss on the features feeding the 1x1 convolution.
// Balance positives and background. Weight matches and crowded objects more.
function fit(rows){
  const totals=[0,0],width=432;
  for(const a of rows){
    a.weight=a.positive?(a.kind==="hit"?1.25:1)*(a.crowded?1.35:1):1;
    totals[Number(a.positive)]+=a.weight;
  }
  for(const a of rows)a.weight/=2*totals[Number(a.positive)];
  const weights=new Float64Array(width),velocity=new Float64Array(width);
  let bias=0,momentum=0;
  for(let t=0;t<120;t++){
    const grad=new Float64Array(width);
    let offset=0;
    for(let j=0;j<width;j++)weights[j]+=.87*velocity[j];
    bias+=.87*momentum;
    for(const a of rows){
      let z=bias;
      for(let j=0;j<width;j++)z+=weights[j]*a.feature[j];
      const e=a.weight*(1/(1+Math.exp(-z))-Number(a.positive));
      offset+=e;
      for(let j=0;j<width;j++)grad[j]+=e*a.feature[j];
    }
    const rate=2/(1+t/120);
    for(let j=0;j<width;j++){
      const d=rate*(grad[j]+.00022*weights[j]);
      velocity[j]=.87*velocity[j]-d;
      weights[j]-=d;
    }
    momentum=.87*momentum-rate*offset;
    bias-=rate*offset;
  }
  return {kernel:Array.from(weights,x=>+(x/12).toFixed(7)),bias:[+bias.toFixed(7)]};
}

async function main() {
  const tmp = process.argv[2];
  const ort = await import(pathToFileURL(path.join(tmp, "ort.mjs")).href);
  const assets = path.resolve("dist/assets");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { mjs: pathToFileURL(path.join(assets, "ort-wasm-simd-threaded.mjs")).href };
  ort.env.wasm.wasmBinary = fs.readFileSync(path.join(assets, "ort-wasm-simd-threaded.wasm"));
  const bytes=require("./localizer-v3.cjs").localizer(path.join(assets,"localizer.onnx"));
  const detector=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"]});
  const v=vm.runInNewContext(fs.readFileSync("site/vision.js","utf8")+
    "\n;({searchViews,localizerTensor,decodeProposals,boxIoU})",{ort,Float32Array});
  v.searchViews.splice(0,v.searchViews.length,...views);
  const c=createCanvas(192,192).getContext("2d");
  const taco=JSON.parse(fs.readFileSync(process.argv[4]));
  const sources=fs.readFileSync("models/field-v2-sources.csv","utf8").trim().split(/\r?\n/).slice(1);
  const samples=[];
  for(const line of sources){
    const [src,file,split,sha]=line.split(",");
    if(!/^\d+$/.test(src)||split!=="train")continue;
    const id=Number(src),{width:w,height:h}=taco.images.find(a=>a.id===id);
    const gt=taco.annotations.filter(a=>a.image_id===id).map(({category_id:k,bbox:[x,y,W,H],area})=>{
      const left=x/w,top=y/h,right=(x+W)/w,bottom=(y+H)/h;
      return {left,top,right,bottom,area:(right-left)*(bottom-top),label:groups.findIndex(l=>l.includes(k)),
        big:W*H>=.0025*w*h && Math.min(W/w,H/h)>=.026 && area/(W*H)>.16};
    });
    const photo=fs.readFileSync(path.join(process.argv[3],file));
    assert.equal(require("node:crypto").createHash("sha256").update(photo).digest("hex"),sha);
    const im=await loadImage(photo);
    const scale=file.startsWith("olm-")?640/Math.max(im.width,im.height):1;
    const scene=createCanvas(Math.round(im.width*scale),Math.round(im.height*scale));
    scene.getContext("2d").drawImage(im,0,0,scene.width,scene.height);
    const ids=[0,1+id%5,10+(id*7)%9], maps=new Map(),r=[];
    for(const k of ids){
      const result=await detector.run({[detector.inputNames[0]]:v.localizerTensor(c,scene,views[k])});
      const raw=result[detector.outputNames[4]].data;
      assert.equal(raw.length,432*144);
      // Quantize the ReLU6 feature map before pooling, as in the extraction cache.
      maps.set(k,Uint8Array.from(raw,x=>Math.round(42.5*x)));
      r.push(...v.decodeProposals(detector,result,k,true,true));
    }
    samples.push(...examples(r,gt,ids,maps,v));
  }
  await detector.release();
  console.log(samples.length,"samples",samples.filter(a=>a.positive).length,"positive");
  fs.writeFileSync(process.argv[5],JSON.stringify(fit(samples))+"\n",{flag:"wx"});
}
if(require.main===module)main().catch(error=>{console.error(error);process.exitCode=1;});
module.exports={fit};
