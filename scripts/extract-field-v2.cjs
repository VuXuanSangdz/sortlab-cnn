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


  const classifier=await graph(process.argv[6] || "mobilenet-field-v3.onnx");
  const detector=await graph("localizer.onnx");
  const {materialTensor,cnnInputs,locateRegions,overlap,boxIoU}=vm.runInNewContext(
    fs.readFileSync('site/vision.js','utf8')+'\n;({materialTensor,cnnInputs,locateRegions,overlap,boxIoU})',{ort,Float32Array});
  const c=createCanvas(224,224).getContext("2d"), loc=createCanvas(192,192).getContext("2d");
  const hash=b=>require('node:crypto').createHash('sha256').update(b).digest('hex');
  const raw=fs.readFileSync(process.argv[4]);
  assert.equal(hash(raw),"767555fd9c868da2d151e849fcbb2b364fbfa7fff05d728f432de7375f89d6dc");
  const taco=JSON.parse(raw);
  const entries=fs.readFileSync("models/field-v2-sources.csv","utf8").trim().split(/\r?\n/).slice(1);
  const seen=new Set();
  const groups=[[10,11,12],[6,23,26,9],[25],[1,51,53,59],[13,14,15,16,17,18,19,20,30,31,32,33,34,56],
    [4,5],[7,21,22,24,27,29,36,37,38,39,40,41,42,43,44,45,46,47,48,49,54,55,57]];
  const labels={food_organics:2,miscellaneous_trash:3,glass:1,paper:4,cardboard:4,metal:0,trash:3};
  const box=(left,top,right,bottom)=>({left,top,right,bottom,area:(right-left)*(bottom-top)});
  const dir=process.argv[5];
  fs.mkdirSync(dir,{recursive:true});
  for(const [i,entry] of entries.entries()){
    const [source,file,split,sha]=entry.split(",");
    const bytes=fs.readFileSync(path.join(process.argv[3],file));
    assert.equal(hash(bytes),sha,file);
    assert(!seen.has(sha));seen.add(sha);
    if(i%Number(process.env.PARTS||1)!==Number(process.env.PART||0))continue;
    const output=path.join(dir,sha+".json");
    if(fs.existsSync(output))continue;
    let image=await loadImage(bytes);
    if(file.startsWith("olm-")){
      const scale=640/Math.max(image.width,image.height);
      const scaled=createCanvas(Math.round(image.width*scale),Math.round(image.height*scale));
      scaled.getContext("2d").drawImage(image,0,0,scaled.width,scaled.height);
      image=scaled;
    }
    const rows=[];
    async function extract(b,label,kind,flip=false){
      c.save();
      if(flip){c.translate(224,0);c.scale(-1,1);}
      const crop=materialTensor(c,image,b);
      c.restore();
      const result=await classifier.run(cnnInputs(classifier,crop),["sortlab_features","output_0"]);
      const raw=result.sortlab_features.data;
      const norm=Math.hypot(...raw);
      assert.ok(norm>0);
      rows.push({label,kind,values:Array.from(result.output_0.data),feature:Array.from(raw,x=>+(x/norm).toFixed(7))});
    }
    const info=taco.images.find(im=>im.id===Number(source));
    if(info){
      const {width:w,height:h}=info;
      assert.ok(Math.abs(image.width/image.height-w/h)<.02);
      const gt=taco.annotations.filter(a=>a.image_id===info.id).map(({category_id:k,bbox:[x,y,W,H],area})=>({
        ...box(x/w,y/h,(x+W)/w,(y+H)/h),label:groups.findIndex(l=>l.includes(k)),
        big:W*H>=.0025*w*h && Math.min(W/w,H/h)>=.026 && area/(W*H)>.16
      }));
      for(const b of gt.filter(b=>b.label>=0 && b.big)){
        await extract(b,b.label,"truth");
        if(split==="train"){
          const dx=.10*(b.right-b.left),dy=.10*(b.bottom-b.top);
          await extract(box(Math.max(0,b.left-dx),Math.max(0,b.top-dy),
            Math.min(1,b.right+dx),Math.min(1,b.bottom+dy)),b.label,"flip",true);
        }
      }
      // Mine the mobile pipeline on the original frame. Ignore ambiguous partial crops.
      const proposals=await locateRegions(detector,loc,image,()=>true,false);
      for(const p of proposals.slice(0,8)){
        const best=gt.reduce((a,b)=>boxIoU(a,p)>boxIoU(b,p)?a:b);
        if(boxIoU(best,p)>=.55 && best.label>=0)await extract(p,best.label,"hit");
        else if(gt.every(b=>overlap(b,p)<.08*Math.min(p.area,b.area)))await extract(p,-1,"miss");
      }
      // A clean background negative must not intersect *any* annotated object.
      if(split==="train"){
        const grid=[.04,.34,.64].flatMap(x=>[.04,.34,.64].map(y=>box(x,y,x+.30,y+.30)));
        const empty=grid.filter(p=>gt.every(b=>overlap(b,p)===0));
        if(empty.length)await extract(empty[info.id%empty.length],-1,"background");
      }
    }else{
      const label=labels[source.split("/")[0]];
      assert.ok(Number.isInteger(label));
      await extract(box(0,0,1,1),label,"truth");
    }
    fs.writeFileSync(output,JSON.stringify(rows));
    if(i%200<Number(process.env.PARTS||1))console.log(i,entries.length);
  }
  await detector.release();
  await classifier.release();
}
main().catch(error=>{console.error(error);process.exitCode=1;});
