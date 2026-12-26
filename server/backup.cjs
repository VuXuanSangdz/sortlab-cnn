"use strict";
const { Readable } = require("node:stream");
const { ZipFile } = require("yazl");
const store = require("./store.cjs");
const { partition } = require("./train.cjs");
const { schema } = require("../site/head.js");

async function backup(db,res) {
  await db.query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY");
  const state = await store.state(db);
  const zip = new ZipFile();
  const json = (name,obj) => zip.addBuffer(Buffer.from(JSON.stringify(obj)),name);
  const lazy = (name,fn) => zip.addReadStreamLazy(name,{compress:false},done=>{
    if (res.destroyed) return done(Error("Closed"));
    fn().then(b=>done(null,Readable.from([b])),done);
  });
  const frames = await store.rows(db,"SELECT id,ms,approved,rev,(SELECT jsonb_agg(b - 'feature' - 'values') FROM jsonb_array_elements(boxes) b) AS boxes FROM frames ORDER BY id,ms");
  const split = partition(frames.filter(f=>f.approved).map(f=>({...f,split:state.files.find(s=>s.id===f.id).split})));
  const paths = {};
  for (const file of state.files) {
    const ext = {"image/jpeg":"jpg","video/mp4":"mp4","video/webm":"webm","video/quicktime":"mov"}[file.mime];
    paths[file.id]="originals/"+file.id+"."+ext;
    lazy(paths[file.id],async()=>Buffer.from((await store.one(db,"SELECT media FROM sources WHERE id=$1",[file.id])).media));
  }
  for (const frame of frames) {
    const {id,ms,approved,boxes} = frame;
    const base = id+"-"+ms;
    const folder = approved ? (split.splits?.[id] || "unassigned") : "draft";
    const params = [id,ms];
    frame.image = "images/"+folder+"/"+base+".jpg";
    lazy(frame.image,async()=>Buffer.from((await store.one(db,"SELECT coalesce(jpeg,media) AS data FROM frames JOIN sources USING(id) WHERE id=$1 AND ms=$2",params)).data));
    lazy("features/"+base+".json",async()=>Buffer.from(JSON.stringify((await store.one(db,"SELECT boxes FROM frames WHERE id=$1 AND ms=$2",params)).boxes)));
    const labels=boxes.map(b=>[b.label,(b.left+b.right)/2,(b.top+b.bottom)/2,b.right-b.left,b.bottom-b.top].join(" "));
    zip.addBuffer(Buffer.from(labels.join("\n")+"\n"),"labels/"+folder+"/"+base+".txt");
  }
  for (const model of state.models) lazy("models/"+model.version+".json",async()=>Buffer.from(
    JSON.stringify((await store.one(db,"SELECT weights FROM models WHERE version=$1",[model.version])).weights)));
  json("manifest.json",{schema,state,paths,frames,splitError:split.error});
  zip.addBuffer(Buffer.from("train: images/train\nval: images/val\nnames: [metal_can, glass, organic, other, paper, plastic_bottle, other_plastic]\n"),"dataset.yaml");
  res.writeHead(200,{"Content-Type":"application/zip","Content-Disposition":"attachment; filename=sortlab.zip"});
  await new Promise((resolve,reject)=>{
    zip.on("error",reject);
    zip.outputStream.on("error",reject).pipe(res);
    res.once("finish",resolve);
    res.once("close",()=>{ if (!res.writableFinished) reject(Error("Closed")); });
    zip.end();
  });
}
module.exports=backup;
