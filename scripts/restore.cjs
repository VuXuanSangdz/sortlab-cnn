"use strict";
// Restore only the private source files and annotations into an empty Studio.
// Re-evaluate the restored dataset before releasing a model.
const fs=require("node:fs");
const path=require("node:path");
const {createHash}=require("node:crypto");
const head=require("../site/head.js");
const api="https://sortlab-training-9rbo.onrender.com/v1";
const sha=data=>createHash("sha256").update(data).digest("hex");

async function restore(folder,keyFile,endpoint=api) {
  function read(rel) {
    const file=fs.realpathSync(path.resolve(folder,rel));
    if (!file.startsWith(fs.realpathSync(folder)+path.sep)) throw Error("Invalid backup path");
    return fs.readFileSync(file);
  }
  const key=fs.readFileSync(keyFile,"utf8").trim();
  async function send(route,method="GET",body,headers={}) {
    const res=await fetch(endpoint+route,{method,body,redirect:"error",headers:{
      Authorization:"Bearer "+key,...headers}});
    const data=await res.json();
    if (!res.ok) throw Error(data.error || "Cannot restore backup");
    return data;
  }
  const doc=JSON.parse(read("manifest.json"));
  if(doc.schema!==head.schema) throw Error("Incompatible schema");
  const state=await send("/state");
  if(state.files.length||state.models.length) throw Error("Restore requires an empty Studio");
  for(const file of doc.state.files) {
    if(!/^[a-f0-9]{64}$/.test(file.id)||sha(read(doc.paths[file.id]))!==file.id) throw Error("Source digest mismatch");
  }
  for(const frame of doc.frames) {
    if(!/^[a-f0-9]{64}$/.test(frame.id)||!Number.isInteger(frame.ms)) throw Error("Invalid frame");
    JSON.parse(read("features/"+frame.id+"-"+frame.ms+".json"));
    read(frame.image);
  }
  for (const file of doc.state.files) {
    await send("/files","POST",read(doc.paths[file.id]),{
      "Content-Type":file.mime,"X-File-Name":Buffer.from(file.name).toString("base64url")});
    for (const f of doc.frames.filter(f=>f.id===file.id)){
      const boxes=JSON.parse(read("features/"+f.id+"-"+f.ms+".json"));
      const jpeg=file.mime.startsWith("video/")?read(f.image).toString("base64"):"";
      await send("/files/"+f.id+"/frames/"+f.ms,"PUT",JSON.stringify({boxes,approved:f.approved,rev:0,jpeg}),
        {"Content-Type":"application/json"});
    }
  }
  const fresh=await send("/state");
  if(fresh.files.length!==doc.state.files.length ||
      fresh.files.reduce((n,f)=>n+f.frames.length,0)!==doc.frames.length) throw Error("Incomplete restore");
  return fresh.files.length;
}
module.exports=restore;
if(require.main===module){
  const [, ,folder,keyFile]=process.argv;
  if(!folder||!keyFile) throw Error("node scripts/restore.cjs <unpacked directory> <admin key file>");
  restore(folder,keyFile).then(n=>console.log("Restored",n,"sources. Train and evaluate a new candidate."))
    .catch(e=>{console.error(e.message);process.exitCode=1;});
}
