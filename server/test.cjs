"use strict";
const test=require("node:test"), assert=require("node:assert/strict");
const {PGlite}=require("@electric-sql/pglite");
const {unzipSync}=require("fflate");
const db=require("./store.cjs");
const head=require("../site/head.js");
const api=require("./server.cjs");
const token="test_".repeat(10);
const fs=require("node:fs");
const path=require("node:path");
const os=require("node:os");
const restore=require("../scripts/restore.cjs");
function sample(label,prediction=1-label) {
  const values=Array(7).fill(0.01);
  values[label]=0.2;
  values[prediction]=0.75;
  const feature=Array(1280).fill(0);
  feature[label]=1;
  return {label,values,feature,left:0.2,right:0.6,top:0.3,bottom:0.7};
}

test("Protected dataset, annotations, training gate, deployment, rollback and archive",async t=>{
  const conn=new PGlite();
  const pool={query:(...a)=>conn.query(...a),connect:async()=>({...pool,release(){}})};
  await db.init(pool);
  const server=api(pool,db.sha(token),"https://sortlab-cnn.onrender.com");
  await new Promise(r=>server.listen(0,"127.0.0.1",r));
  t.after(async()=>{server.close();await conn.close();});
  const base="http://127.0.0.1:"+server.address().port+"/v1";
  async function call(path,method="GET",data,status=200,mime="application/json") {
    const res=await fetch(base+path,{method,headers:{authorization:"Bearer "+token,"content-type":mime,
      "x-file-name":Buffer.from("ảnh.jpg").toString("base64url")},
      body:Buffer.isBuffer(data)?data:JSON.stringify(data)});
    if(res.status!==status) assert.fail(path+" "+res.status+" "+await res.text());
    return path==="/backup"?unzipSync(new Uint8Array(await res.arrayBuffer())):res.json();
  }
  assert.equal((await fetch(base+"/state")).status,401);
  assert.equal((await fetch(base+"/model")).status,200);
  assert.equal((await fetch(base+"/train",{method:"POST"})).status,401);
  const post=(path,data,code)=>call(path,"POST",data,code);
  await post("/train",{},422);
  const jpg=i=>Buffer.concat([Buffer.from([255,216,255]),Buffer.alloc(42,i),Buffer.from([255,217])]);
  const upload=i=>call("/files","POST",jpg(i),200,"image/jpeg");
  const framePath=i=>"/files/"+db.sha(jpg(i))+"/frames/0";
  for(let i=0;i<5;i++){
    await upload(i);
    const data={rev:0,approved:i<4,boxes:[sample(i%2)]};
    await call(framePath(i),"PUT",data);
    await call(framePath(i),"PUT",data,409);
    await call(framePath(i),"PUT",{...data,rev:1,boxes:[{...sample(0),left:-1}]},400);
    if(i===1) await post("/train",{},422);
  }
  assert.ok((await upload(0)).duplicate);
  const video=Buffer.concat([Buffer.from("0000ftyp"),Buffer.alloc(40)]);
  const clip=await call("/files","POST",video,200,"video/mp4");
  for(const ms of [10,214]){
    await call("/files/"+clip.id+"/frames/"+ms,"PUT",{rev:0,approved:true,boxes:[sample(1)],jpeg:jpg(ms).toString("base64")});
  }
  const run=await post("/train");
  assert.equal(run.metrics.safe,true);
  assert.equal(run.metrics.val+run.metrics.train,6);
  assert.equal((await call("/model")).version,0);
  assert.equal((await call("/state")).files.length,6);
  const draft=await upload(9);
  await post("/publish",{version:run.version,active:0},409);
  const fresh=await post("/train");
  await post("/publish",{version:fresh.version,active:0});
  const model=await (await fetch(base+"/model")).json();
  assert.ok(head.valid(model.weights));
  assert.ok(head.predict(sample(0).values,sample(0).feature,model.weights)[0]>0.7);
  assert.deepEqual(Object.keys(model).sort(),["schema","version","weights"]);
  const equal=await post("/train");
  assert.equal(equal.metrics.safe,false);
  await post("/publish",{version:equal.version,active:fresh.version},409);
  await post("/publish",{version:0,active:fresh.version});
  const submit=async (code,weights)=>fetch(base+"/colab/head",{method:"POST",headers:{authorization:"Bearer "+code},
    body:JSON.stringify({schema:head.schema,weights,safe:true})});
  const readTrain=async code=>fetch(base+"/colab/features",{headers:{authorization:"Bearer "+code}});
  const prior=await post("/colab");
  const session=await post("/colab");
  assert.equal((await readTrain(prior.code)).status,401);
  assert.equal((await submit(session.code,model.weights)).status,409);
  const data=await (await readTrain(session.code)).json();
  assert.equal(data.train.length,session.train);
  assert.deepEqual(Object.keys(data.train[0]).sort(),["feature","label","values"]);
  assert.equal((await submit(session.code,[1])).status,400);
  const submitted=await submit(session.code,Array(8960).fill(0));
  assert.equal(submitted.status,200);
  const candidate=await submitted.json();
  assert.deepEqual(Object.keys(candidate),["version"]);
  assert.equal((await submit(session.code,model.weights)).status,401);
  await post("/publish",{version:candidate.version,active:0},409);
  const approved=await post("/colab");
  await readTrain(approved.code);
  const second=await submit(approved.code,model.weights);
  assert.equal(second.status,200);
  const latest=(await call("/state")).models[0];
  assert.equal(latest.metrics.safe,true);
  assert.equal(latest.metrics.source,"Colab");
  assert.equal((await call("/model")).version,0);
  const archive=await call("/backup");
  const manifest=JSON.parse(Buffer.from(archive["manifest.json"]));
  assert.equal(manifest.frames.length,7);
  assert.equal(new Set(manifest.frames.filter(f=>f.id===clip.id).map(f=>f.image.split("/")[1])).size,1);
  assert.equal(Object.keys(archive).filter(k=>k.startsWith("labels/draft")).length,1);
  assert.equal(Object.keys(archive).filter(k=>k.startsWith("originals/")).length,7);
  assert.ok(archive["models/"+fresh.version+".json"]);
  const tmp=fs.mkdtempSync(path.join(os.tmpdir(),"sortlab-test-"));
  t.after(()=>fs.rmSync(tmp,{recursive:true,force:true}));
  for(const [name,bytes] of Object.entries(archive)){
    const dest=path.join(tmp,name);
    assert.ok(dest.startsWith(tmp+path.sep));
    fs.mkdirSync(path.dirname(dest),{recursive:true});
    fs.writeFileSync(dest,bytes);
  }
  const keyFile=path.join(tmp,"test-token");
  fs.writeFileSync(keyFile,token);
  await assert.rejects(restore(tmp,keyFile,base),/empty Studio/);
  await call("/files/"+draft.id,"DELETE",{revision:manifest.state.revision});
  assert.equal((await call("/state")).files.length,6);
  // This database exists only in memory for the duration of the test.
  await conn.exec("TRUNCATE sources, frames, models");
  assert.equal(await restore(tmp,keyFile,base),7);
  assert.equal((await call("/state")).files.find(f=>f.id===clip.id).frames.length,2);
});
