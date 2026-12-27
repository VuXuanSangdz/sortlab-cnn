"use strict";
const {randomBytes}=require("node:crypto");
const {sha,one,check,fail,lock,trainInput,storeCandidate}=require("./store.cjs");
const {partition,assess}=require("./train.cjs");
const head=require("../site/head.js");

// Limit Colab to approved training embeddings. Keep all validation examples
// and all source images in Studio. The server measures the returned layer.
async function inputs(db) {
  const data=await trainInput(db);
  const split=partition(data.rows);
  if(split.error) fail(422,split.error);
  return {...data,split};
}
async function issue(db) {
  const {meta,split}=await inputs(db);
  for(const side of ["train","val"]) {
    const ids=Object.keys(split.splits).filter(id=>split.splits[id]===side);
    await db.query("UPDATE sources SET split=$1 WHERE id=ANY($2::text[]) AND split IS NULL",[side,ids]);
  }
  // This capability has no admin privileges. Only the digest persists.
  const code="slc_"+randomBytes(32).toString("base64url");
  await db.query("DELETE FROM colab_session");
  const session=await one(db,"INSERT INTO colab_session(id,digest,revision,parent,classifier) VALUES(1,$1,$2,$3,$4) RETURNING created",
    [sha(code),meta.revision,meta.detector,meta.active]);
  return {code,created:session.created,train:split.train.length,val:split.val.length};
}

async function grant(db,code,download) {
  const meta=await lock(db);
  const session=await one(db,"SELECT * FROM colab_session WHERE id=1 AND digest=$1 AND candidate IS NULL AND created > now() - interval '12 hours'"+
    (download?" AND created > now() - interval '30 minutes'":"")+" FOR UPDATE",[sha(code)]);
  if(!session) fail(401,"Mã Colab đã hết hạn hoặc bị thu hồi. Tạo mã mới trong Studio.");
  if(session.revision!==meta.revision || session.classifier!==meta.active)
    fail(409,"Dữ liệu hoặc mô hình đã thay đổi. Cần tạo mã mới.");
  return session;
}
async function features(db,code) {
  await grant(db,code,true);
  const {split}=await inputs(db);
  await db.query("UPDATE colab_session SET downloaded=true WHERE digest=$1",[sha(code)]);
  return {schema:head.schema,train:split.train.map(({feature,values,label})=>({feature,values,label}))};
}
async function receive(db,code,body) {
  const session=await grant(db,code,false);
  if(!session.downloaded) fail(409,"Hãy tải dữ liệu học trước.");
  check(body.schema===head.schema && head.valid(body.weights),"Sai kích thước hoặc giá trị trọng số CNN.");
  const {meta,split,current}=await inputs(db);
  const result=assess(split,current,body.weights,36,"Colab");
  const candidate=await storeCandidate(db,meta,result);
  await db.query("UPDATE colab_session SET candidate=$1 WHERE digest=$2",[candidate.version,sha(code)]);
  return {version:candidate.version};
}
module.exports={issue,features,receive};
