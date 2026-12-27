"use strict";
const { createHash } = require("node:crypto");
const head = require("../site/head.js");
const MAX_BYTES = 620 * 1024 * 1024;
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const fail = (status, message) => {throw Object.assign(new Error(message),{status});};
function check(condition,message="Dữ liệu không hợp lệ.") { if (!condition) fail(400,message); }
const one = async (db,sql,params=[]) => (await db.query(sql,params)).rows[0];
const rows = async (db,sql,params=[]) => (await db.query(sql,params)).rows;

const schema = [
  "CREATE TABLE IF NOT EXISTS detectors (version serial PRIMARY KEY, revision integer NOT NULL, parent integer NOT NULL, classifier integer NOT NULL, digest text NOT NULL, model bytea NOT NULL, report jsonb NOT NULL, review jsonb, released boolean DEFAULT false, created timestamptz DEFAULT now())",
  "CREATE TABLE IF NOT EXISTS colab_session (id int PRIMARY KEY, digest text NOT NULL, revision integer NOT NULL, parent integer NOT NULL, classifier integer NOT NULL, created timestamptz DEFAULT now(), downloaded boolean DEFAULT false, candidate integer)",
  "CREATE TABLE IF NOT EXISTS studio (id integer PRIMARY KEY, revision integer NOT NULL DEFAULT 0, active integer NOT NULL DEFAULT 0, created timestamptz DEFAULT now())",
  "INSERT INTO studio (id) VALUES(1) ON CONFLICT DO NOTHING",
  "ALTER TABLE studio ADD COLUMN IF NOT EXISTS detector integer NOT NULL DEFAULT 0",
  "CREATE TABLE IF NOT EXISTS sources (id text PRIMARY KEY, name text NOT NULL, mime text NOT NULL, media bytea NOT NULL, split text, created timestamptz DEFAULT now())",
  "CREATE TABLE IF NOT EXISTS frames (id text REFERENCES sources ON DELETE CASCADE, ms integer, jpeg bytea, boxes jsonb NOT NULL, approved boolean NOT NULL, rev integer NOT NULL, PRIMARY KEY(id,ms))",
  "CREATE TABLE IF NOT EXISTS models (version serial PRIMARY KEY, revision integer NOT NULL, parent integer NOT NULL, metrics jsonb NOT NULL, weights jsonb NOT NULL, released boolean DEFAULT false, created timestamptz DEFAULT now())"
];
async function init(db) {
  for (const statement of schema) await db.query(statement);
}
async function tx(pool, run) {
  const db = await pool.connect();
  try {
    await db.query("BEGIN");
    const result = await run(db);
    await db.query("COMMIT");
    return result;
  } catch(e) {
    await db.query("ROLLBACK");
    throw e;
  } finally { db.release(); }
}
async function lock(db) {
  return one(db,"SELECT * FROM studio WHERE id=1 FOR UPDATE");
}
const bump = db => db.query("UPDATE studio SET revision=revision+1 WHERE id=1");
async function used(db) {
  return Number((await one(db,"SELECT coalesce((SELECT sum(octet_length(media)) FROM sources),0) + coalesce((SELECT sum(octet_length(jpeg)+pg_column_size(boxes)) FROM frames),0) + coalesce((SELECT sum(octet_length(model)) FROM detectors),0) AS bytes")).bytes);
}
async function capacity(db,bytes) {
  if (await used(db)+bytes>MAX_BYTES) fail(413,"Kho gần đầy. Hãy sao lưu rồi xóa bớt tệp.");
}
const catalog = db => rows(db,"SELECT id,name,mime,split,created,octet_length(media) AS bytes FROM sources ORDER BY created DESC");
async function state(db) {
  const meta = await one(db,"SELECT * FROM studio WHERE id=1");
  const files = await catalog(db);
  const byId = new Map(files.map(f=>[f.id,{...f,frames:[]}]));
  const all = await rows(db,"SELECT id,ms,approved,rev,jsonb_array_length(boxes) AS count FROM frames ORDER BY ms");
  for (const {id,...frame} of all) byId.get(id)?.frames.push(frame);
  const models = await rows(db,"SELECT version,revision,parent,metrics,released,created FROM models ORDER BY version DESC");
  const detectors=await rows(db,"SELECT version,revision,parent,classifier,digest,report,review,released,created FROM detectors ORDER BY version DESC");
  const counts=await rows(db,"SELECT (b->>'label')::int AS label,count(DISTINCT id)::int AS sources FROM frames CROSS JOIN LATERAL jsonb_array_elements(boxes) b WHERE approved GROUP BY 1");
  return {...meta,files:[...byId.values()],models,detectors,counts,used:await used(db),limit:MAX_BYTES};
}

function verifyMedia(mime,bytes) {
  const b = Buffer.from(bytes.buffer,bytes.byteOffset,bytes.length);
  const jpeg = mime === "image/jpeg" && b[0]===255 && b[1]===216 && b[2]===255 && b.at(-2)===255 && b.at(-1)===217;
  const movie = ["video/quicktime","video/mp4"].includes(mime) && b.toString("ascii",4,8)==="ftyp";
  const webm = mime==="video/webm" && b.subarray(0,4).toString("hex")==="1a45dfa3";
  check(b.length>=32 && (jpeg || movie || webm),"Định dạng ảnh hoặc video không được hỗ trợ.");
}
async function upload(db,name,mime,bytes) {
  verifyMedia(mime,bytes);
  check(typeof name==="string" && name.length>0 && name.length<=200);
  const id = sha(bytes);
  await lock(db);
  if (await one(db,"SELECT id FROM sources WHERE id=$1",[id])) return {id,duplicate:true};
  await capacity(db,bytes.length);
  await db.query("INSERT INTO sources(id,name,mime,media) VALUES($1,$2,$3,$4)",[id,name,mime,bytes]);
  await bump(db);
  return {id};
}
function validateBoxes(boxes) {
  check(Array.isArray(boxes) && boxes.length>0 && boxes.length<=60,"Cần từ 1 đến 60 khung cho mỗi ảnh.");
  return boxes.map(({label,left,top,right,bottom,feature,values})=>{
    check(Number.isInteger(label) && label>=0 && label<7);
    check([left,top,right,bottom].every(v=>Number.isFinite(v) && v>=0 && v<=1) &&
      right-left>=0.006 && bottom-top>=0.006,"Khung quá nhỏ hoặc nằm ngoài ảnh.");
    check(Array.isArray(feature) && feature.length===head.width && feature.every(Number.isFinite) &&
      Math.abs(feature.reduce((n,v)=>n+v*v,0)-1)<0.02,"Đặc trưng CNN không hợp lệ.");
    check(Array.isArray(values) && values.length===7 && values.every(v=>Number.isFinite(v) && v>=0 && v<=1) &&
      Math.abs(values.reduce((a,b)=>a+b,0)-1)<0.01);
    return {label,left,top,right,bottom,feature,values};
  });
}
async function saveFrame(db,id,ms,body) {
  const {boxes,rev,approved,jpeg} = body;
  check(typeof approved==="boolean" && Number.isInteger(rev) && ms>=0 && ms<=86400000);
  const data = JSON.stringify(validateBoxes(boxes));
  await lock(db);
  const src = await one(db,"SELECT mime FROM sources WHERE id=$1",[id]);
  if (!src) fail(404,"Không tìm thấy tệp gốc.");
  const still = src.mime==="image/jpeg";
  const bytes = still ? null : Buffer.from(jpeg||"","base64");
  if (!still) verifyMedia("image/jpeg",bytes);
  else check(ms===0);
  const old=await one(db,"SELECT rev FROM frames WHERE id=$1 AND ms=$2",[id,ms]);
  if ((old?.rev||0)!==rev) fail(409,"Khung đã thay đổi trên thiết bị khác. Hãy tải lại kho.");
  await capacity(db,data.length+(bytes?.length||0));
  await db.query("INSERT INTO frames(id,ms,jpeg,boxes,approved,rev) VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT (id,ms) DO UPDATE SET jpeg=EXCLUDED.jpeg,boxes=EXCLUDED.boxes,approved=EXCLUDED.approved,rev=EXCLUDED.rev",
    [id,ms,bytes,data,approved,rev+1]);
  await bump(db);
  return {rev:rev+1};
}
async function remove(db,id,ms,rev) {
  const meta = await lock(db);
  if (meta.revision!==rev) fail(409,"Kho đã thay đổi. Hãy tải lại trước khi xóa.");
  const deleted=ms===undefined ? await one(db,"DELETE FROM sources WHERE id=$1 RETURNING id",[id]) :
    await one(db,"DELETE FROM frames WHERE id=$1 AND ms=$2 RETURNING id",[id,ms]);
  if (!deleted) fail(404,"Không tìm thấy dữ liệu.");
  await bump(db);
  return {ok:true};
}
async function publicModel(db) {
  const row=await one(db,"SELECT active AS version,weights FROM studio LEFT JOIN models ON active=version WHERE id=1");
  return {...row,schema:head.schema};
}
async function trainInput(db) {
  const meta=await lock(db);
  const stats=await one(db,"SELECT coalesce(sum(jsonb_array_length(boxes)),0) AS n FROM frames WHERE approved");
  if (Number(stats.n)>4000) fail(413,"Hơn 4.000 vật. Hãy xuất bộ dữ liệu để huấn luyện trên máy riêng.");
  const data=await rows(db,"SELECT f.id,s.split,f.boxes FROM frames f JOIN sources s ON f.id=s.id WHERE f.approved ORDER BY f.id,f.ms");
  return {meta,rows:data,current:(await publicModel(db)).weights};
}
async function storeCandidate(db,meta,result) {
  const current=await lock(db);
  if (current.revision!==meta.revision || current.active!==meta.active) fail(409,"Dữ liệu đã thay đổi. Hãy chạy lại.");
  if (result.error) fail(422,result.error);
  check(head.valid(result.weights));
  for (const side of ["train","val"]) {
    const ids = Object.keys(result.splits).filter(id=>result.splits[id]===side);
    await db.query("UPDATE sources SET split=$1 WHERE id=ANY($2::text[]) AND split IS NULL",[side,ids]);
  }
  return one(db,"INSERT INTO models(revision,parent,metrics,weights) VALUES($1,$2,$3,$4) RETURNING version,metrics",
    [meta.revision,meta.active,JSON.stringify(result.metrics),JSON.stringify(result.weights)]);
}
async function publish(db,{version,active}) {
  check(Number.isInteger(version) && version>=0);
  const meta=await lock(db);
  if (meta.active!==active) fail(409,"Mô hình đang dùng đã thay đổi. Hãy tải lại kho.");
  if (version) {
    const model=await one(db,"SELECT * FROM models WHERE version=$1",[version]);
    if (!model) fail(404,"Không có phiên bản này.");
    if (!model.released && (!model.metrics.safe || model.revision!==meta.revision || model.parent!==active))
      fail(409,"Mô hình chưa đạt tiêu chí hoặc dữ liệu đã thay đổi. Hãy huấn luyện lại.");
    await db.query("UPDATE models SET released=true WHERE version=$1",[version]);
  }
  await db.query("UPDATE studio SET active=$1 WHERE id=1",[version]);
  return {version};
}
module.exports={init,check,fail,one,rows,tx,sha,catalog,lock,state,upload,saveFrame,remove,publicModel,trainInput,storeCandidate,publish,capacity};
