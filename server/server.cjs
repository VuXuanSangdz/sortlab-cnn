"use strict";
const {createServer}=require("node:http");
const {timingSafeEqual}=require("node:crypto");
const {Worker}=require("node:worker_threads");
const {Pool}=require("pg");
const db=require("./store.cjs");
const backup=require("./backup.cjs");
const yolo=require("./yolo.cjs");

async function read(req,max) {
  if (+req.headers["content-length"]>max) db.fail(413,"Tệp vượt giới hạn dung lượng.");
  const chunks=[];
  let size=0;
  for await (const chunk of req) {
    if ((size+=chunk.length)>max) db.fail(413,"Tệp vượt giới hạn dung lượng.");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
async function body(req) {
  const bytes=await read(req,6*1024*1024);
  try {
    const data=JSON.parse(bytes);
    if (typeof data==="object" && data!==null && !Array.isArray(data)) return data;
  } catch {}
  db.fail(400,"Nội dung không hợp lệ.");
}

function fit(data) {
  return new Promise((resolve,reject)=>{
    const worker=new Worker(require.resolve("./train.cjs"),{workerData:data});
    worker.once("message",resolve);
    worker.once("error",reject);
    worker.once("exit",code=>{if(code!==0) reject(Error("Worker failed"));});
  });
}

function api(pool,adminHash,origin) {
  if (!/^[0-9a-f]{64}$/.test(adminHash||"") || !origin) throw Error("Configuration missing");
  let training=false, exporting=false, receiving=false;
  const transaction=run=>db.tx(pool,run);
  async function route(req,res) {
    const url=new URL(req.url,"http://localhost");
    const path=url.pathname;
    const method=req.method;
    res.setHeader("X-Content-Type-Options","nosniff");
    res.setHeader("Cache-Control","no-store");
    res.setHeader("Vary","Origin");
    if (req.headers.origin && req.headers.origin!==origin) db.fail(403,"Nguồn không hợp lệ.");
    res.setHeader("Access-Control-Allow-Origin",origin);
    res.setHeader("Access-Control-Allow-Methods","GET,POST,PUT,DELETE,OPTIONS");
    res.setHeader("Access-Control-Allow-Headers","Authorization, Content-Type, X-File-Name");
    res.setHeader("Access-Control-Max-Age","600");
    if(method==="OPTIONS"){res.writeHead(204).end();return;}
    if(method==="GET" && path==="/healthz") return {ok:true};
    if(method==="GET" && path==="/v1/model") return db.publicModel(pool);
    if(method==="GET" && path==="/v1/detector") return yolo.active(pool);
    const token=/^Bearer ([A-Za-z0-9_-]{32,128})$/.exec(req.headers.authorization||"");
    const admin=Boolean(token && timingSafeEqual(Buffer.from(db.sha(token[1])),Buffer.from(adminHash)));
    const binary=path.match(/^\/v1\/detectors\/(\d{1,9})\.onnx$/);
    if(method==="GET" && binary) return yolo.binary(pool,Number(binary[1]),admin,res);
    if(token && token[1].startsWith("slc_")){
      const code=token[1];
      if(method==="GET" && path==="/v1/colab/data"){
        if(exporting)db.fail(409,"Đang xuất dữ liệu. Hãy thử lại.");
        exporting=true;
        try {return await transaction(async c=>backup(c,res,await yolo.dataset(c,code)));}
        finally {exporting=false;}
      }
      if(method==="POST" && path==="/v1/colab/result"){
        await yolo.grant(pool,code);
        if(receiving)db.fail(409,"Đang nhận mô hình.");
        receiving=true;
        try {
          const bytes=await read(req,20*1024*1024);
          return await transaction(c=>yolo.receive(c,code,bytes,req.headers["x-sortlab-report"]));
        } finally {receiving=false;}
      }
    }
    if (!admin)
      db.fail(401,"Khóa quản trị không đúng.");
    if(method==="POST" && path==="/v1/colab") return transaction(yolo.issue);
    if(method==="DELETE" && path==="/v1/colab") {
      await pool.query("DELETE FROM colab_session");
      return {ok:true};
    }
    const review=path.match(/^\/v1\/detectors\/(\d{1,9})\/review$/);
    if(review && method==="GET"){
      const {items}=await yolo.validation(pool,Number(review[1]));
      return items.map(({id,ms})=>({id,ms}));
    }
    if(review && method==="POST"){
      const input=await body(req);
      return transaction(c=>yolo.review(c,Number(review[1]),input));
    }
    if(method==="POST" && path==="/v1/detectors/publish"){
      const input=await body(req);
      return transaction(c=>yolo.publish(c,input));
    }
    if(binary && method==="DELETE"){
      const removed=await db.one(pool,"DELETE FROM detectors WHERE version=$1 AND NOT released RETURNING version",[Number(binary[1])]);
      if(!removed)db.fail(409,"Chỉ có thể xóa bản chưa phát hành.");
      return removed;
    }
    if(method==="GET" && path==="/v1/state") return transaction(db.state);
    if(method==="GET" && path==="/v1/backup"){
      if(exporting) db.fail(409,"Đang xuất dữ liệu.");
      exporting=true;
      try {return await transaction(c=>backup(c,res));} finally {exporting=false;}
    }
    if(method==="POST" && path==="/v1/files"){
      const bytes=await read(req,24*1024*1024);
      const mime=(req.headers["content-type"]||"").split(";")[0];
      const name=Buffer.from(req.headers["x-file-name"]||"","base64url").toString("utf8");
      return transaction(c=>db.upload(c,name,mime,bytes));
    }
    const match=path.match(/^\/v1\/files\/([0-9a-f]{64})(?:\/frames\/(\d{1,8}))?$/);
    if(match) {
      const id=match[1], ms=match[2]===undefined?undefined:Number(match[2]);
      if(method==="DELETE") {
        const {revision}=await body(req);
        return transaction(c=>db.remove(c,id,ms,revision));
      }
      if(method==="GET" && ms===undefined) {
        const source=await db.one(pool,"SELECT media,mime FROM sources WHERE id=$1",[id]);
        if(!source) db.fail(404,"Không tìm thấy tệp.");
        res.writeHead(200,{"Content-Type":source.mime,"Content-Disposition":"attachment"});
        res.end(source.media);
        return;
      }
      if(method==="GET" && ms!==undefined) {
        const f=await db.one(pool,"SELECT boxes,approved,rev,jpeg FROM frames WHERE id=$1 AND ms=$2",[id,ms]);
        if(!f) db.fail(404,"Khung hình đã bị xóa.");
        return {...f,jpeg:f.jpeg && Buffer.from(f.jpeg).toString("base64"),
          boxes:f.boxes.map(({feature,values,...box})=>box)};
      }
      if(method==="PUT" && ms!==undefined) {
        const data=await body(req);
        return transaction(c=>db.saveFrame(c,id,ms,data));
      }
    }
    if(method==="POST" && path==="/v1/train"){
      if(training) db.fail(409,"Đang huấn luyện. Hãy tải lại sau.");
      training=true;
      try {
        const data=await transaction(db.trainInput);
        const result=await fit(data);
        return await transaction(c=>db.storeCandidate(c,data.meta,result));
      } finally {training=false;}
    }
    if(method==="POST" && path==="/v1/publish"){
      const data=await body(req);
      return transaction(c=>db.publish(c,data));
    }
    db.fail(404,"Không tìm thấy chức năng.");
  }
  return createServer(async(req,res)=>{
    try {
      const result=await route(req,res);
      if(!res.writableEnded) res.writeHead(200,{"Content-Type":"application/json"}).end(JSON.stringify(result));
    } catch(e) {
      if (res.headersSent) return res.destroy();
      if(!e.status) console.error("API failure",e.code||e.name);
      res.writeHead(e.status||500,{"Content-Type":"application/json"}).end(JSON.stringify({
        error:e.status?e.message:"Máy chủ chưa xử lý được yêu cầu. Vui lòng thử lại."}));
    }
  });
}
module.exports=api;
if(require.main===module){
  const env=process.env;
  if(!env.DATABASE_URL) throw Error("Missing database");
  const pool=new Pool({connectionString:env.DATABASE_URL,max:5,connectionTimeoutMillis:10000});
  pool.on("error",e=>console.error("Postgres",e.code));
  const server=api(pool,env.ADMIN_SHA256,env.WEB_ORIGIN);
  db.init(pool).then(()=>{
    server.listen(Number(env.PORT||8080),"0.0.0.0",()=>console.log("SortLab ready"));
    process.once("SIGTERM",()=>server.close(()=>pool.end()));
  }).catch(e=>{console.error("Startup failed",e.code); process.exit(1);});
}
