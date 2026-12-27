"use strict";
const {randomBytes}=require("node:crypto");
const {onnx}=require("onnx-proto");
const {sha,one,check,fail,lock,capacity}=require("./store.cjs");
const {annotated}=require("./backup.cjs");

const classes=["metal_can","glass","organic","other","paper","plastic_bottle","other_plastic"];
const shape=[1,11,3549]; // 416 px, strides 8/16/32
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
async function issue(db) {
  const meta=await lock(db);
  const {split}=await annotated(db);
  if(split.error) fail(422,split.error);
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
async function grant(db,code,download=false) {
  const session=await one(db,"SELECT * FROM colab_session WHERE id=1 AND digest=$1 AND created > now() - interval '12 hours'"+
    (download?" AND created > now() - interval '30 minutes' AND candidate IS NULL":""),[sha(code)]);
  if(!session) fail(401,"Mã Colab đã hết hạn hoặc bị thu hồi. Tạo mã mới trong Studio.");
  const meta=await one(db,"SELECT * FROM studio WHERE id=1");
  if(!session.candidate) fresh(session,meta);
  return session;
}
function fresh(row,meta) {
  if(row.revision!==meta.revision||row.parent!==meta.detector||row.classifier!==meta.active)
    fail(409,"Dữ liệu hoặc mô hình gốc đã thay đổi. Cần tạo đợt huấn luyện mới.");
}
async function dataset(db,code) {
  await db.query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  await grant(db,code,true);
  const data=await annotated(db);
  if(data.split.error) fail(422,data.split.error);
  await db.query("UPDATE colab_session SET downloaded=true WHERE digest=$1",[sha(code)]);
  return data;
}
function verifyGraph(bytes) {
  let m;
  try { m=onnx.ModelProto.decode(bytes); } catch { fail(400,"Không đọc được ONNX."); }
  const g=m.graph;
  const dims=list=>list?.length===1 && list[0].type?.tensorType?.elemType===1 &&
    list[0].type.tensorType.shape?.dim.map(d=>Number(d.dimValue));
  check(equal(dims(g?.input),[1,3,416,416]) && equal(dims(g.output),shape),"Sai đầu vào hoặc đầu ra YOLO.");
  check(!m.functions?.length && !m.trainingInfo?.length && !g.sparseInitializer?.length &&
    g.node.length<1500 && g.node.some(n=>n.opType==="Conv"));
  const allowed=new Set(("Conv Sigmoid Mul Split Add Concat MaxPool Reshape Transpose MatMul Softmax Resize Slice Sub Div "+
    "Constant Shape Cast Gather Unsqueeze Squeeze Identity Expand Range Pow ConstantOfShape Equal Where Tile ReduceSum ReduceMax").split(" "));
  for(const n of g.node) {
    check(!n.domain && allowed.has(n.opType),"Toán tử không hỗ trợ trên trình duyệt.");
    for(const attr of n.attribute) {
      check(!attr.g && !attr.graphs.length && !attr.tensors.length && !attr.sparseTensor &&
        !attr.sparseTensors?.length);
      if(attr.t) tensor(attr.t);
    }
  }
  function tensor(t) {
    check(!t.dataLocation && !t.externalData?.length && t.dims.every(d=>Number(d)>=0 && Number(d)<=2000000) &&
      t.dims.reduce((p,d)=>p*Number(d),1)<=5000000,"Tensor không phù hợp.");
  }
  for(const t of g.initializer) tensor(t);
  const names=m.metadataProps.find(x=>x.key==="sortlab_classes");
  check(names?.value===JSON.stringify(classes),"Sai thứ tự 7 nhãn.");
}
function reportFor(data,raw,bytes) {
  let info;
  try{info=JSON.parse(raw);}catch{fail(400,"Thiếu báo cáo Colab.");}
  check(info && equal(info.classes,classes) && equal(info.shape,shape) && info.sha256===sha(bytes));
  const counts={};
  for(const side of ["train","val"]){
    const labels=Array(7).fill(0);
    for(const b of data.split[side]) labels[b.label]++;
    check(equal(info.counts?.[side],labels),"Số mẫu Colab không khớp với kho.");
    counts[side]=labels;
  }
  const report={classes,shape,counts,sha256:info.sha256};
  for(const k of ["mAP50","mAP50_95","precision","recall"]) {
    check(Number.isFinite(info[k]) && info[k]>=0 && info[k]<=1);
    report[k]=info[k];
  }
  return report;
}
async function receive(db,code,bytes,raw) {
  await lock(db);
  const session=await grant(db,code);
  check(session.downloaded,"Cần tải bộ dữ liệu của phiên huấn luyện này trước.");
  if(session.candidate) {
    const existing=await one(db,"SELECT version,digest FROM detectors WHERE version=$1",[session.candidate]);
    if(existing?.digest===sha(bytes))return {version:existing.version};
    fail(409,"Mã đã được dùng cho một ứng viên.");
  }
  const data=await annotated(db);
  if(data.split.error) fail(422,data.split.error);
  const report=reportFor(data,raw,bytes);
  await capacity(db,bytes.length);
  verifyGraph(bytes);
  const row=await one(db,"INSERT INTO detectors(revision,parent,classifier,digest,model,report) VALUES($1,$2,$3,$4,$5,$6) RETURNING version",
    [session.revision,session.parent,session.classifier,report.sha256,bytes,JSON.stringify(report)]);
  await db.query("UPDATE colab_session SET candidate=$1 WHERE id=1",[row.version]);
  return row;
}
async function active(db) {
  return one(db,"SELECT detector AS version,digest FROM studio LEFT JOIN detectors ON detector=version WHERE id=1");
}
async function binary(db,version,admin,res) {
  const row=await one(db,"SELECT model FROM detectors WHERE version=$1 AND ($2 OR released)",[version,admin]);
  if(!row) fail(404,"Chưa phát hành bộ phát hiện này.");
  res.writeHead(200,{"Content-Type":"application/octet-stream","Content-Disposition":"attachment"});
  res.end(row.model);
}

// Compare complete browser predictions to the same manually labelled images.
// Include every represented label first and bound the extra work on phones.
async function validation(db,version) {
  const meta=await one(db,"SELECT * FROM studio WHERE id=1");
  const row=await one(db,"SELECT revision,parent,classifier,report,digest FROM detectors WHERE version=$1",[version]);
  if(!row)fail(404,"Không có ứng viên này.");
  fresh(row,meta);
  const {frames}=await annotated(db);
  const eligible=frames.filter(f=>f.approved && f.split==="val");
  const selected=new Set();
  for(let c=0;c<7;c++){
    const f=eligible.find(f=>f.boxes.some(b=>b.label===c));
    if(f)selected.add(f);
  }
  for(const f of eligible){if(selected.size>=35) break; selected.add(f);}
  return {row,items:[...selected]};
}
function iou(a,b) {
  const area=r=>(r.right-r.left)*(r.bottom-r.top);
  const overlap=Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left))*
    Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
  return overlap/(area(a)+area(b)-overlap);
}
function score(items,results) {
  let predicted=0,total=0,matched=0,correct=0,sum=0;
  const byLabel=Array(7).fill(0);
  check(Array.isArray(results)&&results.length===items.length);
  items.forEach((item,i)=>{
    const boxes=results[i];
    check(Array.isArray(boxes)&&boxes.length<=200);
    const pairs=[];
    total+=item.boxes.length;
    predicted+=boxes.length;
    for(const b of boxes) {
      check(b && Number.isInteger(b.label) && b.label>=0 && b.label<7 && b.left<b.right && b.top<b.bottom &&
        [b.left,b.top,b.right,b.bottom].every(x=>Number.isFinite(x)&&x>=0&&x<=1));
      for(const ref of item.boxes) {
        const overlap=iou(b,ref);
        if(overlap>=0.5)pairs.push({ref,b,overlap});
      }
    }
    const used=new Set();
    for(const {ref,b,overlap} of pairs.sort((x,y)=>y.overlap-x.overlap)) {
      if(used.has(ref)||used.has(b))continue;
      used.add(ref);used.add(b);matched++;sum+=overlap;
      if(b.label===ref.label){correct++;byLabel[ref.label]++;}
    }
  });
  check(total>0);
  return {total,predicted,matched,correct,byLabel,boxF1:2*matched/(total+predicted),f1:2*correct/(total+predicted),iou:sum/total};
}
async function review(db,version,input) {
  await lock(db);
  const {row,items}=await validation(db,version);
  check(input.digest===row.digest && equal(input.images,items.map(f=>f.id+"-"+f.ms)));
  const before=score(items,input.before),after=score(items,input.after);
  const full=row.report.counts.val.every(n=>n>0) && row.report.counts.train.every(n=>n>0);
  const safe=full && after.f1>0 && after.f1>=before.f1 && after.boxF1>=before.boxF1 &&
    after.iou>=before.iou && (after.f1>before.f1 || after.iou>before.iou) &&
    after.byLabel.every((n,i)=>n>=before.byLabel[i]);
  const review={before,after,frames:items.length,safe,full};
  await db.query("UPDATE detectors SET review=$1 WHERE version=$2",[JSON.stringify(review),version]);
  return review;
}
async function publish(db,{version,active}) {
  const meta=await lock(db);
  if(meta.detector!==active) fail(409,"Cần tải lại phiên bản hiện tại.");
  check(Number.isInteger(version) && version>=0);
  if(version){
    const row=await one(db,"SELECT released,revision,parent,classifier,review FROM detectors WHERE version=$1",[version]);
    if(!row)fail(404,"Không tìm thấy phiên bản.");
    if(!row.released){
      fresh(row,meta);
      if(!row.review?.safe) fail(409,"Cần đánh giá đạt yêu cầu trước khi phát hành.");
      await db.query("UPDATE detectors SET released=true WHERE version=$1",[version]);
    }
  }
  await db.query("UPDATE studio SET detector=$1 WHERE id=1",[version]);
  return {version};
}
module.exports={issue,dataset,grant,receive,active,binary,validation,review,publish,score,classes};
