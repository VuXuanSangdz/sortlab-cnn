"use strict";
const $=id=>document.getElementById(id);
const canvas=$("photo"), video=$("clip"), surface=$("surface");
const mb=1024*1024;
let key="", catalog, file, url, ms=0, rev=0, imageData="", busy=false, dirty=false;
let boxes=[], selected=-1, mode="draw", drag=null, historyStack=[];
const displayDate=x=>new Date(x).toLocaleString("vi-VN");
const pct=x=>(x*100).toFixed(1)+"%";
const stamp=t=>(t/1000).toFixed(3)+" s";
const version=n=>n?"v"+n:"CNN thực địa v3";
const filePath=()=>"/files/"+file.id;
const framePath=()=>filePath()+"/frames/"+ms;
function msg(text,error=false) {
  $("notice").hidden=!text;
  $("notice").textContent=text;
  $("notice").classList.toggle("error",error);
}
function el(type,text,cls) {
  const node=document.createElement(type);
  if (text!==undefined) node.textContent=text;
  if (cls) node.className=cls;
  return node;
}
function button(text,fn,cls) {
  const node=el("button",text,cls);
  node.type="button";
  node.onclick=fn;
  return node;
}
async function task(run) {
  if(busy) return;
  busy=true;
  $("workspace").inert=$("login").inert=true;
  $("logout").disabled=true;
  try {await run();}
  catch(e){msg(e instanceof TypeError ? "Không thể kết nối hoặc đọc tệp. Kiểm tra mạng và thử lại." : e.message,true);}
  finally {busy=false; $("workspace").inert=$("login").inert=false; $("logout").disabled=false;}
}
function okToLeave(){return !dirty || confirm("Bỏ các chỉnh sửa chưa lưu?");}
window.addEventListener("beforeunload",e=>{
  if(dirty||busy){e.preventDefault();e.returnValue=true;}
});
async function request(path,method="GET",data,headers={},asBlob=false) {
  const body=data instanceof Blob?data:data===undefined?undefined:JSON.stringify(data);
  if(data!==undefined && !(data instanceof Blob)) headers["Content-Type"]="application/json";
  const options={method,headers:{Authorization:"Bearer "+key,...headers},body,cache:"no-store",redirect:"error"};
  let res;
  // Sleeping free instances can return a gateway error without CORS headers.
  // Only repeat idempotent reads, never a request that changes the dataset.
  const waits=method==="GET" && path==="/state" ? [0,2500,5000,10000,15000,20000] : [0];
  for (const delay of waits) {
    if(delay)await new Promise(done=>setTimeout(done,delay));
    try{res=await fetch(sortlabAPI+path,options);}
    catch(e){if(delay===waits.at(-1))throw e;continue;}
    if(![502,503,504].includes(res.status))break;
  }
  if(!res.ok) {
    const info=await res.json().catch(()=>({}));
    throw Error(info.error || "Yêu cầu thất bại ("+res.status+").");
  }
  return asBlob ? res.blob() : res.json();
}
function release() {
  video.pause();
  video.removeAttribute("src");
  video.load();
  if(url) URL.revokeObjectURL(url);
  url=null;
  file=null;
  dirty=false;
  imageData="";
  $("document").hidden=true;
  $("empty").hidden=false;
  $("annotation").hidden=true;
}
function summary(){
  const frames=catalog.files.flatMap(f=>f.frames.filter(x=>x.approved));
  $("file-count").textContent=catalog.files.length;
  $("frame-count").textContent=frames.length;
  $("box-count").textContent=frames.reduce((n,f)=>n+f.count,0);
  $("active-model").textContent=version(catalog.active);
  $("reset").disabled=!catalog.active;
  $("quota").textContent="Đã dùng khoảng "+(catalog.used/mb).toFixed(1)+" / "+catalog.limit/mb+
    " MB dành cho dữ liệu · PostgreSQL miễn phí 1 GB. Tải ZIP trước 01:24 ngày 26/01/2027 (giờ Việt Nam) để tránh mất dữ liệu.";
}
function library() {
  const q=$("filter").value.toLocaleLowerCase("vi");
  const list=catalog.files.filter(f=>f.name.toLocaleLowerCase("vi").includes(q));
  $("library").replaceChildren(...list.map(f=>{
    const item=button("",()=>task(async()=>{
      if(okToLeave()){ msg("Đang mở tệp…"); await openSource(f); msg(""); }
    }),f.id===file?.id?"chosen":"");
    const n=f.frames.filter(x=>x.approved).length;
    item.append(el("span",f.name),el("small",(f.mime.startsWith("video")?"Video":"Ảnh")+" · "+n+" đã duyệt · "+(f.frames.length-n)+" nháp"));
    return item;
  }));
  if (!list.length) $("library").append(el("p",q?"Không tìm thấy tệp.":"Kho chưa có tệp."));
}
async function reload(){
  catalog=await request("/state");
  if(file){
    const current=catalog.files.find(f=>f.id===file.id);
    if(current) file=current;
    else release();
  }
  summary(); library(); models(); timeline(); renderCoverage();
}
$("filter").oninput=library;
$("login").onsubmit=e=>{
  e.preventDefault();
  task(async()=>{
    key=$("password").value.trim();
    msg("Đang mở kho riêng… Máy chủ có thể cần khoảng một phút để khởi động.");
    await reload();
    $("password").value="";
    $("login").hidden=true;
    $("workspace").hidden=$("logout").hidden=false;
    msg("");
  });
};
$("logout").onclick=()=>{
  if (!okToLeave()) return;
  release(); key=""; location.reload();
};
$("refresh").onclick=()=>task(async()=>{
  if(!okToLeave()) return;
  release();
  await reload();msg("Đã cập nhật kho.");
});
function showTab(training){
  $("editor").hidden=training;
  $("training").hidden=!training;
  $("edit-tab").setAttribute("aria-pressed",String(!training));
  $("train-tab").setAttribute("aria-pressed",String(training));
  if(training) video.pause();
}
$("edit-tab").onclick=()=>showTab(false);
$("train-tab").onclick=()=>{ if(dirty) msg("Thay đổi chưa lưu sẽ chưa được dùng để huấn luyện.");showTab(true); };
$("add").onclick=$("pick").onclick=()=>{if(okToLeave()) $("files").click();};
async function decode(src) {
  const img=new Image();
  img.src=src;
  try { await img.decode(); } catch {throw Error("Không đọc được ảnh. Hãy dùng JPEG, PNG hoặc WebP.");}
  return img;
}
function raster(target,input) {
  const w=input.videoWidth||input.naturalWidth,h=input.videoHeight||input.naturalHeight;
  if(!w||!h) throw Error("Chưa có hình ảnh. Hãy đợi video tải xong.");
  const s=Math.min(1,1920/Math.max(w,h));
  target.width=Math.max(1,Math.round(w*s));target.height=Math.max(1,Math.round(h*s));
  const ctx=target.getContext("2d");
  ctx.fillStyle="white";ctx.fillRect(0,0,target.width,target.height);
  ctx.drawImage(input,0,0,target.width,target.height);
}
async function prepare(input) {
  if(input.size>24*mb) throw Error("Vượt 24 MB. Hãy cắt video ngắn hơn.");
  if (["image/jpeg","image/png","image/webp"].includes(input.type)) {
    const src=URL.createObjectURL(input), tmp=el("canvas");
    try { raster(tmp,await decode(src)); }
    finally { URL.revokeObjectURL(src); }
    return new Promise((resolve,reject)=>tmp.toBlob(b=>b?resolve(b):reject(Error("Không tạo được JPEG.")),"image/jpeg",0.93));
  }
  const type=/\.mov$/i.test(input.name)?"video/quicktime":/\.m(p4|4v)$/i.test(input.name)?"video/mp4":input.type;
  if(!["video/mp4","video/webm","video/quicktime"].includes(type)) throw Error("Định dạng chưa hỗ trợ.");
  return input.slice(0,input.size,type);
}
$("files").onchange=()=>task(async()=>{
  const files=Array.from($("files").files); $("files").value="";
  if(!files.length) return;
  let id, added=0, duplicates=0;
  const errors=[];
  for(const [i,input] of files.entries()){
    msg("Đang tải lên "+(i+1)+"/"+files.length+" · "+input.name);
    try{
      const data=await prepare(input);
      const filename=btoa(String.fromCharCode(...new TextEncoder().encode(input.name.slice(-180))));
      const uploaded=await request("/files","POST",data,{"X-File-Name":filename});
      id??=uploaded.id;
      if(uploaded.duplicate) duplicates++;else added++;
    }catch(e){errors.push(input.name+" · "+e.message);}
  }
  await reload();
  if(id){
    $("filter").value="";showTab(false);
    await openSource(catalog.files.find(x=>x.id===id));
  }
  msg(["Đã thêm "+added+" tệp · "+duplicates+" tệp trùng",...errors].join("\n"),!!errors.length);
});
async function openSource(source) {
  release();
  const blob=await request("/files/"+source.id,"GET",undefined,{},true);
  url=URL.createObjectURL(blob);
  file=source;
  $("empty").hidden=true;
  $("document").hidden=false;
  $("file-name").textContent=file.name;
  const movie=file.mime.startsWith("video");
  $("film").hidden=!movie;
  if(movie){
    video.src=url;
    video.onerror=()=>{if(file && video.hasAttribute("src")) msg("Trình duyệt chưa đọc được video này. Thử MP4 H.264.",true);};
    timeline();
    if(file.frames.length) await readFrame(file.frames[0].ms);
  } else {
    raster(canvas,await decode(url));
    if(file.frames.length) await readFrame(0);
    else startFrame(0,[],0,false);
  }
  library();
  if(matchMedia("(max-width:760px)").matches) $("document").scrollIntoView({block:"start"});
}
function timeline(){
  $("timeline").replaceChildren(...(file?.frames||[]).map(f=>button(
    stamp(f.ms)+(f.approved?" ✓":" · Nháp"),
    ()=>task(async()=>{if(okToLeave()){await readFrame(f.ms);msg("");}}),
    ms===f.ms&&!$("annotation").hidden?"chosen":"")));
}
async function readFrame(t){
  const saved=await request(filePath()+"/frames/"+t);
  if(saved.jpeg){
    video.pause();
    imageData=saved.jpeg;
    raster(canvas,await decode("data:image/jpeg;base64,"+imageData));
    if(video.readyState) video.currentTime=t/1000;
  }
  startFrame(t,saved.boxes,saved.rev,saved.approved);
}
function startFrame(t,items,r,approved){
  ms=t;rev=r;
  boxes=items;historyStack=[];selected=-1;dirty=false;
  $("annotation").hidden=false;
  $("stamp").textContent=file.mime.startsWith("video")?"Khung "+stamp(t):"Ảnh gốc";
  $("approval").textContent=approved?"Đã duyệt":rev?"Bản nháp":"Chưa lưu";
  $("remove-frame").disabled=!rev;
  surface.style.setProperty("--ratio",canvas.width/canvas.height);
  setMode("draw");timeline();
}
$("capture").onclick=()=>task(async()=>{
  if(!okToLeave()) return;
  video.pause();
  if (video.readyState<2 || video.seeking) throw Error("Chờ hình ảnh ổn định rồi thử lại.");
  const t=Math.round(video.currentTime*1000);
  if(file.frames.some(f=>f.ms===t)) return readFrame(t);
  raster(canvas,video);
  imageData=canvas.toDataURL("image/jpeg",0.93).split(",")[1];
  raster(canvas,await decode("data:image/jpeg;base64,"+imageData));
  startFrame(t,[],0,false);
  msg("Đã lấy khung hình. Khoanh từng vật và lưu trước khi chọn thời điểm khác.");
});
$("remove-file").onclick=()=>task(async()=>{
  if(!confirm("Xóa tệp "+file.name+" và tất cả khung đã gán nhãn trên máy chủ?")) return;
  await request(filePath(),"DELETE",{revision:catalog.revision});
  release();await reload();msg("Đã xóa tệp khỏi kho.");
});
$("remove-frame").onclick=()=>task(async()=>{
  if(!confirm("Xóa các nhãn đã lưu của khung này?")) return;
  await request(framePath(),"DELETE",{revision:catalog.revision});
  startFrame(ms,[],0,false);await reload();msg("Đã xóa nhãn.");
});

// Box coordinates always reference the stored raster, regardless of phone rotation.
$("category").replaceChildren(...materials.map((m,i)=>new Option(m.name,String(i))));
function setMode(next){
  mode=next;
  if(mode==="draw" || selected>=boxes.length) selected=-1;
  $("draw").setAttribute("aria-pressed",String(mode==="draw"));
  $("move").setAttribute("aria-pressed",String(mode==="move"));
  $("hint").textContent=mode==="draw"?"Chọn loại rác rồi kéo một đường chéo bao quanh vật. Có thể vẽ chồng lên khung khác.":
    "Chọn khung hoặc tên bên dưới để đổi nhãn. Kéo khung để di chuyển, kéo các góc để đổi kích thước.";
  render();
}
function choose(i){
  selected=i;
  $("category").value=String(boxes[i].label);
  setMode("move");
}
function remember(previous=boxes){
  historyStack.push(previous.map(b=>({...b})));
  if(historyStack.length>40) historyStack.shift();
  $("approval").textContent="Có thay đổi";
  dirty=true;
}
function regions(){
  $("regions").replaceChildren(...boxes.map((b,i)=>{
    const material=materials[b.label];
    const r=el("div",undefined,"region"+(i===selected?" selected":""));
    r.dataset.index=i;
    r.style.setProperty("--tint",material.color);
    Object.assign(r.style,{left:b.left*100+"%",top:b.top*100+"%",width:(b.right-b.left)*100+"%",height:(b.bottom-b.top)*100+"%"});
    r.append(el("span",(i+1)+". "+material.name));
    if(i===selected && mode==="move") for(const corner of ["lt","lb","rt","rb"]){
      const handle=el("i",undefined,"handle");
      handle.style.left=corner[0]==="l"?"0":"100%";
      handle.style.top=corner[1]==="t"?"0":"100%";
      handle.dataset.corner=corner;
      r.append(handle);
    }
    return r;
  }));
}
function render(){
  regions();
  $("objects").replaceChildren(...boxes.flatMap((b,i)=>{
    const item=button((i+1)+". "+materials[b.label].name,()=>choose(i),"chip"+(i===selected?" chosen":""));
    item.style.setProperty("--tint",materials[b.label].color);
    const del=button("×",()=>{remember();boxes.splice(i,1);setMode("draw");},"danger");
    del.setAttribute("aria-label","Xóa vật "+(i+1));
    return [item,del];
  }));
  $("undo").disabled=!historyStack.length;
  $("accept").disabled=$("draft").disabled=boxes.length===0;
}
$("draw").onclick=()=>setMode("draw");
$("move").onclick=()=>setMode("move");
$("category").onchange=()=>{
  if(selected<0 || mode!=="move")return;
  remember();boxes[selected].label=Number($("category").value);render();
};
$("undo").onclick=()=>{
  boxes=historyStack.pop();dirty=true;
  $("approval").textContent="Có thay đổi";setMode("draw");
};
const clamp=(v,l=0,h=1)=>Math.max(l,Math.min(h,v));
function point(e){
  const r=surface.getBoundingClientRect();
  return {x:clamp((e.clientX-r.left)/r.width),y:clamp((e.clientY-r.top)/r.height)};
}
surface.onpointerdown=e=>{
  if (busy || drag || !e.isPrimary || e.button!==0)return;
  const {x,y}=point(e),snapshot=boxes.map(b=>({...b}));
  const corner=e.target.dataset.corner;
  if(mode==="draw"){
    if(boxes.length>=60)return msg("Tối đa 60 vùng.",true);
    selected=boxes.length;
    boxes.push({left:x,right:x,top:y,bottom:y,label:Number($("category").value)});
  } else {
    const region=e.target.closest(".region");
    if(!region)return;
    choose(Number(region.dataset.index));
  }
  drag={x,y,corner,snapshot,pointer:e.pointerId};
  surface.setPointerCapture(e.pointerId);
};
surface.onpointermove=e=>{
  if(!drag || e.pointerId!==drag.pointer)return;
  const {x,y}=point(e),b=boxes[selected];
  if(mode==="draw"){
    b.left=Math.min(drag.x,x);b.right=Math.max(drag.x,x);
    b.top=Math.min(drag.y,y);b.bottom=Math.max(drag.y,y);
  } else if(drag.corner){
    if(drag.corner[0]==="l")b.left=clamp(Math.min(x,b.right-0.01));else b.right=clamp(Math.max(x,b.left+0.01));
    if(drag.corner[1]==="t")b.top=clamp(Math.min(y,b.bottom-0.01));else b.bottom=clamp(Math.max(y,b.top+0.01));
  } else {
    const old=drag.snapshot[selected];
    const dx=clamp(x-drag.x,-old.left,1-old.right),dy=clamp(y-drag.y,-old.top,1-old.bottom);
    b.left=old.left+dx;b.right=old.right+dx;b.top=old.top+dy;b.bottom=old.bottom+dy;
  }
  regions();
};
function end(e){
  if(!drag || e.pointerId!==drag.pointer)return;
  const b=boxes[selected],before=drag.snapshot;
  if(e.type!=="pointerup" || b.right-b.left<0.009 || b.bottom-b.top<0.009){
    boxes=before;
    if(mode==="draw") selected=-1;
  } else if(JSON.stringify(boxes)!==JSON.stringify(before))remember(before);
  drag=null;
  render();
}
surface.onpointerup=surface.onpointercancel=surface.onlostpointercapture=end;

const sessions={}, crop=el("canvas"), detection=el("canvas");
crop.width=crop.height=224;
const cropContext=crop.getContext("2d",{willReadFrequently:true});
async function model(name){
  if(!sessions[name]){
    ort.env.wasm.numThreads=1;
    ort.env.wasm.proxy=typeof Worker==="function";
    ort.env.wasm.wasmPaths=new URL("assets/",document.baseURI).href;
    sessions[name]=ort.InferenceSession.create("assets/"+name+".onnx",{executionProviders:["wasm"]})
      .catch(()=>{delete sessions[name];throw Error("Không tải được CNN. Kiểm tra mạng và thử lại.");});
  }
  return sessions[name];
}
$("suggest").onclick=()=>task(async()=>{
  if(boxes.length && !confirm("Thay các khung đang sửa bằng gợi ý AI? Bạn có thể hoàn tác."))return;
  msg("Đang tìm vật trong ảnh…");
  const classifier=await model("mobilenet-field-v3");
  const detector=await model("v3-localizer");
  const candidates=await detectObjects({classifier,detector},canvas,detection.getContext("2d"),cropContext,()=>true);
  if(!candidates.length) return msg("AI chưa tìm thấy vật. Hãy tự vẽ khung.");
  remember();
  boxes=candidates.slice(0,60).map(({index,left,right,top,bottom})=>({label:index,left,right,top,bottom}));
  choose(0);msg("Kiểm tra từng gợi ý, sửa nhãn và thêm vật bị bỏ sót trước khi duyệt.");
});
async function save(approved){
  msg("Đang chuẩn bị dữ liệu…");
  const cnn=await model("mobilenet-field-v3"),features=[];
  for(const [i,b] of boxes.entries()){
    msg("Trích xuất đặc trưng CNN cho vật "+(i+1)+"/"+boxes.length+"…");
    const output=await cnn.run(cnnInputs(cnn,materialTensor(cropContext,canvas,b)));
    const raw=output.sortlab_features.data;
    const norm=Math.sqrt(raw.reduce((s,v)=>s+v*v,0));
    if(!norm || raw.length!==SortHead.width)throw Error("Vùng quá ít chi tiết. Hãy chỉnh lại khung.");
    const feature=Array.from(raw,v=>Number((v/norm).toFixed(7)));
    features.push({...b,feature,values:Array.from(output[cnn.outputNames[0]].data)});
  }
  const result=await request(framePath(),"PUT",{boxes:features,rev,approved,jpeg:imageData});
  startFrame(ms,boxes,result.rev,approved);
  await reload();
  msg(approved?"Đã lưu và duyệt "+boxes.length+" vật. Có thể huấn luyện khi đủ dữ liệu.":"Đã lưu nháp trên máy chủ.");
}
$("accept").onclick=()=>task(()=>save(true));
$("draft").onclick=()=>task(()=>save(false));
function publish(n){
  if(!confirm("Dùng "+version(n)+" cho tất cả thiết bị?"))return;
  task(async()=>{
    await request("/publish","POST",{version:n,active:catalog.active});
    await reload(); msg("Đã phát hành "+version(n)+". Trang nhận dạng sẽ tự đồng bộ.");
  });
}
function models(){
  const list=$("versions");
  list.replaceChildren();
  if(!catalog.models.length)list.append(el("p","Chưa có phiên bản huấn luyện. Các thiết bị đang dùng CNN thực địa v3."));
  for(const model of catalog.models){
    const {version:v,metrics:m}=model;
    const current=catalog.active===v, stale=catalog.revision!==model.revision||catalog.active!==model.parent;
    const canRelease=model.released||(!stale && m.safe);
    const block=el("article");
    block.append(el("strong","v"+v+" · "+(m.source || "Studio")+" · "+displayDate(model.created)),
      el("p",m.sources+" tệp · "+m.train+" vật để học · "+m.val+" vật để kiểm tra"),
      el("p","Đúng nhãn ("+version(model.parent)+" → v"+v+") "+pct(m.before.accuracy)+" → "+pct(m.after.accuracy)+
        " · Sai số log "+m.before.loss.toFixed(3)+" → "+m.after.loss.toFixed(3)));
    const details=el("details"); details.append(el("summary","Kết quả từng loại trên tập kiểm tra"));
    m.after.total.forEach((n,i)=>{
      if(n)details.append(el("p",materials[i].name+" · "+m.before.correct[i]+"/"+n+" → "+m.after.correct[i]+"/"+n));
    });
    block.append(details);
    if(!current && canRelease)block.append(button(model.released?"Dùng lại phiên bản này":"Phát hành cho mọi thiết bị",()=>publish(v),"primary"));
    else block.append(el("span",current?"Đang dùng":!m.safe?"Chưa cải thiện đủ để phát hành":"Đã có thay đổi, cần huấn luyện lại","pill"));
    list.append(block);
  }
}
$("reset").onclick=()=>publish(0);
$("train").onclick=()=>task(async()=>{
  if(dirty)throw Error("Hãy lưu chỉnh sửa trước khi huấn luyện.");
  msg("Đang huấn luyện trên máy chủ và đánh giá trên các tệp tách riêng…");
  const result=await request("/train","POST",{});
  await reload();msg("Đã tạo v"+result.version+". "+(result.metrics.safe?"Đã đạt điều kiện. Xem kết quả trước khi phát hành.":"Chưa đạt điều kiện phát hành. Giữ nguyên mô hình đang dùng."));
});
$("backup").onclick=()=>task(async()=>{
  msg("Đang tải bản sao riêng tư. Hãy giữ tệp ZIP ở nơi an toàn.");
  const blob=await request("/backup","GET",undefined,{},true);
  const href=URL.createObjectURL(blob);
  const link=el("a");
  link.href=href;link.download="SortLab-"+new Date().toISOString().slice(0,10)+".zip";
  document.body.append(link);link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(href),60000);
  msg("Đã tạo bản sao ZIP. Hãy kiểm tra tệp trong thư mục tải về.");
});
