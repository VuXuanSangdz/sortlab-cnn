"use strict";

const detectorName=v=>v?"YOLO v"+v:"YOLO gốc";
const reviewPath=v=>"/detectors/"+v+"/review";
let cachedStudio=null;
let cachedVersion=0;

async function studioDetector() {
  const meta=catalog.detectors.find(d=>d.version===catalog.detector);
  if(!meta) return model("detector");
  if(!cachedStudio || cachedVersion!==meta.version) {
    const session=await DetectorHub.open(meta);
    if(cachedStudio) await cachedStudio.release();
    cachedStudio=session;
    cachedVersion=meta.version;
  }
  return cachedStudio;
}
function hideCode(){
  $("colab-code").type="password";
  $("colab-code").value="";
  $("code-area").hidden=true;
  $("show-code").textContent="Hiện mã";
}
$("issue-code").onclick=()=>task(async()=>{
  if(dirty)throw Error("Hãy lưu nhãn đang chỉnh sửa trước khi tạo mã.");
  if(!confirm("Tạo mã cho phép Colab tải ảnh và nhãn đã duyệt, gửi lại một ứng viên và thu hồi mã cũ?"))return;
  const issued=await request("/colab","POST",{});
  hideCode();
  $("colab-code").value=issued.code;
  $("code-area").hidden=false;
  const start=Date.parse(issued.created);
  $("valid-until").textContent="Tải dữ liệu trước "+displayDate(start+1800000)+". Gửi kết quả trước "+displayDate(start+43200000)+".";
  msg("Đã chia "+issued.train+" vật để học và "+issued.val+" vật để kiểm tra. Sao chép mã rồi mở Colab.");
});
$("copy-code").onclick=async()=>{
  try{await navigator.clipboard.writeText($("colab-code").value);msg("Đã sao chép mã phiên. Hãy dán vào ô nhập ẩn của Colab.");}
  catch{msg("Không tự sao chép được. Bấm Hiện mã và sao chép thủ công.",true);}
};
$("show-code").onclick=()=>{
  const hidden=$("colab-code").type==="password";
  $("colab-code").type=hidden?"text":"password";
  $("show-code").textContent=hidden?"Ẩn mã":"Hiện mã";
};
$("revoke-code").onclick=()=>task(async()=>{
  if(!confirm("Thu hồi mã đang dùng? Phiên Colab chưa hoàn thành sẽ không thể gửi ứng viên."))return;
  await request("/colab","DELETE");
  hideCode();msg("Đã thu hồi mã.");
});
$("refresh-yolo").onclick=()=>task(async()=>{
  const previous=catalog.detectors[0]?.version;
  await reload();
  if(previous!==catalog.detectors[0]?.version)hideCode();
  msg("Đã tải kết quả mới nhất.");
  if(catalog.detectors.length)$("detector-list").scrollIntoView({block:"center"});
});
$("reset-yolo").onclick=()=>publishDetector(0);
function publishDetector(version){
  if(!confirm("Dùng "+detectorName(version)+" cho tất cả thiết bị?"))return;
  task(async()=>{
    await request("/detectors/publish","POST",{version,active:catalog.detector});
    await reload();
    msg("Đã phát hành "+detectorName(version)+". Trang nhận dạng sẽ tự cập nhật.");
  });
}
async function compareDetector(candidate) {
  if(dirty)throw Error("Hãy lưu chỉnh sửa trước khi kiểm tra.");
  msg("Đang tải hai mô hình. Hãy giữ trang này mở…");
  const path=reviewPath(candidate.version);
  const items=await request(path);
  await SortCloud.sync(()=>{});
  if(SortCloud.version!==candidate.classifier)throw Error("Chưa đồng bộ được bộ phân loại. Hãy tải lại kho.");
  const classifier=await model("material-features-v1");
  const baseline=await studioDetector();
  const blob=await request("/detectors/"+candidate.version+".onnx","GET",undefined,{},true);
  const test=await DetectorHub.open(candidate,blob);
  const photo=el("canvas"),ctx=el("canvas").getContext("2d",{willReadFrequently:true});
  const result={digest:candidate.digest,images:[],before:[],after:[]};
  // Evaluate the exact deployed preprocessing, label fusion and NMS, without
  // personal examples or cross-image motion tracking. Never alter the editor.
  async function predict(detector) {
    const found=await detectObjects({classifier,detector},photo,ctx,cropContext,()=>true);
    return found.map(({left,right,top,bottom,index})=>({left,right,top,bottom,label:index}));
  }
  try{
    for(const [i,{id,ms}] of items.entries()){
      msg("Đang so sánh "+(i+1)+" / "+items.length+" ảnh kiểm tra…");
      const source=catalog.files.find(f=>f.id===id);
      if(!source)throw Error("Dữ liệu đã thay đổi. Hãy tải lại.");
      const isVideo=source.mime.startsWith("video");
      const src=isVideo?"data:image/jpeg;base64,"+(await request("/files/"+id+"/frames/"+ms)).jpeg:
        URL.createObjectURL(await request("/files/"+id,"GET",undefined,{},true));
      try{
        const image=await decode(src);
        const scale=Math.min(1,960/Math.max(image.width,image.height));
        photo.width=Math.max(1,Math.round(image.width*scale));
        photo.height=Math.max(1,Math.round(image.height*scale));
        photo.getContext("2d").drawImage(image,0,0,photo.width,photo.height);
      }finally{if(!isVideo)URL.revokeObjectURL(src);}
      result.images.push(id+"-"+ms);
      result.before.push(await predict(baseline));
      result.after.push(await predict(test));
    }
  }finally{await test.release();}
  const evaluated=await request(path,"POST",result);
  await reload();
  msg(evaluated.safe?"Đã đạt điều kiện so sánh. Kiểm tra chỉ số trước khi phát hành.":"Bản mới chưa đạt điều kiện. Đã giữ nguyên YOLO đang dùng.");
}
function renderDetectors(){
  $("yolo-active").textContent="Đang dùng · "+detectorName(catalog.detector);
  $("reset-yolo").disabled=!catalog.detector;
  const counts=materials.map((m,i)=>catalog.counts.find(c=>c.label===i)?.sources||0);
  $("coverage").replaceChildren(...materials.map((m,i)=>{
    const tag=el("span",m.name+" · "+counts[i]+" tệp",counts[i]>=2?"ready":"");
    tag.style.setProperty("--tint",m.color);return tag;
  }));
  const ready=counts.filter(c=>c>=2).length;
  $("issue-code").disabled=ready<2 || counts.includes(1);
  $("colab-ready").textContent=ready+"/7 nhóm có ít nhất hai tệp đã duyệt. "+
    ($("issue-code").disabled?"Bổ sung ảnh hoặc video độc lập cho các nhóm còn thiếu trước khi tạo mã.":"Studio sẽ kiểm tra cách chia theo tệp khi tạo mã.");
  const list=$("detector-list");list.replaceChildren();
  for(const d of catalog.detectors){
    const a=el("article"),r=d.report,review=d.review;
    const stale=d.revision!==catalog.revision || d.parent!==catalog.detector || d.classifier!==catalog.active;
    const current=catalog.detector===d.version;
    a.append(el("strong",detectorName(d.version)+" · "+displayDate(d.created)),
      el("p","Colab · mAP50 "+pct(r.mAP50)+" · mAP50–95 "+pct(r.mAP50_95)+" · Precision "+pct(r.precision)+" · Recall "+pct(r.recall)));
    if(review){
      const {before:b,after:n}=review;
      const line=el("div",undefined,"comparison");
      line.append(el("b",detectorName(d.parent)+" → "+detectorName(d.version)+" · "+review.frames+" ảnh, "+n.total+" vật"),
        el("p","F1 đúng khung và nhãn "+pct(b.f1)+" → "+pct(n.f1)),
        el("p","F1 vị trí "+pct(b.boxF1)+" → "+pct(n.boxF1)+" · IoU trung bình "+pct(b.iou)+" → "+pct(n.iou)),
        el("small","Ghép từng vật khi IoU ≥ 0,5. Vật bị bỏ sót được tính IoU bằng 0. Đây là kết quả trên ảnh kiểm tra, chưa đo độ bám khi di chuyển."));
      a.append(line);
    }
    const actions=el("div",undefined,"actions");
    if(current)actions.append(el("span","Đang dùng","pill"));
    else if(d.released)actions.append(button("Dùng lại bản này",()=>publishDetector(d.version)));
    else {
      if(stale) a.append(el("p","Dữ liệu hoặc mô hình gốc đã đổi. Cần huấn luyện lại."));
      else{
        if(review?.safe)actions.append(button("Phát hành cho mọi thiết bị",()=>publishDetector(d.version),"primary"));
        else if(review)a.append(el("p",review.full?"Chưa cải thiện đủ. Giữ bản đang dùng.":"Thiếu nhóm trong tập học hoặc kiểm tra. Cần đủ bảy nhóm trước khi phát hành."));
        actions.append(button("So sánh trên ảnh kiểm tra",()=>task(()=>compareDetector(d)),review?"":"primary"));
      }
      actions.append(button("Xóa ứng viên",()=>task(async()=>{
        if(!confirm("Xóa vĩnh viễn ứng viên chưa phát hành này?"))return;
        await request("/detectors/"+d.version+".onnx","DELETE");await reload();msg("Đã xóa ứng viên.");
      }),"danger"));
    }
    a.append(actions);list.append(a);
  }
}
