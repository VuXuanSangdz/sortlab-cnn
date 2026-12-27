"use strict";

function hideCode(){
  $("colab-code").type="password";
  $("colab-code").value="";
  $("code-area").hidden=true;
  $("show-code").textContent="Hiện mã";
}
$("issue-code").onclick=()=>task(async()=>{
  if(dirty)throw Error("Hãy lưu nhãn đang chỉnh sửa trước khi tạo mã.");
  if(!confirm("Tạo mã cho phép Colab tải đặc trưng, điểm CNN và nhãn tập học, gửi lại một ứng viên và thu hồi mã cũ?"))return;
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
$("refresh-head").onclick=()=>task(async()=>{
  const previous=catalog.models[0]?.version;
  await reload();
  if(previous!==catalog.models[0]?.version)hideCode();
  msg("Đã tải kết quả mới nhất.");
  if(catalog.models.length)$("versions").scrollIntoView({block:"center"});
});
function renderCoverage(){
  const counts=materials.map((m,i)=>catalog.counts.find(c=>c.label===i)?.sources||0);
  $("coverage").replaceChildren(...materials.map((m,i)=>{
    const tag=el("span",m.name+" · "+counts[i]+" tệp",counts[i]>=2?"ready":"");
    tag.style.setProperty("--tint",m.color);return tag;
  }));
  const ready=counts.filter(c=>c>=2).length;
  $("issue-code").disabled=ready<2 || counts.includes(1);
  $("colab-ready").textContent=ready+"/7 nhóm có ít nhất hai tệp đã duyệt. "+
    ($("issue-code").disabled?"Bổ sung ảnh hoặc video độc lập cho các nhóm còn thiếu trước khi tạo mã.":"Studio sẽ kiểm tra cách chia theo tệp khi tạo mã.");
}
