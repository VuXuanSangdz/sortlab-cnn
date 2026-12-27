"use strict";

const materials = [
  { name: "Lon kim loại", color: "#ffcb3e" },
  { name: "Thủy tinh", color: "#18d2ce" },
  { name: "Hữu cơ", color: "#41db7a" },
  { name: "Rác khác", color: "#b58aff" },
  { name: "Giấy", color: "#ff9140" },
  { name: "Chai nhựa", color: "#459aff" },
  { name: "Nhựa khác", color: "#ff657d" }
];

// Google Mobile Object Localizer (MobileNetV2). The ONNX graph scales
// RGB samples internally. Feed it raw pixel levels in NCHW order.
const searchViews = [
  [0,0,1,1], [.17,.17,.66,.66],
  [0,0,.65,.65], [.35,0,.65,.65], [0,.35,.65,.65], [.35,.35,.65,.65],
  [0,0,.62,1], [.38,0,.62,1], [0,0,1,.62], [0,.38,1,.62],
  [.25,0,.5,.5],[.25,.5,.5,.5],[0,.25,.5,.5],[.5,.25,.5,.5]
];

function localizerTensor(context,frame,[x,y,w,h]) {
  const n=192, plane=n*n;
  if (context.canvas.width!==n || context.canvas.height!==n) context.canvas.width=context.canvas.height=n;
  context.drawImage(frame,x*frame.width,y*frame.height,w*frame.width,h*frame.height,0,0,n,n);
  const input=context.getImageData(0,0,n,n).data, colors=new Float32Array(3*plane);
  for(let i=0;i<plane;i++) {
    colors[i]=input[4*i];
    colors[i+plane]=input[4*i+1];
    colors[i+2*plane]=input[4*i+2];
  }
  return new ort.Tensor("float32",colors,[1,3,n,n]);
}

// A crop that ends at an artificial edge can show part of a larger
// object. Only the original image boundaries allow truncated objects.
function remap(box, [x,y,w,h], view, edge=.03, minimum=.155) {
  const {left,top,right,bottom,confidence}=box;
  if (confidence<minimum || (x>0&&left<edge) || (y>0&&top<edge) ||
      (x+w<.999 && right>1-edge) || (y+h<.999 && bottom>1-edge)) return null;
  const area=(right-left)*(bottom-top)*w*h;
  if (area<0.003 || (view && area>.76*w*h)) return null;
  return {left:x+left*w,top:y+top*h,right:x+right*w,bottom:y+bottom*h,confidence,view,area};
}

// Bilinear pooling over the inner half of a proposal avoids adjacent objects.
function poolRegion(map,b,[x,y,w,h]){
  let logit=0;
  for(const u of [.25,.5,.75])for(const v of [.25,.5,.75]){
    const X=Math.max(0,Math.min(11,(b.left+u*(b.right-b.left)-x)*12/w-.5));
    const Y=Math.max(0,Math.min(11,(b.top+v*(b.bottom-b.top)-y)*12/h-.5));
    const a=Math.floor(X),c=Math.floor(Y);
    for(let i=a;i<=Math.min(11,a+1);i++)for(let j=c;j<=Math.min(11,c+1);j++){
      const weight=(1-Math.abs(i-X))*(1-Math.abs(j-Y))/9;
      logit+=weight*map[j*12+i];
    }
  }
  if(!Number.isFinite(logit)) throw Error('Sai điểm CNN định vị.');
  return 1/(1+Math.exp(-logit));
}

function decodeProposals(localizer, output, index, spatial=false, training=false) {
  const map=output.region_logits?.data;
  if(spatial && !training && map?.length!==144) throw Error("Thiếu bản đồ CNN định vị.");
  const minimum=spatial ? .075 : .155;
  const [boxes,,scores,count]=localizer.outputNames.map(name=>output[name]?.data);
  if (count?.length!==1 || !Number.isInteger(count[0]) || count[0]<0 ||
      scores?.length!==100 || boxes?.length!==400 || count[0]>100) {
    throw Error("Đầu ra của CNN định vị không hợp lệ.");
  }
  const items=[];
  for (let i=0;i<count[0] && items.length<16;i++) {
    const confidence=scores[i];
    if (!Number.isFinite(confidence) || confidence<minimum || confidence>1) continue;
    const bounds=boxes.subarray(i*4,i*4+4);
    if (!bounds.every(Number.isFinite)) continue;
    const [top,left,bottom,right]=bounds.map(v=>Math.min(1,Math.max(0,v)));
    if (right-left<.03 || bottom-top<.03) continue;
    const box=remap({left,top,right,bottom,confidence},searchViews[index],index,spatial ? .012 : .03,minimum);
    if (box && spatial && !training) box.region=poolRegion(map,box,searchViews[index]);
    if (box) items.push(box);
  }
  return items;
}

function overlap(a,b) {
  return Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left)) *
         Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
}
function boxIoU(a,b) {
  const inter=overlap(a,b);
  return inter/(a.area+b.area-inter);
}
function combineViews(proposals, threshold=0.32, tileThreshold=0.42, support=0.20) {
  // Associate proposals for one object, allowing only one prediction per view.
  const groups=[];
  for (const p of proposals.sort((a,b)=>b.confidence-a.confidence)){
    let best=null, affinity=0.48;
    for (const group of groups){
      // A tight child can have high IoU with a larger parent enclosing
      // several objects. Compare scales before fusing positions.
      const area=group[0].area;
      if (Math.min(area,p.area) < .68*Math.max(area,p.area)) continue;
      const value=boxIoU(group[0],p);
      if (value>affinity){best=group;affinity=value;}
    }
    if (!best) groups.push([p]);
    else if (!best.some(item=>item.view===p.view)) best.push(p);
  }
  const candidates=[];
  for (const group of groups) {
    const top=group[0], full=group.some(p=>p.view===0);
    const high=top.confidence, second=group[1]?.confidence||0;
    const rank=high + 0.25*second;
    const strong = high>=(full?threshold:tileThreshold) || second>=support;
    if (!strong && (!full || high < .18)) continue;
    const box={...top,rank,strong};
    const sum=group.reduce((s,p)=>s+p.confidence**2,0);
    for(const k of ["left","top","right","bottom"])
      box[k]=Math.min(1,group.reduce((s,p)=>s+p.confidence**2*p[k],0)/sum);
    box.area=(box.right-box.left)*(box.bottom-box.top);
    candidates.push(box);
  }
  // A high confidence region may span two touching objects. Only replace
  // it if both children are sufficiently distinct and occupy the parent.
  for(const obj of candidates) {
    if (!obj.strong) continue;
    const children=candidates.filter(c=>c!==obj && c.area<obj.area*.8 && c.area>obj.area*.16 &&
      overlap(c,obj)>.72*c.area);
    for(const a of children) for(const b of children){
      if (a===b) continue;
      const shared=overlap(a,b);
      if(shared > .45*Math.min(a.area,b.area) || a.area+b.area-shared<.64*obj.area ||
         Math.max(a.rank,b.rank)<.265) continue;
      obj.merged=true;
      a.part=b.part=true;
    }
  }
  const kept=[];
  for(const obj of candidates.sort((a,b)=>b.rank-a.rank)) {
    if(obj.merged || !(obj.strong || obj.part)) continue;
    if(kept.some(a=>boxIoU(a,obj)>.4 || overlap(a,obj)>.72*Math.min(a.area,obj.area))) continue;
    kept.push(obj);
  }
  return kept;
}

// One fixed snapshot for all views. Cancel the remaining work when the
// user seeks, switches mode or changes the source. Never queue frames.
async function locateRegions(detector, context, frame, isCurrent, detailed, recover=false) {
  const scan=async(index,spatial)=>{
    const input=localizerTensor(context,frame,searchViews[index]);
    const output=await detector.run({[detector.inputNames[0]]:input});
    return decodeProposals(detector,output,index,spatial);
  };
  if (!isCurrent()) return [];
  const proposals=await scan(0,recover);
  // Use the first pass to decide scale, keeping the same 6/10 pass budget.
  const close=proposals.filter(b=>b.area>=.075 && b.confidence>=.20);
  const large=close.some(b=>b.confidence>=.42) &&
    (close.length>=2 || close[0].area>=.16 || close[0].confidence>=.72);
  const spatial=recover && !large;
  const rest=detailed ? [1,2,3,4,5,6,7,8,9] : spatial ? [1,10,11,12,13] : [1,2,3,4,5];
  for(const index of rest){
    if(!isCurrent()) return [];
    proposals.push(...await scan(index,spatial));
  }
  if (!recover) return combineViews(proposals);
  if (!spatial) return closeRegions(proposals.filter(b=>b.confidence>=.155),detailed);
  const regions=combineViews(proposals.filter(b=>b.confidence>=.12),.15,.17,.125);
  for(const box of regions) box.priority=box.region+.55*Math.min(box.rank,.7);
  // Ten tiles yield more incidental fragments than the standard six views.
  const selected=regions.filter(b=>b.priority>=.65 && (!detailed || b.rank>=.19))
    .sort((a,b)=>b.priority-a.priority).slice(0,8);
  for(const b of selected){
    b.spatial=true;
    b.crowded=selected.some(a=>a!==b && Math.min(a.right,b.right)-Math.max(a.left,b.left)>=-.025 &&
      Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>=-.025);
  }
  return selected;
}

function closeRegions(proposals,detailed){
  const primary=combineViews(proposals);

  // Reconsider borderline proposals from the same CNN passes. The two
  // thresholds affect selection only, so fused coordinates are identical.
  const expanded=combineViews(proposals,.20,.24,.165);
  let remaining=detailed ? 3 : 2;
  return expanded.filter(b=>{
    if (primary.some(a=>a.left===b.left && a.top===b.top &&
      a.right===b.right && a.bottom===b.bottom)) return true;
    if (remaining===0) return false;
    remaining--;
    return true;
  });
}

function materialTensor(context, frame, box) {
  const x = box.left * frame.width;
  const y = box.top * frame.height;
  const w = (box.right - box.left) * frame.width;
  const h = (box.bottom - box.top) * frame.height;
  context.drawImage(frame, x, y, w, h, 0, 0, 224, 224);
  const rgba = context.getImageData(0, 0, 224, 224).data;
  const rgb = new Float32Array(224 * 224 * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i] / 127.5 - 1;
    rgb[j + 1] = rgba[i + 1] / 127.5 - 1;
    rgb[j + 2] = rgba[i + 2] / 127.5 - 1;
  }
  return new ort.Tensor("float32", rgb, [1, 224, 224, 3]);
}

// Prefer a box under the target. Distances use image pixels so portrait and
// landscape video select the visually closest center, even at the edges.
function selectBoxes(boxes, target, frame) {
  if (!target || boxes.length < 2) return boxes;
  const hits = boxes.filter(box => target.x >= box.left && target.x <= box.right &&
    target.y >= box.top && target.y <= box.bottom);
  const candidates = hits.length ? hits : boxes;
  function distance(box) {
    const dx = ((box.left + box.right) / 2 - target.x) * frame.width;
    const dy = ((box.top + box.bottom) / 2 - target.y) * frame.height;
    return dx * dx + dy * dy;
  }
  return [candidates.reduce((best, box) => distance(box) < distance(best) ? box : best)];
}

function cnnInputs(classifier, crop, weights = null) {
  return {
    [classifier.inputNames[0]]: crop,
    sortlab_weights: new ort.Tensor("float32", weights ? Float32Array.from(weights) : new Float32Array(8960), [7,1280])
  };
}

// The two heads share one forward pass. A deliberate single-object tap and
// the original iAny comparison keep their unfiltered proposals.
function keepRegion(quality, rank, score, region, gap=score, crowded=false, repeated=false) {
  if (!Number.isFinite(quality) || quality<0 || quality>1) throw Error("Sai điểm lọc nền CNN.");
  // This gate never changes the CNN label or the seven Softmax scores.
  const allowance=repeated ? .05 : 0;
  if (region===null) return .5*quality+.25*Math.min(.75,rank)+.25*score>=.56-allowance;
  if (!Number.isFinite(region) || region<0 || region>1) throw Error("Sai điểm vùng.");
  const support=.30*quality+.30*region+.10*Math.min(.75,rank)+.10*score+.20*gap;
  // High spatial agreement can confirm the object even when two material
  // scores are almost tied. Preserve the box and abstain on the label.
  if (region>=.90 && rank>=.45 && quality>=.5) return true;
  return gap>=.04 && support>=(crowded ? .54 : .56)-allowance;
}

function samePosition(box,p){
  const intersection=overlap(box,p);
  const union=box.area+(p.right-p.left)*(p.bottom-p.top)-intersection;
  return intersection>.50*union;
}

// Only the seven-way Softmax of the classification CNN determines the label.
async function detectObjects({detector, classifier}, frame, detectorContext, materialContext, isCurrent, target = null, detailed = false, recent = []) {
  const shared = typeof SortCloud === "undefined" ? null : SortCloud;
  const version = shared?.version || 0;
  const weights = shared?.weights;
  const primary = weights ? "sortlab_prob" : shared?.fixed ? classifier.outputNames[0] : "field_prob";
  const filter = !target && !shared?.fixed;
  const boxes = await locateRegions(detector, detectorContext, frame, isCurrent, detailed, filter);
  if (!isCurrent()) return [];
  const objects = [];
  const selected = selectBoxes(boxes, target, frame).slice(0, 8);
  for (const box of selected) {
    if (!isCurrent()) return [];
    const crop = materialTensor(materialContext, frame, box);
    const prob = box.spatial && !weights ? "scene_prob" : primary;
    const result = await classifier.run(cnnInputs(classifier, crop, weights), filter ? [prob,"field_quality"] : [prob]);
    const quality = filter ? result.field_quality?.data[0] : null;
    const values = Array.from(result[prob].data);
    if (values.length !== materials.length || values.some(v => !Number.isFinite(v) || v < 0 || v > 1) ||
        Math.abs(values.reduce((a,b) => a+b, 0) - 1) > 0.001) throw Error("Sai điểm phân loại CNN.");
    const score = Math.max(...values);
    const gap=score-values.slice().sort((a,b)=>b-a)[1];
    const region=box.spatial ? box.region : null;
    const repeated=filter && recent.some(p=>samePosition(box,p));
    if (filter && !keepRegion(quality,box.rank,score,region,gap,box.crowded,repeated)) continue;
    const {left,top,right,bottom,area,confidence} = box;
    const unresolved=filter && (score<.35 || (region!==null && gap<.04));
    const confirm=filter && confidence<.40 && score<.50;
    objects.push({left,top,right,bottom,area,locationScore:confidence,quality,region,gap,unresolved,confirm,
      detailed,version,values,score,index:values.indexOf(score)});
  }
  return isCurrent() ? objects.sort((a, b) => a.left - b.left) : [];
}
