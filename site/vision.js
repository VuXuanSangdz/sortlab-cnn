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

// U²-NetP produces one foreground probability per pixel, no material labels.
function foregroundTensor(context, frame) {
  const size = 160, plane = size * size;
  if (context.canvas.width !== size || context.canvas.height !== size) {
    context.canvas.width = context.canvas.height = size;
  }
  context.drawImage(frame, 0, 0, size, size);
  const rgba = context.getImageData(0, 0, size, size).data;
  const rgb = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    rgb[i] = (rgba[i * 4] / 255 - 0.485) / 0.229;
    rgb[plane + i] = (rgba[i * 4 + 1] / 255 - 0.456) / 0.224;
    rgb[2 * plane + i] = (rgba[i * 4 + 2] / 255 - 0.406) / 0.225;
  }
  return new ort.Tensor("float32", rgb, [1, 3, size, size]);
}

// A narrow bridge in a CNN mask can connect two large objects. Find two
// sizeable inner components after square erosion and restore their margins.
// Use only the mask geometry, never class scores or earlier frames.
function splitBridge(points, count, left, top, w, h, stride) {
  const r = Math.floor(Math.min(w,h)*0.11);
  if (r < 3 || count < 800 || count > 0.82*w*h) return null;
  const pitch = w + 1;
  const integral = new Int32Array(pitch*(h+1));
  for (let j=0; j<count; j++) {
    const i=points[j];
    integral[(Math.floor(i/stride)-top+1)*pitch + i%stride-left+1]=1;
  }
  for (let y=1; y<=h; y++) for (let x=1; x<=w; x++) {
    const i=y*pitch+x;
    integral[i]+=integral[i-1]+integral[i-pitch]-integral[i-pitch-1];
  }
  const inside = new Uint8Array(pitch*(h+1)), diameter=2*r+1;
  for (let y=r; y<h-r; y++) for (let x=r; x<w-r; x++) {
    const i=(y-r)*pitch+x-r, j=i+diameter*pitch;
    if (integral[j+diameter]-integral[j]-integral[i+diameter]+integral[i]===diameter*diameter)
      inside[y*pitch+x]=1;
  }
  const parts=[];
  for (let start=0; start<inside.length; start++) {
    if (!inside[start]) continue;
    let n=0, x0=w, x1=0, y0=h, y1=0;
    const visit=i=>{if(inside[i]){inside[i]=0;points[n++]=i;}};
    visit(start);
    for (let j=0; j<n; j++) {
      const i=points[j], x=i%pitch, y=Math.floor(i/pitch);
      x0=Math.min(x0,x); x1=Math.max(x1,x+1);
      y0=Math.min(y0,y); y1=Math.max(y1,y+1);
      visit(i-1); visit(i+1); visit(i-pitch); visit(i+pitch);
    }
    if (n < count*0.045) continue;
    parts.push([left+x0-r,top+y0-r,left+x1+r,top+y1+r,n]);
  }
  if (parts.length !== 2) return null;
  const [a,b]=parts;
  const overlap=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]))*
    Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
  if (parts.some(p=>overlap>0.2*(p[2]-p[0])*(p[3]-p[1]))) return null;
  return parts;
}

// Threshold the CNN mask directly. Do not stretch a nearly blank mask to 100%.
function regionsFromMask({dims, data}) {
  if (dims.join() !== "1,1,160,160" || data.length !== 160 * 160) {
    throw Error("Sai kích thước mặt nạ CNN.");
  }
  const size = 160;
  const mask = new Uint8Array(data.length);
  const queue = new Int32Array(data.length);
  for (let i = 0; i < data.length; i++) mask[i] = data[i] >= 0.5;
  const regions = [];
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start]) continue;
    let x0 = size, y0 = size, x1 = 0, y1 = 0, count = 0;
    function visit(i) {
      if (!mask[i]) return;
      mask[i] = 0;
      queue[count++] = i;
    }
    visit(start);
    for (let j = 0; j < count; j++) {
      const i = queue[j], x = i % size, y = Math.floor(i / size);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x + 1);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y + 1);
      if (x) visit(i - 1);
      if (x + 1 < size) visit(i + 1);
      if (y) visit(i - size);
      if (y + 1 < size) visit(i + size);
    }
    if (count < 160 || x1 - x0 < 4 || y1 - y0 < 4) continue;
    const parts = splitBridge(queue,count,x0,y0,x1-x0,y1-y0,size);
    for (const [x,y,u,v,n] of parts || [[x0,y0,x1,y1,count]]) {
      const left = x/size, top = y/size, right = u/size, bottom = v/size;
      regions.push({ left, top, right, bottom, area: (right-left)*(bottom-top), count:n });
    }
  }
  return regions.sort((a, b) => b.count - a.count);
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

// Only the seven-way Softmax of the classification CNN determines the label.
async function detectObjects({detector, classifier}, frame, detectorContext, materialContext, isCurrent, target = null) {
  const shared = typeof SortCloud === "undefined" ? null : SortCloud;
  const version = shared?.version || 0;
  const weights = shared?.weights;
  const prob = weights ? "sortlab_prob" : classifier.outputNames[0];
  const input = foregroundTensor(detectorContext, frame);
  const name = detector.outputNames[0];
  const output = await detector.run({ [detector.inputNames[0]]: input }, [name]);
  if (!isCurrent()) return [];
  const boxes = regionsFromMask(output[name]);
  const objects = [];
  const selected = selectBoxes(boxes, target, frame).slice(0, 8);
  for (const box of selected) {
    if (!isCurrent()) return [];
    const crop = materialTensor(materialContext, frame, box);
    const result = await classifier.run(cnnInputs(classifier, crop, weights), [prob]);
    const values = Array.from(result[prob].data);
    if (values.length !== materials.length || values.some(v => !Number.isFinite(v) || v < 0 || v > 1) ||
        Math.abs(values.reduce((a,b) => a+b, 0) - 1) > 0.001) throw Error("Sai điểm phân loại CNN.");
    const score = Math.max(...values);
    objects.push({ ...box, version, values, score, index: values.indexOf(score) });
  }
  return isCurrent() ? objects.sort((a, b) => a.left - b.left) : [];
}
