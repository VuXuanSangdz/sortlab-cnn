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

function letterbox(width, height, size) {
  const scale = Math.min(size / width, size / height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  return { w, h, x: Math.floor((size - w) / 2), y: Math.floor((size - h) / 2) };
}

function intersectionArea(a, b) {
  const w = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
  const h = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
  return w * h;
}

function intersectionOverUnion(a, b) {
  const overlap = intersectionArea(a, b);
  return overlap / (a.area + b.area - overlap);
}

function duplicateProposal(a, b) {
  const overlap = intersectionArea(a, b);
  return overlap > 0.8 * Math.min(a.area, b.area) || overlap > 0.35 * (a.area + b.area - overlap);
}

// The five YOLO material scores locate candidate objects. MobileNet assigns the final label.
function decodeBoxes(tensor, mapping, minimum = 0.25) {
  const [batch, channels, anchors] = tensor.dims;
  if (batch !== 1 || channels !== 9 || !anchors || tensor.data.length !== channels * anchors) {
    throw new Error("Sai định dạng đầu ra của bộ phát hiện.");
  }
  const candidates = [];
  const data = tensor.data;
  const unit = value => Math.min(1, Math.max(0, value));
  for (let i = 0; i < anchors; i++) {
    let detectionScore = 0;
    let group = -1;
    for (let channel = 4; channel < channels; channel++) {
      const score = data[channel * anchors + i];
      if (score > detectionScore) {
        detectionScore = score;
        group = channel - 4;
      }
    }
    if (detectionScore < minimum) continue;
    const x = data[i] - mapping.x;
    const y = data[anchors + i] - mapping.y;
    const halfW = data[2 * anchors + i] / 2;
    const halfH = data[3 * anchors + i] / 2;
    const left = unit((x - halfW) / mapping.w);
    const right = unit((x + halfW) / mapping.w);
    const top = unit((y - halfH) / mapping.h);
    const bottom = unit((y + halfH) / mapping.h);
    if (!(right > left && bottom > top)) continue;
    candidates.push({ left, right, top, bottom, area: (right - left) * (bottom - top), detectionScore, group });
  }
  const boxes = [];
  for (const candidate of candidates.sort((a, b) => b.detectionScore - a.detectionScore)) {
    if (boxes.every(box => intersectionOverUnion(box, candidate) <= 0.5)) boxes.push(candidate);
  }
  return boxes;
}

function detectionTensor(context, frame, size, mapping) {
  context.fillStyle = "rgb(114,114,114)";
  context.fillRect(0, 0, size, size);
  context.drawImage(frame, mapping.x, mapping.y, mapping.w, mapping.h);
  const rgba = context.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const rgb = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    rgb[i] = rgba[i * 4] / 255;
    rgb[plane + i] = rgba[i * 4 + 1] / 255;
    rgb[2 * plane + i] = rgba[i * 4 + 2] / 255;
  }
  return new ort.Tensor("float32", rgb, [1, 3, size, size]);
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

// MIRA's five detector outputs are glass, metal, paper, plastic and trash.
// Only use a weak proposal if the independent classifier strongly agrees,
// or a visually similar object was already being tracked there.
const detectorGroups = [1, 0, -1, 4, 2, 3, 3];

function recoveryBoxes(previous, boxes) {
  const recovered = [];
  for (const old of previous) {
    if (!old.reliable || old.recoveries >= 2) continue;
    if (boxes.some(box => box.detectionScore >= 0.25 && intersectionOverUnion(old, box) > 0.35)) continue;
    const { left, top, right, bottom, area, group } = old;
    recovered.push({ left, top, right, bottom, area, group, detectionScore: 0,
      recoveries: (old.recoveries || 0) + 1, reference: old.feature });
  }
  return recovered;
}

function featureSimilarity(a, b) {
  let similarity = 0;
  for (let i = 0; i < a.length; i++) similarity += a[i] * b[i];
  return similarity;
}

async function detectObjects(models, frame, detectorContext, materialContext, isCurrent, target = null, evidence = {}) {
  const { detector, classifier } = models;
  const { previous = [], tentative = [] } = evidence;
  const size = detector.inputMetadata[0].shape[2];
  if (!Number.isInteger(size) || size < 1 || size !== detector.inputMetadata[0].shape[3]) {
    throw new Error("Sai kích thước đầu vào của bộ phát hiện.");
  }
  if (detectorContext.canvas.width !== size) {
    detectorContext.canvas.width = detectorContext.canvas.height = size;
  }
  const mapping = letterbox(frame.width, frame.height, size);
  const input = detectionTensor(detectorContext, frame, size, mapping);
  const output = await detector.run({ [detector.inputNames[0]]: input });
  const objects = [];
  const boxes = decodeBoxes(output[detector.outputNames[0]], mapping, target ? 0.25 : 0.08);
  const candidates = target ? selectBoxes(boxes, target, frame) : [
    ...boxes.filter(box => box.detectionScore >= 0.25),
    ...recoveryBoxes(previous, boxes),
    ...boxes.filter(box => box.detectionScore < 0.25)
  ];
  let extraCrops = 0;
  for (const box of candidates) {
    if (!isCurrent()) break;
    const weak = box.detectionScore < 0.25;
    // A lower-confidence crop of the same object must not create another track.
    if (weak && objects.some(item => duplicateProposal(item, box))) continue;
    // Proposals are sorted by confidence. Bound additional mobile CPU work.
    if (weak && ++extraCrops > 2) break;
    const crop = materialTensor(materialContext, frame, box);
    const result = await classifier.run({ [classifier.inputNames[0]]: crop });
    const values = Array.from(result[classifier.outputNames[0]].data);
    if (values.length !== materials.length || values.some(v => !Number.isFinite(v) || v < 0 || v > 1)) {
      throw new Error("Sai điểm phân loại vật liệu.");
    }
    const score = Math.max(...values);
    const raw = result.sortlab_features.data;
    const feature = new Float32Array(raw.length);
    let squared = 0;
    for (const value of raw) squared += value * value;
    const norm = Math.sqrt(squared);
    if (norm > 0) for (let j = 0; j < raw.length; j++) feature[j] = raw[j] / norm;
    const index = values.indexOf(score);
    if (box.reference) {
      // A missed detection requires a fresh, independently verified crop.
      if (featureSimilarity(box.reference, feature) < 0.8) continue;
      delete box.reference;
    } else if (weak) {
      const agrees = score >= 0.85 && detectorGroups[index] === box.group;
      const tracked = previous.some(old => intersectionOverUnion(old, box) > 0.5 &&
        featureSimilarity(old.feature, feature) > 0.72 &&
        !objects.some(item => intersectionOverUnion(item, old) > 0.5));
      if (!agrees && !tracked) {
        // Withhold a borderline candidate until a second, visually consistent pass.
        if (box.detectionScore >= 0.16 && score >= 0.35) tentative.push({ ...box, feature });
        continue;
      }
    }
    objects.push({ ...box, values, score, index, feature });
  }
  return objects;
}
