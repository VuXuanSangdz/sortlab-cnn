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
  return overlap > 0.64 * Math.min(a.area, b.area) || overlap > 0.35 * (a.area + b.area - overlap);
}

function competingRegions(objects, box, previous) {
  return objects.filter(item => {
    const fraction = intersectionArea(item, box) / Math.min(item.area, box.area);
    if (fraction < 0.36) return false;
    if (fraction >= 0.8) return true;
    return !previous.some(old => old.reliable && intersectionOverUnion(old, box) > 0.65 &&
      intersectionOverUnion(old, item) < 0.45);
  });
}

// Two material groups can legitimately overlap. Require distinct centers so
// competing labels on the same object cannot create a second box.
function separateRegions(a, b) {
  if (a.group === b.group) return false;
  const dx = Math.abs(a.left + a.right - b.left - b.right) / 2;
  const dy = Math.abs(a.top + a.bottom - b.top - b.bottom) / 2;
  return dx > 0.24 * Math.min(a.right - a.left, b.right - b.left) ||
    dy > 0.24 * Math.min(a.bottom - a.top, b.bottom - b.top);
}

// MIRA predicts five groups. A fine-tuned SortLab YOLO11 exports seven classes.
function decodeBoxes(tensor, mapping, minimum = 0.25) {
  const [batch, channels, anchors] = tensor.dims;
  if (batch !== 1 || ![9,11].includes(channels) || !anchors || tensor.data.length !== channels * anchors) {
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
    const detectedLabel = channels === 11 ? group : null;
    if (detectedLabel !== null) group = detectorGroups[detectedLabel];
    candidates.push({ left, right, top, bottom, area: (right - left) * (bottom - top), detectionScore, group, detectedLabel });
  }
  const boxes = [];
  for (const candidate of candidates.sort((a, b) => b.detectionScore - a.detectionScore)) {
    const redundant = boxes.some(box => {
      const overlap = intersectionOverUnion(box, candidate);
      if (overlap <= 0.5) return false;
      return minimum === 0.25 || overlap > 0.68 || !separateRegions(box, candidate);
    });
    if (!redundant) boxes.push(candidate);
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

// Use the detector as a limited second vote on ambiguous crops. "Trash"
// has no precise material meaning and "plastic" covers two output classes.
function combineScores(values, box) {
  const peak = Math.max(...values);
  if (Number.isInteger(box.detectedLabel) && box.detectionScore >= 0.45 && peak < 0.8) {
    const support = Math.min(0.36, box.detectionScore * 0.45) * Math.min(1, (0.8 - peak) / 0.2);
    return values.map((v,i)=>v * (1-support) + (i===box.detectedLabel ? support : 0));
  }
  if (box.detectionScore < 0.35 || box.group === 4 || peak >= 0.75) return values;
  const mass = values.reduce((sum, v, i) => sum + (detectorGroups[i] === box.group ? v : 0), 0);
  if (mass < 0.025) return values;
  const weight = Math.min(0.36, box.detectionScore * 0.6) * Math.min(1, (0.75 - peak) / 0.22);
  return values.map((v, i) => (1 - weight) * v +
    (detectorGroups[i] === box.group ? weight * v / mass : 0));
}

function recoveryBoxes(previous, boxes) {
  const recovered = [];
  for (const old of previous) {
    if (!old.reliable || old.recoveries >= 2) continue;
    if (boxes.some(box => box.detectionScore >= 0.16 && intersectionOverUnion(old, box) > 0.45)) continue;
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

function verifiedCandidate(previous, objects, box, feature, index) {
  // A repeated fragment inside a moving object's footprint can look very
  // consistent. Require material agreement to create a new track there.
  const ambiguous = detectorGroups[index] !== box.group && previous.some(old =>
    old.reliable && intersectionArea(old, box) > 0.3 * Math.min(old.area, box.area));
  return previous.some(old => !(ambiguous && old.tentative) &&
    intersectionOverUnion(old, box) > 0.5 && featureSimilarity(old.feature, feature) > 0.72 &&
    !objects.some(item => intersectionOverUnion(item, old) > 0.5));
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
  const weakBoxes = boxes.filter(box => box.detectionScore < 0.25);
  const nearTrack = box => previous.some(old => old.reliable && intersectionOverUnion(old, box) > 0.5);
  const candidates = target ? selectBoxes(boxes, target, frame) : [
    ...boxes.filter(box => box.detectionScore >= 0.25),
    ...recoveryBoxes(previous, boxes),
    // Spend the two extra crops on existing objects first.
    ...weakBoxes.sort((a, b) => Number(nearTrack(b)) - Number(nearTrack(a)))
  ];
  let extraCrops = 0;
  for (const box of candidates) {
    if (!isCurrent()) break;
    const weak = box.detectionScore < 0.25;
    // A lower-confidence crop of the same object must not create another track.
    const competing = competingRegions(objects, box, previous);
    if (weak && competing.length) continue;
    // Bound additional mobile CPU work.
    if (weak && ++extraCrops > 2) break;
    const crop = materialTensor(materialContext, frame, box);
    const result = await classifier.run({ [classifier.inputNames[0]]: crop });
    const rawValues = Array.from(result[classifier.outputNames[0]].data);
    if (rawValues.length !== materials.length || rawValues.some(v => !Number.isFinite(v) || v < 0 || v > 1)) {
      throw new Error("Sai điểm phân loại vật liệu.");
    }
    const raw = result.sortlab_features.data;
    const feature = new Float32Array(raw.length);
    let squared = 0;
    for (const value of raw) squared += value * value;
    const norm = Math.sqrt(squared);
    if (norm > 0) for (let j = 0; j < raw.length; j++) feature[j] = raw[j] / norm;
    const learned = typeof SortCloud !== "undefined" && SortCloud.weights
      ? SortHead.predict(rawValues, feature, SortCloud.weights) : rawValues;
    const values = target ? learned : combineScores(learned, box);
    const score = Math.max(...values);
    const index = values.indexOf(score);
    const duplicate = competing.some(item => featureSimilarity(item.feature, feature) > 0.8 &&
      (item.index === index || duplicateProposal(item, box)));
    if (duplicate) continue;
    if (box.reference) {
      // A missed detection requires a fresh, independently verified crop.
      if (featureSimilarity(box.reference, feature) < 0.8) continue;
      delete box.reference;
    } else if (weak) {
      const agrees = score >= 0.85 && detectorGroups[index] === box.group;
      const tracked = verifiedCandidate(previous, objects, box, feature, index);
      if (!agrees && !tracked) {
        // Withhold a borderline candidate until a second, visually consistent pass.
        if (box.detectionScore >= 0.16 && score >= 0.35) tentative.push({ ...box, feature, tentative: true });
        continue;
      }
    }
    objects.push({ ...box, values, score, index, feature });
  }
  return objects;
}
