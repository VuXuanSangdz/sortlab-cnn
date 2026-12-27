"use strict";
const { parentPort, workerData } = require("node:worker_threads");
const { width, size, predict } = require("../site/head.js");

// Group every frame of a clip together. Keep historical splits fixed to
// avoid evaluating a deployed classifier on data used to train it.
function partition(rows) {
  const sources = new Map();
  for (const row of rows) {
    if (!sources.has(row.id)) sources.set(row.id, { split: row.split, labels: new Set() });
    for (const b of row.boxes) sources.get(row.id).labels.add(b.label);
  }
  const groups = [...sources.values()];
  const counts = Array.from({length:size}, (_,i) => groups.filter(s => s.labels.has(i)));
  const represented = counts.filter(g => g.length);
  if (represented.length < 2) return {error:"Cần dữ liệu đã duyệt của ít nhất 2 loại rác."};
  if (represented.some(g => g.length < 2)) return {error:"Mỗi loại cần ít nhất 2 tệp gốc khác nhau để tách tập học và tập kiểm tra."};
  for (const group of represented.sort((a,b) => a.length-b.length)) {
    for (const split of ["train","val"]) {
      if (group.some(s => s.split === split)) continue;
      const pick = group.find(s => !s.split);
      if (!pick) return {error:"Cần thêm tệp độc lập để mỗi nhãn có mặt trong cả hai tập."};
      pick.split = split;
    }
  }
  let remain = Math.ceil(sources.size / 5) - groups.filter(s => s.split === "val").length;
  for (const s of groups) if (!s.split) s.split = remain-- > 0 ? "val" : "train";
  const train = [], val = [], splits = {};
  for (const row of rows) {
    const split = sources.get(row.id).split;
    splits[row.id] = split;
    for (const b of row.boxes) (split === "val" ? val : train).push(b);
  }
  return {train, val, splits};
}

const field = require("../models/field-v1.json");
function fieldScores(values,feature) {
  const prior = Array.from(values,v=>Math.max(v,1e-6)**field.logScale);
  return predict(prior,feature,field.weights);
}

function evaluate(rows, weights) {
  let loss = 0;
  const total = Array(size).fill(0), correct = Array(size).fill(0);
  for (const {label,values,feature} of rows) {
    const scores = weights ? predict(values, feature, weights) : fieldScores(values,feature);
    total[label]++;
    correct[label] += Number(scores.indexOf(Math.max(...scores)) === label);
    loss -= Math.log(Math.max(1e-9,scores[label]));
  }
  return {accuracy:correct.reduce((a,b)=>a+b,0)/rows.length, loss:loss/rows.length, total, correct};
}

function fit({ rows, current }) {
  const split = partition(rows);
  if (split.error) return split;
  const {train,val,splits} = split;
  const weights = new Float64Array(size * width);
  const frequency = Array(size).fill(0);
  for (const row of train) frequency[row.label]++;
  const n = frequency.filter(Boolean).length;
  // Deterministic full-batch, class-balanced softmax cross entropy with L2.
  const epochs = 36;
  for (let epoch=0; epoch<epochs; epoch++) {
    const grad = new Float64Array(weights.length);
    for (const {values,feature,label} of train) {
      const scores = predict(values,feature,weights);
      for (let c=0; c<size; c++) {
        const scale = (scores[c] - Number(c === label)) / (n * frequency[label]);
        for (let i=0, k=c*width; i<width; i++) grad[k+i] += scale * feature[i];
      }
    }
    const rate = 3.5 / (1 + epoch / 20);
    for (let i=0;i<weights.length;i++) weights[i] -= rate * (grad[i] + 0.005 * weights[i]);
  }
  const model = Array.from(weights,v=>Number(v.toFixed(6)));
  return assess(split,current,model,epochs,"Studio");
}
function assess({train,val,splits},current,model,epochs,source) {
  const before = evaluate(val,current), after = evaluate(val,model);
  const safe = after.accuracy > before.accuracy && after.loss < before.loss - 1e-5 &&
    after.correct.every((v,i)=>!after.total[i] || (v>0 && v>=before.correct[i]));
  return {weights:model,splits,metrics:{train:train.length,val:val.length,sources:Object.keys(splits).length,
    epochs,source,before,after,safe}};
}
if (parentPort) parentPort.postMessage(fit(workerData));
module.exports = {fit, partition, assess, fieldScores};
