"use strict";

// Frozen MobileNetV2 embedding + a learned additive correction to the
// seven log probabilities. Keep exactly the same equation in training.
const SortHead = (() => {
  const width = 1280;
  const size = 7;
  const schema = "iany-dc47cfd-residual-1";
  function valid(w) {
    return Array.isArray(w) && w.length === width * size && w.every(v => Number.isFinite(v) && Math.abs(v) <= 50);
  }
  function predict(values, feature, weights) {
    if (!weights || feature.length !== width) return values;
    const logits = Array.from(values, p => Math.log(Math.max(p, 1e-6)));
    for (let c = 0; c < size; c++) {
      let delta = 0;
      for (let i = 0, offset = c * width; i < width; i++) delta += weights[offset + i] * feature[i];
      logits[c] += Math.max(-10, Math.min(10, delta));
    }
    const peak = Math.max(...logits);
    const scores = logits.map(x => Math.exp(x - peak));
    const sum = scores.reduce((a,b) => a+b, 0);
    return scores.map(x => x / sum);
  }
  return { width, size, schema, valid, predict };
})();
if (typeof module !== "undefined") module.exports = SortHead;
