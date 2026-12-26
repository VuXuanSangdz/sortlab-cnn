"use strict";

// The CNN runs on full crops. Motion matching uses only a small luminance image.
function motionImage(context, source) {
  const w = source.videoWidth || source.width;
  const h = source.videoHeight || source.height;
  const scale = 192 / Math.max(w, h);
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  if (context.canvas.width !== width || context.canvas.height !== height) {
    context.canvas.width = width;
    context.canvas.height = height;
  }
  context.drawImage(source, 0, 0, width, height);
  const data = context.getImageData(0, 0, width, height).data;
  const pixels = new Uint8Array(width * height);
  for (let i = 0, j = 0; i < pixels.length; i++, j += 4) {
    pixels[i] = (data[j] + 2 * data[j + 1] + data[j + 2]) >> 2;
  }
  return { pixels, width, height };
}

// Pick a high-contrast point in each cell, avoiding the background just
// outside the object. A fresh detection replaces this template, limiting drift.
function makeTemplate(image, box, neighbors = []) {
  const { pixels, width, height } = image;
  const x0 = Math.max(1, Math.round(box.left * width));
  const y0 = Math.max(1, Math.round(box.top * height));
  const x1 = Math.min(width - 1, Math.round(box.right * width));
  const y1 = Math.min(height - 1, Math.round(box.bottom * height));
  const offsets = [];
  const shared = neighbors.filter(other => other !== box && intersectionArea(other, box) > 0)
    .map(other => ({
      left: other.left * width, top: other.top * height,
      right: other.right * width, bottom: other.bottom * height
    }));
  const covered = [];
  for (let row = 0; row < 7; row++) {
    const top = y0 + Math.floor(row * (y1 - y0) / 7);
    const bottom = y0 + Math.floor((row + 1) * (y1 - y0) / 7);
    for (let col = 0; col < 7; col++) {
      const left = x0 + Math.floor(col * (x1 - x0) / 7);
      const right = x0 + Math.floor((col + 1) * (x1 - x0) / 7);
      let strongest = 14;
      let point = -1;
      for (let y = top; y < bottom; y++) {
        for (let x = left; x < right; x++) {
          const i = y * width + x;
          const contrast = Math.abs(pixels[i - 1] - pixels[i + 1]) +
            Math.abs(pixels[i - width] - pixels[i + width]);
          if (contrast > strongest) {
            strongest = contrast;
            point = i;
          }
        }
      }
      if (point < 0) continue;
      const px = point % width;
      const py = Math.floor(point / width);
      if (shared.some(region => px >= region.left && px <= region.right &&
        py >= region.top && py <= region.bottom)) covered.push(point);
      else offsets.push(point);
    }
  }
  if (offsets.length < 8) offsets.push(...covered);
  return { offsets, pixels, width, height, x0, x1, y0, y1, scales: new Map() };
}

const scaleStep = 0.04;

function scaledTemplate(template, zoom) {
  if (!zoom) return template;
  if (template.scales.has(zoom)) return template.scales.get(zoom);
  const { width, x0, x1, y0, y1 } = template;
  const projectX = x => x + Math.round((x - (x0 + x1 - 1) / 2) * zoom * scaleStep);
  const projectY = y => y + Math.round((y - (y0 + y1 - 1) / 2) * zoom * scaleStep);
  const scaled = {
    x0: projectX(x0), y0: projectY(y0), x1: projectX(x1 - 1) + 1, y1: projectY(y1 - 1) + 1,
    offsets: template.offsets.map(p => projectX(p % width) + width * projectY(Math.floor(p / width)))
  };
  template.scales.set(zoom, scaled);
  return scaled;
}

function moveBox(track) {
  const { box, origin, template, dx, dy, zoom } = track;
  const x = (origin.left + origin.right) / 2 + dx / template.width;
  const y = (origin.top + origin.bottom) / 2 + dy / template.height;
  const halfWidth = (origin.right - origin.left) * (1 + zoom * scaleStep) / 2;
  const halfHeight = (origin.bottom - origin.top) * (1 + zoom * scaleStep) / 2;
  box.left = Math.max(0, x - halfWidth);
  box.right = Math.min(1, x + halfWidth);
  box.top = Math.max(0, y - halfHeight);
  box.bottom = Math.min(1, y + halfHeight);
  box.area = (box.right - box.left) * (box.bottom - box.top);
}

function matchMotion(track, image) {
  const { offsets, pixels, width, height } = track.template;
  track.error = Infinity;
  if (offsets.length < 6 || width !== image.width || height !== image.height) return;
  const cx = Math.round(track.dx);
  const cy = Math.round(track.dy);
  let best = Infinity;
  let dx = cx;
  let dy = cy;
  let zoom = track.zoom;
  let template = scaledTemplate(track.template, zoom);
  function cost(x, y) {
    if (x + template.x0 < 0 || x + template.x1 > width ||
        y + template.y0 < 0 || y + template.y1 > height) return Infinity;
    const shift = y * width + x;
    let error = 0;
    for (let i = 0; i < offsets.length; i++) {
      // A covered point should not dominate a match supported by the rest.
      error += Math.min(46, Math.abs(pixels[offsets[i]] - image.pixels[template.offsets[i] + shift]));
    }
    return error / offsets.length;
  }
  function search(x, y, radius, step, level = track.zoom) {
    template = scaledTemplate(track.template, level);
    const resizePenalty = level === track.zoom ? 0 : 1.5;
    for (let j = y - radius; j <= y + radius; j += step) {
      for (let i = x - radius; i <= x + radius; i += step) {
        const score = cost(i, j) + 0.22 * (Math.abs(i - cx) + Math.abs(j - cy)) + resizePenalty;
        if (score < best) {
          best = score;
          dx = i;
          dy = j;
          zoom = level;
        }
      }
    }
  }
  track.error = cost(cx, cy);
  if (track.error < 1.5) {
    track.misses = 0;
    return;
  }
  search(cx, cy, 1, 1);
  if (best > 4) {
    search(cx, cy, 8, 2);
    search(dx, dy, 1, 1);
  }
  // Only pay for scale search when translation alone is a poor fit.
  if (best > 5 && offsets.length >= 12) {
    const x = dx;
    const y = dy;
    for (const step of [-1, 1, -2, 2]) {
      const level = track.zoom + step;
      if (Math.abs(level) <= 6) search(x, y, 2, 1, level);
    }
    template = scaledTemplate(track.template, zoom);
  }
  track.error = best;
  // A partially hidden object may still have a recognisable group of points.
  // Count matching edges rather than relying on the mean error alone.
  if (best > 16 && best <= 31 && offsets.length >= 12) {
    let supported = 0;
    const shift = dy * width + dx;
    for (let i = 0; i < offsets.length; i++) {
      const p = template.offsets[i] + shift;
      if (Math.abs(pixels[offsets[i]] - image.pixels[p]) > 13) continue;
      const contrast = Math.abs(image.pixels[p - 1] - image.pixels[p + 1]) +
        Math.abs(image.pixels[p - width] - image.pixels[p + width]);
      if (contrast > 12) supported++;
    }
    if (supported >= 0.38 * offsets.length) track.error = 16;
  }
  if (track.error > 24) {
    track.misses++;
    return;
  }
  track.misses = 0;
  track.zoom = zoom;
  // Subpixel refinement keeps slow motion from snapping to the coarse grid.
  const middle = cost(dx, dy);
  function refine(a, b) {
    const curvature = a + b - 2 * middle;
    if (!Number.isFinite(curvature) || curvature < 3) return 0;
    return Math.max(-0.5, Math.min(0.5, (a - b) / (2 * curvature)));
  }
  track.dx = dx + refine(cost(dx - 1, dy), cost(dx + 1, dy));
  track.dy = dy + refine(cost(dx, dy - 1), cost(dx, dy + 1));
  moveBox(track);
}

// Compare at capture time, before the live preview has moved further ahead.
function associationScore(sample, old) {
  const overlap = intersectionOverUnion(old, sample);
  if (!Number.isFinite(overlap) || overlap < 0.16) return 0;
  const similarity = Math.max(featureSimilarity(old.feature, sample.feature),
    old.anchor ? featureSimilarity(old.anchor, sample.feature) : 0);
  if (!Number.isFinite(similarity)) return 0;
  if (old.lost && (similarity < 0.8 || overlap < 0.26)) return 0;
  const related = old.index === sample.index || old.group === sample.group;
  const enoughMotion = old.reliable && overlap >= 0.52;
  if (similarity < 0.54 && !(enoughMotion && (related || similarity > 0.32))) return 0;
  if (overlap < 0.32 && similarity < 0.74) return 0;
  const sameLabel = old.index === sample.index ? 0.1 : 0;
  return (overlap * 0.36 + similarity * 0.54 + sameLabel) * (old.lost ? 0.72 : 1);
}

// Maximum-weight one-to-one assignment (Hungarian algorithm). Padding with
// zero scores lets either side stay unmatched. A locally best match must not
// steal the only viable partner of a neighboring object.
function associateObjects(samples, previous) {
  const matches = new Map();
  if (!samples.length || !previous.length) return matches;
  const n = Math.max(samples.length, previous.length);
  const scores = samples.map(sample => previous.map(old => associationScore(sample, old)));
  const rowCost = new Float64Array(n + 1);
  const colCost = new Float64Array(n + 1);
  const assigned = new Int32Array(n + 1);
  const parent = new Int32Array(n + 1);
  for (let row = 1; row <= n; row++) {
    assigned[0] = row;
    const remaining = new Float64Array(n + 1).fill(Infinity);
    const visited = new Uint8Array(n + 1);
    let col = 0;
    do {
      visited[col] = 1;
      const current = assigned[col];
      let delta = Infinity;
      let next = 0;
      for (let j = 1; j <= n; j++) {
        if (visited[j]) continue;
        const weight = scores[current - 1]?.[j - 1] ?? 0;
        const cost = 1 - weight - rowCost[current] - colCost[j];
        if (cost < remaining[j]) {
          remaining[j] = cost;
          parent[j] = col;
        }
        if (remaining[j] < delta) {
          delta = remaining[j];
          next = j;
        }
      }
      for (let j = 0; j <= n; j++) {
        if (visited[j]) {
          rowCost[assigned[j]] += delta;
          colCost[j] -= delta;
        } else remaining[j] -= delta;
      }
      col = next;
    } while (assigned[col]);
    while (col) {
      assigned[col] = assigned[parent[col]];
      col = parent[col];
    }
  }
  for (let col = 1; col <= previous.length; col++) {
    const row = assigned[col] - 1;
    if (scores[row]?.[col - 1] > 0) matches.set(samples[row], previous[col - 1]);
  }
  return matches;
}

function stabilize(sample, old, crowded = false) {
  const overlap = intersectionOverUnion(old, sample);
  const clipped = crowded && old.reliable && sample.area < old.area * 0.87;
  // A reidentified object can have moved while hidden. Its old appearance
  // and label are useful, but the new detection must determine its bounds.
  const amount = old.lost ? 0 : clipped ? 0.9 : overlap > 0.8 ? 0.55 : 0.2;
  const box = { ...sample };
  for (const edge of ["left", "right", "top", "bottom"]) {
    box[edge] += (old[edge] - box[edge]) * amount;
  }
  box.area = (box.right - box.left) * (box.bottom - box.top);
  // A single inconsistent crop at contact cannot transfer the other label.
  // A consistent run of clear observations can still correct a bad prediction.
  const changing = sample.index !== old.index;
  box.challenger = changing ? sample.index : null;
  box.streak = changing && !sample.recoveries ? (old.challenger === sample.index ? old.streak + 1 : 1) : 0;
  const protect = changing && (sample.recoveries > 0 || box.streak < (crowded ? 4 : 2));
  const memory = protect ? 0.9 : sample.score > 0.85 ? 0.22 : 0.58;
  box.values = sample.values.map((value, i) => value + (old.values[i] - value) * memory);
  box.index = protect ? old.index : box.values.indexOf(Math.max(...box.values));
  box.score = box.values[box.index];
  box.anchor = crowded || protect ? old.anchor ?? old.feature : sample.feature;
  return box;
}

function touching(box, others) {
  return others.some(other => {
    if (other === box) return false;
    const xGap = Math.max(other.left - box.right, box.left - other.right);
    const yGap = Math.max(other.top - box.bottom, box.top - other.bottom);
    return xGap < 0.035 && yGap < 0.035;
  });
}

function spansNeighbors(sample, previous) {
  const covered = previous.filter(old => intersectionArea(old, sample) > 0.55 * old.area);
  return covered.length >= 2 && covered.some(old => old.reliable) &&
    covered.every(old => sample.area > old.area * 1.24);
}

class MotionTracker {
  constructor() {
    this.context = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    this.tracks = [];
    this.pending = [];
    this.tentative = [];
    this.nextId = 1;
    this.recent = [];
    this.holdMs = 1100;
  }

  capture(frame) {
    this.reference = motionImage(this.context, frame);
    for (const track of this.tracks) matchMotion(track, this.reference);
    const now = performance.now();
    // A box can expire between two CNN passes. Make its descriptor available
    // immediately so a fresh detection in this very frame can reclaim its ID.
    const visible = this.tracks.filter(track => this.isVisible(track, now));
    if (visible.length < this.tracks.length) this.rememberLost(visible, now);
    this.tracks = visible;
    const neighbors = visible.map(track => track.box);
    this.previous = visible.map(track => {
      const partial = touching(track.box, neighbors) && track.observations >= 2;
      const reliable = !track.misses && track.error <= (partial ? 24 : 21) && track.template.offsets.length >= 8;
      return { ...track.box, reliable, track };
    });
    this.pending = [];
    const previous = this.previous.concat(this.tentative);
    this.tentative = [];
    return { previous, tentative: this.tentative };
  }

  advance(video) {
    const image = motionImage(this.context, video);
    if (this.reference) {
      // Retain a bounded path for objects appearing for the first
      // time while inference is busy. Never enqueue another inference.
      this.pending.push(image);
      if (this.pending.length > 12) this.pending = this.pending.filter((_, i) => i % 2 === 0);
    }
    for (const track of this.tracks) matchMotion(track, image);
  }

  commit(samples) {
    const now = performance.now();
    // Allow two slow analysis passes with scheduling headroom. Motion still
    // has to be verified every pass. Do not extend through a stalled camera.
    if (this.lastCommit !== undefined) {
      const elapsed = now - this.lastCommit;
      this.holdMs = Math.min(2000, Math.max(1100, elapsed * 2.5, this.holdMs * 0.9));
    }
    this.lastCommit = now;
    this.recent = this.recent.filter(old => now - old.lastSeen < 2400);
    const observed = samples.filter(sample => {
      if (spansNeighbors(sample, this.previous)) return false;
      // The visible corner of a still-tracked object can trigger a high-score
      // crop of a different class. Prefer the verified full region in that case.
      return !this.previous.some(old => old.reliable && old.track.observations >= 2 &&
        sample.area < 0.26 * old.area && intersectionArea(old, sample) > 0.9 * sample.area &&
        !this.previous.some(other => other !== old && intersectionOverUnion(sample, other) > 0.5));
    });
    const matches = associateObjects(observed, this.previous.concat(this.recent));
    const assigned = new Set(matches.values());
    const image = this.reference;
    const tracks = observed.map(sample => {
      const old = matches.get(sample);
      const crowded = touching(sample, observed) || (old && touching(old, this.previous));
      const origin = old ? stabilize(sample, old, crowded) : sample;
      const box = { ...origin, capture: sample, id: old?.id ?? this.nextId++ };
      const track = {
        origin, box, template: makeTemplate(image, sample, observed), dx: 0, dy: 0, zoom: 0, misses: 0,
        observations: (old?.track?.observations ?? 0) + 1, lastSeen: now, gaps: 0
      };
      if (old?.track && !old.track.misses && this.pending.length) {
        // Carry the displacement accumulated during inference into the new box.
        const current = old.track.box;
        track.dx = (current.left + current.right - old.left - old.right) * image.width / 2;
        track.dy = (current.top + current.bottom - old.top - old.bottom) * image.height / 2;
        const ratio = Math.sqrt(current.area / old.area);
        track.zoom = Math.max(-6, Math.min(6, Math.round((ratio - 1) / scaleStep)));
        moveBox(track);
        matchMotion(track, this.pending[this.pending.length - 1]);
      } else {
        for (const step of this.pending) matchMotion(track, step);
      }
      return track;
    });
    // Keep a verified trajectory briefly through a missed detection, only
    // while its independent image points still move with the object.
    for (const old of this.previous) {
      const track = old.track;
      if (assigned.has(old) || !old.reliable || track.observations < 2 ||
          track.misses || track.gaps >= 3 || now - track.lastSeen > this.holdMs) continue;
      if (observed.some(sample => !matches.has(sample) && duplicateProposal(sample, old))) continue;
      track.gaps++;
      track.box = { ...track.box, held: true };
      tracks.push(track);
    }
    this.rememberLost(tracks, now);
    this.tracks = tracks.sort((a, b) => a.box.id - b.box.id);
    this.previous = [];
    this.pending = [];
    this.reference = null;
    return this.visible();
  }

  // Never render these entries without a fresh detection.
  rememberLost(active, now) {
    const activeIds = new Set(active.map(track => track.box.id));
    this.recent = this.recent.filter(old => !activeIds.has(old.id));
    for (const track of this.tracks) {
      if (activeIds.has(track.box.id) || track.observations < 2 || now - track.lastSeen >= 2400) continue;
      this.recent.unshift({ ...track.box, lost: true, lastSeen: track.lastSeen });
    }
    this.recent.length = Math.min(this.recent.length, 12);
  }

  isVisible(track, now) {
    return track.misses < 3 && (!track.box.held || now - track.lastSeen <= this.holdMs);
  }

  visible() {
    const now = performance.now();
    return this.tracks.filter(track => this.isVisible(track, now)).map(track => track.box);
  }
}
