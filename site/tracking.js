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
function makeTemplate(image, box) {
  const { pixels, width, height } = image;
  const x0 = Math.max(1, Math.round(box.left * width));
  const y0 = Math.max(1, Math.round(box.top * height));
  const x1 = Math.min(width - 1, Math.round(box.right * width));
  const y1 = Math.min(height - 1, Math.round(box.bottom * height));
  const offsets = [];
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
      if (point >= 0) offsets.push(point);
    }
  }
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
      error += Math.min(60, Math.abs(pixels[offsets[i]] - image.pixels[template.offsets[i] + shift]));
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
  if (best > 29) {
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

// Compare at the capture timestamp. Each previous track can support just one
// detection, even for two objects sharing the same class.
function associateObjects(samples, previous) {
  const pairs = [];
  for (const sample of samples) {
    for (const old of previous) {
      const overlap = intersectionOverUnion(old, sample);
      if (overlap < 0.28) continue;
      const similarity = featureSimilarity(old.feature, sample.feature);
      if (similarity >= 0.58) pairs.push({ sample, old, weight: overlap * similarity });
    }
  }
  const matches = new Map();
  const used = new Set();
  for (const { sample, old } of pairs.sort((a, b) => b.weight - a.weight)) {
    if (used.has(old) || matches.has(sample)) continue;
    matches.set(sample, old);
    used.add(old);
  }
  return matches;
}

function stabilize(sample, old) {
  const overlap = intersectionOverUnion(old, sample);
  const amount = overlap > 0.8 ? 0.55 : 0.2;
  const box = { ...sample };
  for (const edge of ["left", "right", "top", "bottom"]) {
    box[edge] += (old[edge] - box[edge]) * amount;
  }
  box.area = (box.right - box.left) * (box.bottom - box.top);
  const memory = sample.score > 0.85 ? 0.22 : 0.58;
  box.values = sample.values.map((value, i) => value + (old.values[i] - value) * memory);
  box.score = Math.max(...box.values);
  box.index = box.values.indexOf(box.score);
  return box;
}

class MotionTracker {
  constructor() {
    this.context = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    this.tracks = [];
    this.pending = [];
    this.tentative = [];
  }

  capture(frame) {
    this.reference = motionImage(this.context, frame);
    for (const track of this.tracks) matchMotion(track, this.reference);
    this.previous = this.tracks.filter(track => track.misses < 3).map(track => ({
      ...track.box, reliable: track.error < 15 && track.template.offsets.length >= 10, track
    }));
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
    const matches = associateObjects(samples, this.previous);
    const image = this.reference;
    this.tracks = samples.map(sample => {
      const old = matches.get(sample);
      const origin = old ? stabilize(sample, old) : sample;
      const box = { ...origin, capture: sample };
      const track = { origin, box, template: makeTemplate(image, sample), dx: 0, dy: 0, zoom: 0, misses: 0 };
      if (old && !old.track.misses && this.pending.length) {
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
    this.previous = [];
    this.pending = [];
    this.reference = null;
    return this.visible();
  }

  visible() {
    return this.tracks.filter(track => track.misses < 3).map(track => track.box);
  }
}
