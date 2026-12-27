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
  // Suppress aliasing from downsampling the live preview before matching.
  const smooth = pixels.slice();
  for (let y = 1; y < height - 1; y++) {
    for (let i = y * width + 1, end = (y+1)*width - 1; i < end; i++) {
      smooth[i] = (4*pixels[i]+2*(pixels[i-1]+pixels[i+1]+pixels[i-width]+pixels[i+width])+
        pixels[i-width-1]+pixels[i-width+1]+pixels[i+width-1]+pixels[i+width+1]) >> 4;
    }
  }
  return { pixels: smooth, width, height };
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
  const shared = neighbors.filter(other => other !== box && other.left < box.right && other.right > box.left &&
    other.top < box.bottom && other.bottom > box.top)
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
  search(cx, cy, 3, 1);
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

// Coordinates can support a new camera proposal. The CNNs only receive
// the current pixels. Never use a past label or redisplay a missing box.
class MotionTracker {
  constructor() {
    this.context = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    this.tracks = [];
    this.pending = [];
  }
  capture(frame) {
    this.reference = motionImage(this.context, frame);
    for (const t of this.tracks) matchMotion(t, this.reference);
    // Keep only display geometry. A delayed pass can reuse the displacement
    // already measured from its capture frame to the latest preview.
    this.positions = this.tracks.filter(t => !t.misses).map(t => ({
      track: t, left: t.box.left, top: t.box.top, right: t.box.right, bottom: t.box.bottom
    }));
    this.pending = [];
  }
  advance(video) {
    const image = motionImage(this.context, video);
    if (this.reference) {
      // Retain a bounded path for objects appearing for the first
      // time while inference is busy. Never enqueue another inference.
      this.pending.push(image);
      if (this.pending.length > 24) this.pending = this.pending.filter((_, i) => i % 2 === 0);
    }
    for (const track of this.tracks) matchMotion(track, image);
  }

  confirmedPositions() {
    return this.positions.filter(p=>!p.track.unconfirmed)
      .map(({left,top,right,bottom})=>({left,top,right,bottom}));
  }
  commit(samples, liveCamera=false) {
    this.tracks = samples.map(sample => {
      const track = {
        box: { ...sample, capture: sample }, origin: sample,
        template: makeTemplate(this.reference, sample, samples), dx: 0, dy: 0, zoom: 0, misses: 0
      };
      const width = sample.right-sample.left, height = sample.bottom-sample.top;
      // A weak camera proposal must recur in the next inference.
      // Compare motion-compensated capture positions, never past labels.
      if (liveCamera && sample.confirm) {
        track.unconfirmed = !this.positions.some(p=>{
          const intersection=overlap(p,sample);
          const union=sample.area+(p.right-p.left)*(p.bottom-p.top)-intersection;
          return intersection>.35*union;
        });
      }
      const same = this.positions.filter(p => !p.track.misses &&
        Math.max(Math.abs(sample.left-p.left),Math.abs(sample.right-p.right)) < width*0.15 &&
        Math.max(Math.abs(sample.top-p.top),Math.abs(sample.bottom-p.bottom)) < height*0.15);
      if (same.length === 1 && this.pending.length) {
        const p = same[0], now = p.track.box;
        track.dx = (now.left+now.right-p.left-p.right)*this.reference.width/2;
        track.dy = (now.top+now.bottom-p.top-p.bottom)*this.reference.height/2;
        const ratio = Math.sqrt(now.area / ((p.right-p.left)*(p.bottom-p.top)));
        track.zoom = Math.max(-6,Math.min(6,Math.round((ratio-1)/scaleStep)));
        moveBox(track);
        matchMotion(track,this.pending.at(-1));
      } else {
        for (const step of this.pending) matchMotion(track, step);
      }
      return track;
    });
    this.pending = [];
    this.reference = null;
    return this.visible();
  }
  visible() {
    return this.tracks.filter(t => !t.unconfirmed && t.misses < 3 && t.box.area > 0).map(t => t.box);
  }
}
