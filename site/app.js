"use strict";

const byId = id => document.getElementById(id);
const video = byId("preview");
const fileInput = byId("file");
const threshold = byId("threshold");
const labels = materials.map(material => material.name);
const focusArea = byId("focus-area");
const marks = byId("boxes");
const viewerTools = document.querySelector(".viewer-tools");
const center = { x: 0.5, y: 0.5 };
let target = null;
const historyLimit = 600;
let frame = document.createElement("canvas");
let resultFrame = document.createElement("canvas");
let canLearn = false;
const detectorContext = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
const materialCanvas = document.createElement("canvas");
materialCanvas.width = materialCanvas.height = 224;
const materialContext = materialCanvas.getContext("2d", { willReadFrequently: true });
const percent = value => Math.round(value * 100) + "%";
const timeFormat = new Intl.DateTimeFormat("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

let active = null;
let sessionPromise;
let objects = null;
let busy = false;
let analysisTimer = null;
let totalSamples = 0;
const history = [];

const rows = materials.map(({ name, color }) => {
  const row = document.createElement("li");
  const label = document.createElement("span");
  const track = document.createElement("span");
  const fill = document.createElement("span");
  const value = document.createElement("span");
  row.style.setProperty("--material", color);
  label.textContent = name;
  track.className = "track";
  fill.className = "fill";
  value.className = "score";
  track.setAttribute("role", "meter");
  track.setAttribute("aria-label", name);
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", "100");
  track.append(fill);
  row.append(label, track, value);
  byId("scores").append(row);
  return { track, fill, value };
});

function updateMode() {
  const single = Boolean(target);
  byId("single").setAttribute("aria-pressed", String(single));
  byId("multi").setAttribute("aria-pressed", String(!single));
  byId("mode-help").textContent = single
    ? "Chạm vào vật cần nhận dạng. Mặc định chọn vật gần tâm."
    : "Quét toàn khung hình và gắn nhãn cho từng vật.";
  byId("score-help").textContent = single
    ? "Độ tin cậy của 7 nhóm cho vật đang chọn."
    : "Độ tin cậy cao nhất của từng nhóm trong khung hình.";
  focusArea.hidden = !single || !active;
  if (single) {
    byId("reticle").style.left = target.x * 100 + "%";
    byId("reticle").style.top = target.y * 100 + "%";
  }
}

function changeTarget(point) {
  target = point;
  updateMode();
  if (active?.session) byId("analysis-state").textContent = "Đang phân tích khung hình…";
  resetFrame();
}

byId("single").addEventListener("click", () => { if (!target) changeTarget(center); });
byId("multi").addEventListener("click", () => { if (target) changeTarget(null); });
focusArea.addEventListener("click", event => {
  if (!event.detail) return changeTarget(center);
  const bounds = focusArea.getBoundingClientRect();
  changeTarget({ x: (event.clientX - bounds.left) / bounds.width, y: (event.clientY - bounds.top) / bounds.height });
});
focusArea.addEventListener("keydown", event => {
  const steps = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  if (!target || (!steps[event.key] && event.key !== "Home")) return;
  event.preventDefault();
  if (event.key === "Home") return changeTarget(center);
  const [dx, dy] = steps[event.key];
  const move = (value, step) => Math.max(0, Math.min(1, value + 0.05 * step));
  changeTarget({ x: move(target.x, dx), y: move(target.y, dy) });
});

// Measure only on a new prediction or resize. Between CNN passes, update
// transforms without querying layout or rebuilding the seven score bars.
let overlayWidth = 0;
let overlayHeight = 0;
let overlays = [];
function measureOverlay() {
  overlayWidth = marks.clientWidth;
  overlayHeight = marks.clientHeight;
  overlays = [...marks.querySelectorAll(".object-tag")].map((tag, i) => {
    const box = tag.previousElementSibling;
    const { left, right, top, bottom } = objects[i];
    return { tag, box, w: tag.offsetWidth, h: tag.offsetHeight, baseW: right - left, baseH: bottom - top };
  });
  for (const { box, baseW, baseH } of overlays) {
    box.style.width = baseW * 100 + "%";
    box.style.height = baseH * 100 + "%";
  }
  positionOverlay();
}

function positionOverlay() {
  const width = overlayWidth;
  const height = overlayHeight;
  if (!objects?.length || !width || !height) return;
  const placed = [];
  overlays.forEach(({ box, tag, w, h, baseW, baseH }, index) => {
    const { left, right, top, bottom } = objects[index];
    box.style.transform = "translate3d(" + left * width + "px," + top * height + "px,0) " +
      "scale(" + (right - left) / baseW + "," + (bottom - top) / baseH + ")";
    const xs = [left * width, right * width - w];
    const ys = [top * height - h, top * height, bottom * height - h, bottom * height];
    let best;
    for (const y of ys) {
      for (const x of xs) {
        const l = Math.max(0, Math.min(width - w, x));
        const t = Math.max(0, Math.min(height - h, y));
        let overlap = 0;
        for (const rect of placed) {
          overlap += Math.max(0, Math.min(l + w, rect.r) - Math.max(l, rect.l)) *
            Math.max(0, Math.min(t + h, rect.b) - Math.max(t, rect.t));
        }
        if (!best || overlap < best.overlap) best = { l, t, r: l + w, b: t + h, overlap };
        if (!overlap) break;
      }
      if (!best.overlap) break;
    }
    placed.push(best);
    tag.style.transform = "translate3d(" + best.l + "px," + best.t + "px,0)";
  });
}
new ResizeObserver(measureOverlay).observe(marks);

function renderScores() {
  const cutoff = Number(threshold.value) / 100;
  byId("cutoff").textContent = percent(cutoff);
  const peaks = materials.map(() => 0);
  byId("teach").disabled = !canLearn || !objects?.some(item => !item.held);
  let markIndex = 0;
  let accepted = 0;
  let held = 0;
  for (const object of objects ?? []) {
    const { index, score } = object;
    const material = materials[index];
    const certain = !object.held && score >= cutoff;
    if (object.held) held++;
    if (certain) accepted++;
    if (!object.held) peaks[index] = Math.max(peaks[index], score);
    let box = marks.children[markIndex++];
    let tag = marks.children[markIndex++];
    if (!box) {
      box = document.createElement("div");
      tag = document.createElement("span");
      tag.className = "object-tag";
      marks.append(box, tag);
    }
    box.className = certain ? "object-box" : "object-box uncertain";
    box.style.setProperty("--material", material.color);
    tag.style.setProperty("--material", material.color);
    const title = material.name + " " + percent(score) + (object.held ? " · Đang bám" : certain ? "" : " ?");
    if (tag.textContent !== title) tag.textContent = title;
  }
  while (marks.children.length > markIndex) marks.lastElementChild.remove();
  measureOverlay();
  const selected = target && objects?.[0];
  rows.forEach(({ track, fill, value }, index) => {
    const amount = percent(selected ? selected.values[index] : peaks[index]);
    fill.style.width = amount;
    value.textContent = objects ? amount : "—";
    track.setAttribute("aria-valuenow", amount.slice(0, -1));
  });
  const label = byId("label");
  const confidence = byId("confidence");
  if (!objects?.length) {
    label.textContent = objects ? "Chưa thấy vật" : "Chờ khung hình";
    confidence.textContent = objects ? "Đưa vật vào gần camera hoặc chọn khung hình khác." : "";
  } else if (selected) {
    label.textContent = labels[selected.index] + " · " + percent(selected.score);
    confidence.textContent = accepted ? "Đạt ngưỡng nhận dạng" : "Chưa chắc chắn · Dưới ngưỡng";
  } else {
    label.textContent = objects.length + " vật được phát hiện";
    confidence.textContent = accepted + " vật đạt ngưỡng · " + (objects.length - accepted - held) +
      " vật chưa chắc chắn" + (held ? " · " + held + " vật đang được theo dõi" : "");
  }
}

function recordSample(source, frameTime) {
  const now = performance.now();
  if (now - source.lastLog < 1000) return;
  const measured = objects.filter(object => !object.held);
  if (!measured.length) return;
  source.lastLog = now;
  const timestamp = new Date();
  for (const object of measured) {
    const bounds = object.capture ?? object;
    history.push({
      left: bounds.left, top: bounds.top, right: bounds.right, bottom: bounds.bottom,
      score: object.score, values: object.values, name: materials[object.index].name,
      accepted: object.score >= Number(threshold.value) / 100,
      timestamp, mode: source.file ? "Video" : "Camera",
      recognition: target ? "Một vật" : "Nhiều vật",
      videoSecond: source.file ? frameTime : null, cutoff: Number(threshold.value)
    });
  }
  if (history.length > historyLimit) history.splice(0, history.length - historyLimit);
  totalSamples += measured.length;
  byId("export").disabled = false;
  byId("summary").textContent = "Đã ghi " + totalSamples + " mẫu · " + history.length + " mẫu trong CSV · Bảng hiển thị 8 mẫu gần nhất.";
  const displayRows = history.slice(-8).reverse().map(entry => {
    const row = document.createElement("tr");
    const cells = [
      timeFormat.format(entry.timestamp),
      entry.videoSecond === null ? entry.mode : entry.mode + " · " + entry.videoSecond.toFixed(1) + " s",
      entry.recognition, entry.name, percent(entry.score), entry.accepted ? "Chấp nhận" : "Chưa chắc chắn"
    ];
    for (const value of cells) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  byId("history").replaceChildren(...displayRows);
}

function exportCsv() {
  const csvRow = fields => fields.map(value => '"' + String(value ?? "").replaceAll('"', '""') + '"').join(",");
  const headings = ["Thời điểm (UTC)", "Nguồn", "Giây trong video", "Nhóm dự đoán", "Điểm", "Ngưỡng (%)", "Chấp nhận", "Trái (0–1)", "Trên (0–1)", "Phải (0–1)", "Dưới (0–1)", ...labels];
  headings.push("Chế độ nhận dạng");
  const records = history.map(entry => csvRow([
    entry.timestamp.toISOString(),
    entry.mode,
    entry.videoSecond?.toFixed(3),
    entry.name,
    entry.score.toFixed(6),
    entry.cutoff,
    entry.accepted ? "Có" : "Không",
    ...[entry.left, entry.top, entry.right, entry.bottom].map(value => value.toFixed(5)),
    ...entry.values.map(value => value.toFixed(6)),
    entry.recognition
  ]));
  const blob = new Blob(["\uFEFF", [csvRow(headings), ...records].join("\r\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sortlab-" + new Date().toISOString().slice(0, 10) + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function stop(message = "Đã dừng nguồn hình ảnh.", leavingPage = false) {
  const previous = active;
  stopMotion(previous);
  active = null;
  viewerTools.hidden = true;
  focusArea.hidden = true;
  closeViewer(leavingPage);
  clearInterval(previous?.cameraTimer);
  cancelFrameProbe(previous);
  byId("resume-camera").hidden = true;
  byId("retry-analysis").hidden = true;
  byId("analysis-state").hidden = true;
  byId("expand").disabled = true;
  clearTimeout(analysisTimer);
  analysisTimer = null;
  previous?.stream?.getTracks().forEach(track => track.stop());
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (previous?.url) URL.revokeObjectURL(previous.url);
  video.controls = false;
  video.hidden = true;
  byId("playback").hidden = true;
  byId("stage").style.removeProperty("--ratio");
  byId("placeholder").hidden = false;
  byId("stop").disabled = true;
  byId("mode").textContent = "Đang chờ";
  byId("status").textContent = message;
  objects = null;
  renderScores();
}

function loadModel() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      if (!window.ort) throw new Error("Thiếu thư viện ONNX Runtime.");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = typeof Worker === "function";
      ort.env.wasm.wasmPaths = new URL("assets/", document.baseURI).href;
      async function load(name) {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 90_000);
        let bytes;
        try {
          const response = await fetch("assets/" + name, { signal: controller.signal });
          if (!response.ok) throw new Error("Không tải được " + name);
          bytes = await response.arrayBuffer();
        } finally {
          clearTimeout(timeout);
        }
        return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      }
      let detectorInfo=DetectorHub.desired;
      let detector;
      try {
        detector=detectorInfo.version ? await DetectorHub.open(detectorInfo) : await load("detector.onnx");
        detectorStatus(detectorInfo);
      } catch (error) {
        if (!detectorInfo.version) throw error;
        detectorInfo=DetectorHub.base;
        detector=await load("detector.onnx");
        detectorStatus(detectorInfo," · Chưa tải được bản mới");
      }
      try {
        return { detector, detectorInfo, classifier: await load("material-features-v1.onnx") };
      } catch (error) {
        await detector.release();
        throw error;
      }
    })().catch(error => {
      sessionPromise = undefined;
      console.error(error);
      throw new Error("Không tải được CNN. Kiểm tra kết nối rồi mở lại nguồn.");
    });
  }
  return sessionPromise;
}

function sourceError(error) {
  const messages = {
    NotAllowedError: "Hãy cấp quyền camera trong trình duyệt rồi thử lại.",
    NotFoundError: "Không tìm thấy camera.",
    NotReadableError: "Camera đang bận hoặc bị hệ điều hành chặn.",
    NotSupportedError: "Không đọc được nguồn này. Với video, hãy thử MP4 hoặc WebM."
  };
  return messages[error.name] ?? error.message;
}

function cancelFrameProbe(source) {
  if (source?.probe != null) {
    video.cancelVideoFrameCallback(source.probe);
    source.probe = null;
  }
}

function cameraTrack(source) {
  return source.stream?.getVideoTracks().find(track => track.readyState === "live");
}

function promptCamera(source, message) {
  source.cameraBlocked = true;
  byId("status").textContent = message;
  byId("resume-camera").hidden = false;
  resetFrame();
}

async function playCamera(source) {
  const attempt = (source.playAttempt || 0) + 1;
  source.playAttempt = attempt;
  try {
    if (video.paused || video.ended) await video.play();
    if (active !== source || source.playAttempt !== attempt || document.hidden) return;
    byId("resume-camera").hidden = true;
    byId("status").textContent = "Camera đang hoạt động.";
    scheduleAnalysis();
  } catch (error) {
    if (active === source && source.playAttempt === attempt && !document.hidden && error.name !== "AbortError") {
      promptCamera(source, "Camera đang tạm dừng. Bấm Tiếp tục camera để phát lại.");
    }
  }
}

async function resumeCamera(source = active) {
  if (!source || active !== source || source.file || document.hidden ||
      source.opening || source.cameraBlocked) return;
  source.opening = true;
  try {
    if (!cameraTrack(source)) {
      if (!navigator.mediaDevices?.getUserMedia) throw Error("Trình duyệt cần hỗ trợ camera qua HTTPS.");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      if (active !== source) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      cancelFrameProbe(source);
      source.stream = stream;
      const track = cameraTrack(source);
      if (!track) throw Error("Camera chưa cung cấp hình ảnh.");
      track.addEventListener("ended", () => {
        if (active === source && source.stream === stream) {
          byId("status").textContent = "Đang kết nối lại camera…";
          resetFrame();
          resumeCamera(source);
        }
      });
      track.addEventListener("unmute", () => {
        if (active === source && source.stream === stream) resumeCamera(source);
      });
      video.srcObject = stream;
      source.reattached = false;
      resetFrame();
    }
    playCamera(source);
  } catch (error) {
    if (active === source && !document.hidden && error.name !== "AbortError") {
      promptCamera(source, sourceError(error) + " Bấm Tiếp tục camera để thử lại.");
    }
  } finally {
    source.opening = false;
  }
}

// Probe a presented frame at most once per timer tick. Display transitions on
// mobile can leave a live track attached to a video element that no longer paints.
function checkCamera(source) {
  if (active !== source || source.cameraBlocked || document.hidden || source.opening) return;
  if (!cameraTrack(source) || video.paused || video.ended) {
    cancelFrameProbe(source);
    resumeCamera(source);
    return;
  }
  if (!video.requestVideoFrameCallback) return;
  const area = video.getBoundingClientRect();
  if (area.bottom <= 0 || area.top >= innerHeight || !area.width) {
    cancelFrameProbe(source);
    return;
  }
  if (source.probe == null) {
    source.probeStarted = performance.now();
    source.probe = video.requestVideoFrameCallback(() => {
      source.probe = null;
      source.reattached = false;
    });
  } else if (performance.now() - source.probeStarted > 5000) {
    cancelFrameProbe(source);
    if (source.reattached) {
      promptCamera(source, "Camera chưa gửi khung hình mới. Bấm Tiếp tục camera để kết nối lại.");
      return;
    }
    source.reattached = true;
    video.srcObject = source.stream;
    resetFrame();
    resumeCamera(source);
  }
}

byId("resume-camera").addEventListener("click", () => {
  const source = active;
  if (!source || source.file) return;
  source.cameraBlocked = false;
  if (source.reattached) {
    source.stream?.getTracks().forEach(track => track.stop());
    source.reattached = false;
  }
  resumeCamera(source);
});

async function prepareAnalysis(source) {
  if (!source || active !== source || source.loading) return;
  syncSharedModel();
  source.loading = true;
  source.failures = 0;
  byId("retry-analysis").hidden = true;
  byId("analysis-state").textContent = "Đang chuẩn bị mô hình nhận dạng…";
  try {
    const session = await loadModel();
    if (active !== source) return;
    source.session = session;
    updateDetector();
    byId("analysis-state").textContent = "CNN đã sẵn sàng · Đang chờ khung hình.";
    resetFrame();
  } catch (error) {
    if (active === source) {
      byId("analysis-state").textContent = "Chưa tải được mô hình. Kiểm tra kết nối rồi thử lại nhận dạng.";
      byId("retry-analysis").hidden = false;
    }
  } finally {
    source.loading = false;
  }
}
byId("retry-analysis").addEventListener("click", () => prepareAnalysis(active));

let swapping=false;
function detectorStatus(info,detail=""){
  byId("detector-status").textContent=(info.version?"YOLO v"+info.version:"YOLO gốc")+detail;
}
async function updateDetector(){
  const session=active?.session;
  if(swapping || !session)return;
  const desired=DetectorHub.desired;
  if(DetectorHub.same(desired,session.detectorInfo)) {detectorStatus(desired);return;}
  swapping=true;
  detectorStatus(session.detectorInfo," · Đang cập nhật");
  try{
    const next=await DetectorHub.open(desired);
    // The current camera and inference loop keep running during download.
    while(busy && active?.session===session) await new Promise(resolve=>setTimeout(resolve,20));
    if(active?.session!==session || !DetectorHub.same(desired,DetectorHub.desired)){
      await next.release();return;
    }
    const old=session.detector;
    session.detector=next;
    session.detectorInfo=desired;
    detectorStatus(desired);
    resetFrame();
    await old.release();
  }catch{
    detectorStatus(session.detectorInfo," · Chưa tải được bản mới");
  }finally{swapping=false;}
}
function syncSharedModel() {
  SortCloud.sync(() => { if (active?.session) resetFrame(); });
  DetectorHub.check().then(info=>{
    if(active?.session)updateDetector();
    else detectorStatus(info);
  }).catch(()=>{detectorStatus(active?.session?.detectorInfo||DetectorHub.desired," · Chưa đồng bộ");});
}
syncSharedModel();
window.addEventListener("pageshow", e => { if (e.persisted) syncSharedModel(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) syncSharedModel(); });
setInterval(() => { if (active && !document.hidden) syncSharedModel(); }, 120000);

async function start(file) {
  stop();
  const source = { file, lastFrame: -1, lastLog: -Infinity, revision: 0, passes: 0, failures: 0 };
  active = source;
  if (target) target = center;
  updateMode();
  viewerTools.hidden = false;
  video.playsInline = true;
  video.muted = true;
  byId("mode").textContent = file ? "Video" : "Camera";
  byId("stop").disabled = false;
  byId("expand").disabled = false;
  byId("analysis-state").hidden = false;
  video.hidden = false;
  byId("placeholder").hidden = true;
  byId("playback").hidden = !file;
  if (!file) {
    byId("status").textContent = "Đang mở camera…";
    source.cameraTimer = setInterval(() => checkCamera(source), 1200);
    resumeCamera(source);
    prepareAnalysis(source);
    return;
  }
  source.url = URL.createObjectURL(file);
  video.src = source.url;
  updatePlayback();
  await prepareAnalysis(source);
  if (active !== source) return;
  try {
    await video.play();
  } catch (error) {
    if (active !== source) return;
    if (error.name === "NotAllowedError") byId("status").textContent = "Bấm Phát trên video để phân loại.";
    else if (error.name !== "AbortError") stop(sourceError(error));
  }
}

function scheduleAnalysis(delay = 0) {
  if (analysisTimer !== null || busy || !active?.session || document.hidden) return;
  analysisTimer = setTimeout(classify, delay);
}

function stopMotion(source) {
  if (!source?.motion) return;
  if (source.motionId != null) {
    if (video.requestVideoFrameCallback) video.cancelVideoFrameCallback(source.motionId);
    else cancelAnimationFrame(source.motionId);
  }
  source.motionId = null;
  source.motion = null;
}

function startMotion(source) {
  const motion = new MotionTracker();
  source.motion = motion;
  let nextSample = 0;
  function schedule() {
    source.motionId = video.requestVideoFrameCallback
      ? video.requestVideoFrameCallback(update)
      : requestAnimationFrame(update);
  }
  function update(now) {
    if (source.motion !== motion || active !== source) return;
    source.motionId = null;
    if (document.hidden || video.paused || video.ended || video.seeking) return;
    schedule();
    if (now < nextSample || video.readyState < 2 || (!motion.tracks.length && !motion.reference)) return;
    const start = performance.now();
    try {
      motion.advance(video);
      const visible = motion.visible();
      if (objects && (objects.length !== visible.length || visible.some((o, i) => o !== objects[i]))) {
        objects = visible;
        renderScores();
        updateAnalysisState(source);
      } else {
        positionOverlay();
      }
    } catch (error) {
      // The in-flight CNN result can still be used if the preview is interrupted.
      stopMotion(source);
      console.warn(error);
    }
    nextSample = now + Math.max(30, Math.min(100, (performance.now() - start) * 8));
  }
  schedule();
  return motion;
}

function updateAnalysisState(source) {
  let summary = "Chưa thấy vật trong khung này.";
  if (objects.length) summary = target ? "Đã chọn 1 vật." : objects.length + " vật trong khung này.";
  byId("analysis-state").textContent = "Đã phân tích " + source.passes + " khung · " + summary;
}

function resetFrame() {
  if (!active) return;
  stopMotion(active);
  active.revision++;
  active.lastFrame = -1;
  clearTimeout(analysisTimer);
  analysisTimer = null;
  objects = null;
  renderScores();
  scheduleAnalysis();
}

function updateAspectRatio() {
  if (!active || !video.videoWidth || !video.videoHeight) return;
  if (active.width === video.videoWidth && active.height === video.videoHeight) return;
  active.width = video.videoWidth;
  active.height = video.videoHeight;
  byId("stage").style.setProperty("--ratio", String(video.videoWidth / video.videoHeight));
  resetFrame();
}

async function classify() {
  analysisTimer = null;
  const source = active;
  if (!source?.session || document.hidden) return;
  const live = !source.file;
  const track = live ? cameraTrack(source) : null;
  if (live && (source.cameraBlocked || !track || track.muted || video.paused)) {
    if (!source.cameraBlocked) scheduleAnalysis(250);
    return;
  }
  const frameTime = video.currentTime;
  if (video.seeking || video.readyState < 2 || !video.videoWidth || !video.videoHeight ||
      (!live && source.lastFrame === frameTime)) {
    if (live || (!video.paused && !video.ended)) scheduleAnalysis(150);
    return;
  }

  const started = performance.now();
  const revision = source.revision;
  const isCurrent = () => active === source && source.revision === revision && !video.seeking && !document.hidden;
  source.lastFrame = frameTime;
  busy = true;
  try {
    // Keep an offscreen snapshot for crops while the native video continues playing.
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    if (frame.width !== width || frame.height !== height) {
      frame.width = width;
      frame.height = height;
    }
    frame.getContext("2d").drawImage(video, 0, 0, width, height);
    let motion = null;
    if (!target && !video.paused && !video.ended) {
      if (source.motion && source.motionId == null) stopMotion(source);
      motion = source.motion ?? startMotion(source);
    } else {
      stopMotion(source);
    }
    const evidence = motion?.capture(frame);
    const result = await detectObjects(source.session, frame, detectorContext, materialContext, isCurrent, target, evidence);
    if (!isCurrent()) return;
    const samples = result.map(object => applyExamples(object));
    objects = motion && motion === source.motion ? motion.commit(samples) : samples;
    [frame, resultFrame] = [resultFrame, frame];
    renderScores();
    source.failures = 0;
    source.passes++;
    updateAnalysisState(source);
    recordSample(source, frameTime);
  } catch (error) {
    if (isCurrent()) {
      console.error(error);
      stopMotion(source);
      source.lastFrame = -1;
      source.failures++;
      objects = null;
      renderScores();
      byId("analysis-state").textContent = "Chưa phân tích được khung này · Đang thử lại.";
      if (source.failures >= 3) {
        const failed = source.session;
        source.session = null;
        sessionPromise = undefined;
        Promise.allSettled([failed.detector.release(), failed.classifier.release()]);
        byId("analysis-state").textContent = "Nhận dạng đang gián đoạn. Bấm Thử lại nhận dạng để tiếp tục.";
        byId("retry-analysis").hidden = false;
      }
    }
  } finally {
    busy = false;
    if (source !== active || revision !== source.revision) {
      scheduleAnalysis();
    } else if (live || !video.paused || source.lastFrame !== video.currentTime) {
      // Leave CPU headroom between passes and never accumulate old video frames.
      const elapsed = performance.now() - started;
      scheduleAnalysis(source.failures ? 500 : Math.max(200 - elapsed, Math.min(400, elapsed / 3)));
    }
  }
}

function updatePlayback() {
  if (!active?.file) return;
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  byId("seek").max = duration;
  byId("seek").value = video.currentTime;
  byId("seek").disabled = !duration;
  byId("play").textContent = video.paused || video.ended ? "Phát" : "Tạm dừng";
  const clock = seconds => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
  byId("position").textContent = clock(video.currentTime) + " / " + clock(duration);
}

byId("play").addEventListener("click", async () => {
  if (!active?.file) return;
  if (!video.paused) return video.pause();
  const source = active;
  try { await video.play(); }
  catch (error) { if (active === source) byId("status").textContent = sourceError(error); }
});
byId("seek").addEventListener("input", () => {
  if (active?.file && Number.isFinite(video.duration)) video.currentTime = Number(byId("seek").value);
});
for (const event of ["loadedmetadata", "timeupdate", "durationchange", "play", "pause", "ended"]) {
  video.addEventListener(event, updatePlayback);
}

byId("camera").addEventListener("click", () => start(null));
byId("upload").addEventListener("click", () => fileInput.click());
byId("stop").addEventListener("click", () => stop());
byId("export").addEventListener("click", exportCsv);
threshold.addEventListener("input", renderScores);
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileInput.value = "";
  if (file) start(file);
});
video.addEventListener("playing", () => {
  if (active?.file) byId("status").textContent = "Video · " + active.file.name;
});
video.addEventListener("ended", () => {
  if (active?.file) byId("status").textContent = "Video đã phát hết.";
});
video.addEventListener("error", () => {
  if (active?.file && video.error) stop("Không đọc được video. Hãy thử MP4 hoặc WebM.");
});
video.addEventListener("loadedmetadata", updateAspectRatio);
video.addEventListener("resize", updateAspectRatio);
video.addEventListener("seeking", resetFrame);
for (const event of ["loadeddata", "playing", "pause", "seeked", "ended"]) {
  video.addEventListener(event, () => scheduleAnalysis());
}
function wakeCamera() {
  const source = active;
  if (!source || source.file || document.hidden) return;
  if (video.paused || video.ended || !cameraTrack(source)) resumeCamera(source);
  scheduleAnalysis();
}
video.addEventListener("pause", wakeCamera);
video.addEventListener("webkitendfullscreen", wakeCamera);
window.addEventListener("focus", wakeCamera);
document.addEventListener("visibilitychange", () => {
  cancelFrameProbe(active);
  resetFrame();
  wakeCamera();
});

window.addEventListener("pagehide", () => stop(undefined, true));
updateMode();
renderScores();
