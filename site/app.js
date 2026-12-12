"use strict";

const byId = id => document.getElementById(id);
const video = byId("preview");
const fileInput = byId("file");
const threshold = byId("threshold");
const labels = materials.map(material => material.name);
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

function renderScores() {
  const cutoff = Number(threshold.value) / 100;
  byId("cutoff").textContent = percent(cutoff);
  const peaks = materials.map(() => 0);
  byId("teach").disabled = !canLearn || !objects?.length;
  const marks = byId("boxes");
  let markIndex = 0;
  let accepted = 0;
  for (const object of objects ?? []) {
    const { index, score, left, top, right, bottom } = object;
    const material = materials[index];
    const certain = score >= cutoff;
    if (certain) accepted++;
    peaks[index] = Math.max(peaks[index], score);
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
    box.style.left = left * 100 + "%";
    box.style.top = top * 100 + "%";
    box.style.width = (right - left) * 100 + "%";
    box.style.height = (bottom - top) * 100 + "%";
    tag.style.setProperty("--material", material.color);
    tag.style.left = left < 0.5 ? box.style.left : "auto";
    tag.style.right = left < 0.5 ? "auto" : (1 - right) * 100 + "%";
    tag.style.top = "min(" + box.style.top + ", calc(100% - 1.5rem))";
    tag.textContent = material.name + " " + percent(score) + (certain ? "" : " ?");
  }
  while (marks.children.length > markIndex) marks.lastElementChild.remove();
  rows.forEach(({ track, fill, value }, index) => {
    const amount = percent(peaks[index]);
    fill.style.width = amount;
    value.textContent = objects ? amount : "—";
    track.setAttribute("aria-valuenow", String(Math.round(peaks[index] * 100)));
  });
  byId("label").textContent = objects ? objects.length + " vật được phát hiện" : "Chờ khung hình";
  byId("confidence").textContent = objects?.length
    ? accepted + " vật đạt ngưỡng · " + (objects.length - accepted) + " vật chưa chắc chắn"
    : objects ? "Chưa tìm thấy vùng chứa rác." : "—";
}

function recordSample(source, frameTime) {
  const now = performance.now();
  if (!objects.length || now - source.lastLog < 1000) return;
  source.lastLog = now;
  const timestamp = new Date();
  for (const object of objects) {
    history.push({
      left: object.left, top: object.top, right: object.right, bottom: object.bottom,
      score: object.score, values: object.values, name: materials[object.index].name,
      accepted: object.score >= Number(threshold.value) / 100,
      timestamp, mode: source.file ? "Video" : "Camera",
      videoSecond: source.file ? frameTime : null, cutoff: Number(threshold.value)
    });
  }
  if (history.length > historyLimit) history.splice(0, history.length - historyLimit);
  totalSamples += objects.length;
  byId("export").disabled = false;
  byId("summary").textContent = "Đã ghi " + totalSamples + " mẫu · " + history.length + " mẫu trong CSV · Bảng hiển thị 8 mẫu gần nhất.";
  const displayRows = history.slice(-8).reverse().map(entry => {
    const row = document.createElement("tr");
    const cells = [
      timeFormat.format(entry.timestamp),
      entry.videoSecond === null ? entry.mode : entry.mode + " · " + entry.videoSecond.toFixed(1) + " s",
      entry.name, percent(entry.score), entry.accepted ? "Chấp nhận" : "Chưa chắc chắn"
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
  const records = history.map(entry => csvRow([
    entry.timestamp.toISOString(),
    entry.mode,
    entry.videoSecond?.toFixed(3),
    entry.name,
    entry.score.toFixed(6),
    entry.cutoff,
    entry.accepted ? "Có" : "Không",
    ...[entry.left, entry.top, entry.right, entry.bottom].map(value => value.toFixed(5)),
    ...entry.values.map(value => value.toFixed(6))
  ]));
  const blob = new Blob(["\uFEFF", [csvRow(headings), ...records].join("\r\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sortlab-" + new Date().toISOString().slice(0, 10) + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function stop(message = "Đã dừng nguồn hình ảnh.") {
  const previous = active;
  active = null;
  closeViewer();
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
        const response = await fetch("assets/" + name, { signal: AbortSignal.timeout(90_000) });
        if (!response.ok) throw new Error("Không tải được " + name);
        return ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: ["wasm"] });
      }
      const detector = await load("detector.onnx");
      try {
        return { detector, classifier: await load("material-features-v1.onnx") };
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

async function start(file) {
  stop();
  const source = { file, lastFrame: -1, lastLog: -Infinity, revision: 0 };
  active = source;
  video.playsInline = true;
  video.muted = true;
  byId("mode").textContent = file ? "Video" : "Camera";
  byId("stop").disabled = false;
  try {
    if (file) {
      source.url = URL.createObjectURL(file);
      video.src = source.url;
    } else {
      byId("status").textContent = "Đang mở camera…";
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera cần trang HTTPS hoặc localhost.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      if (active !== source) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      source.stream = stream;
      for (const track of stream.getVideoTracks()) {
        track.addEventListener("ended", () => {
          if (active === source) stop("Camera đã ngắt kết nối.");
        });
      }
      video.srcObject = stream;
    }

    byId("expand").disabled = false;
    video.hidden = false;
    byId("placeholder").hidden = true;
    byId("status").textContent = "Đang tải mô hình CNN…";
    if (!file) await video.play();
    if (active !== source) return;
    const session = await loadModel();
    if (active !== source) return;
    source.session = session;
    byId("playback").hidden = !file;
    updatePlayback();
    scheduleAnalysis();
    if (file) await video.play();
    if (active === source) byId("status").textContent = file ? "Video · " + file.name : "Camera đang hoạt động.";
  } catch (error) {
    if (active !== source) return;
    if (file && error.name === "NotAllowedError") {
      byId("status").textContent = "Bấm Phát trên video để phân loại.";
      return;
    }
    stop(sourceError(error));
  }
}

function scheduleAnalysis(delay = 0) {
  if (analysisTimer !== null || busy || !active?.session || document.hidden) return;
  analysisTimer = setTimeout(classify, delay);
}

function resetFrame() {
  if (!active) return;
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
  byId("stage").style.setProperty("--ratio", String(video.videoWidth / video.videoHeight));
  resetFrame();
}

async function classify() {
  analysisTimer = null;
  const source = active;
  if (!source?.session || document.hidden) return;
  const frameTime = video.currentTime;
  if (video.seeking || video.readyState < 2 || !video.videoWidth || !video.videoHeight ||
      source.lastFrame === frameTime) {
    if (!video.paused && !video.ended) scheduleAnalysis(100);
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
    const result = await detectObjects(source.session, frame, detectorContext, materialContext, isCurrent);
    if (!isCurrent()) return;
    objects = result.map(object => applyExamples(object));
    [frame, resultFrame] = [resultFrame, frame];
    renderScores();
    recordSample(source, frameTime);
  } catch (error) {
    if (isCurrent()) stop("Không phân tích được khung hình. Hãy mở lại nguồn.");
    console.error(error);
  } finally {
    busy = false;
    if (source !== active || revision !== source.revision) {
      scheduleAnalysis();
    } else if (!video.paused || source.lastFrame !== video.currentTime) {
      // Leave CPU headroom between passes and never accumulate old video frames.
      const elapsed = performance.now() - started;
      scheduleAnalysis(Math.max(200 - elapsed, Math.min(400, elapsed / 3)));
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
document.addEventListener("visibilitychange", resetFrame);

window.addEventListener("pagehide", () => stop());
renderScores();
