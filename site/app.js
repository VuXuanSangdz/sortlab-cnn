"use strict";

const byId = id => document.getElementById(id);
const video = byId("preview");
const fileInput = byId("file");
const threshold = byId("threshold");
const labels = ["Lon kim loại", "Thủy tinh", "Hữu cơ", "Rác khác", "Giấy", "Chai nhựa", "Nhựa khác"];
const size = 224;
const historyLimit = 600;
const canvas = document.createElement("canvas");
canvas.width = canvas.height = size;
const context = canvas.getContext("2d", { willReadFrequently: true });
const percent = value => Math.round(value * 100) + "%";
const timeFormat = new Intl.DateTimeFormat("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

let active = null;
let sessionPromise;
let scores = null;
let busy = false;
let totalSamples = 0;
const history = [];

const rows = labels.map(label => {
  const row = document.createElement("li");
  const name = document.createElement("span");
  const meter = document.createElement("meter");
  const value = document.createElement("span");
  name.textContent = label;
  value.className = "score";
  meter.min = 0;
  meter.max = 1;
  meter.setAttribute("aria-label", "Điểm dự đoán cho " + label);
  row.append(name, meter, value);
  byId("scores").append(row);
  return { meter, value };
});

function prediction(values) {
  const score = Math.max(...values);
  return {
    score,
    name: labels[values.indexOf(score)],
    accepted: score >= Number(threshold.value) / 100
  };
}

function renderScores() {
  byId("cutoff").textContent = threshold.value + "%";
  for (const [index, { meter, value }] of rows.entries()) {
    meter.value = scores?.[index] ?? 0;
    value.textContent = scores ? percent(scores[index]) : "—";
  }
  if (!scores) {
    byId("label").textContent = "Chờ khung hình";
    byId("confidence").textContent = "—";
    return;
  }
  const { score, name, accepted } = prediction(scores);
  byId("label").textContent = accepted ? name : "Chưa chắc chắn";
  byId("confidence").textContent = accepted ? "Điểm " + percent(score) : name + " · " + percent(score);
}

function recordSample(source, frameTime) {
  const now = performance.now();
  if (now - source.lastLog < 1000) return;
  source.lastLog = now;
  history.push({
    ...prediction(scores),
    values: scores,
    timestamp: new Date(),
    mode: source.file ? "Video" : "Camera",
    videoSecond: source.file ? frameTime : null,
    cutoff: Number(threshold.value)
  });
  if (history.length > historyLimit) history.shift();
  totalSamples++;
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
  const headings = ["Thời điểm (UTC)", "Nguồn", "Giây trong video", "Nhóm dự đoán", "Điểm", "Ngưỡng (%)", "Chấp nhận", ...labels];
  const records = history.map(entry => csvRow([
    entry.timestamp.toISOString(),
    entry.mode,
    entry.videoSecond?.toFixed(3),
    entry.name,
    entry.score.toFixed(6),
    entry.cutoff,
    entry.accepted ? "Có" : "Không",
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
  previous?.stream?.getTracks().forEach(track => track.stop());
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  if (previous?.url) URL.revokeObjectURL(previous.url);
  video.controls = false;
  video.hidden = true;
  byId("placeholder").hidden = false;
  byId("stop").disabled = true;
  byId("mode").textContent = "Đang chờ";
  byId("status").textContent = message;
  scores = null;
  renderScores();
}

function loadModel() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      if (!window.ort) throw new Error("Thiếu thư viện ONNX Runtime.");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL("assets/", document.baseURI).href;
      const response = await fetch("assets/model.onnx", { signal: AbortSignal.timeout(45_000) });
      if (!response.ok) throw new Error("Mô hình trả về HTTP " + response.status);
      return ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: ["wasm"] });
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

    video.hidden = false;
    byId("placeholder").hidden = true;
    byId("status").textContent = "Đang tải mô hình CNN…";
    const session = await loadModel();
    if (active !== source) return;
    source.session = session;
    video.controls = Boolean(file);
    await video.play();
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

function frameTensor() {
  const width = video.videoWidth;
  const height = video.videoHeight;
  const side = Math.min(width, height);
  context.drawImage(video, (width - side) / 2, (height - side) / 2, side, side, 0, 0, size, size);
  const rgba = context.getImageData(0, 0, size, size).data;
  const rgb = new Float32Array(size * size * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i] / 127.5 - 1;
    rgb[j + 1] = rgba[i + 1] / 127.5 - 1;
    rgb[j + 2] = rgba[i + 2] / 127.5 - 1;
  }
  return new ort.Tensor("float32", rgb, [1, size, size, 3]);
}

async function classify() {
  const source = active;
  const frameTime = video.currentTime;
  if (!source?.session || busy || video.seeking || video.readyState < 2 ||
      !video.videoWidth || !video.videoHeight || source.lastFrame === frameTime) return;

  const revision = source.revision;
  source.lastFrame = frameTime;
  busy = true;
  try {
    const session = source.session;
    const result = await session.run({ [session.inputNames[0]]: frameTensor() });
    if (active !== source || source.revision !== revision) return;
    const values = Array.from(result[session.outputNames[0]].data);
    if (values.length !== labels.length || values.some(value => !Number.isFinite(value) || value < 0 || value > 1)) {
      throw new Error("Đầu ra của CNN không hợp lệ.");
    }
    scores = values;
    renderScores();
    recordSample(source, frameTime);
  } catch (error) {
    if (active === source) stop("Không phân loại được khung hình. Hãy thử lại.");
    console.error(error);
  } finally {
    busy = false;
  }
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
video.addEventListener("seeking", () => {
  if (!active?.file) return;
  active.revision++;
  active.lastFrame = -1;
  scores = null;
  renderScores();
});

window.addEventListener("pagehide", () => stop());
setInterval(classify, 250);
renderScores();
