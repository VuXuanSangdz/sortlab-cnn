"use strict";

const viewer = byId("viewer");
const room = viewer.querySelector(".viewer-space");
const review = byId("review");
let snapshot = null;
const viewEntry = "sortlab-" + Date.now();
let closingEntry = false;

function enterViewport(source) {
  if (!source || !viewer.classList.contains("expanded") || closingEntry) return;
  if (window.history.state?.sortlabViewer !== viewEntry) {
    window.history.pushState({ ...window.history.state, sortlabViewer: viewEntry }, "");
  }
}
window.addEventListener("popstate", () => {
  closingEntry = false;
  showExpanded(Boolean(active && window.history.state?.sortlabViewer === viewEntry));
  wakeCamera();
});

function fullscreenElement() {
  return document.fullscreenElement || document.webkitFullscreenElement;
}

function showExpanded(expanded) {
  viewer.classList.toggle("expanded", expanded);
  document.documentElement.classList.toggle("viewer-open", expanded);
  byId("expand").setAttribute("aria-pressed", String(expanded));
  byId("expand").textContent = expanded ? "Thu nhỏ" : "Toàn màn hình";
  if (expanded) fitViewer();
}

function fitViewer() {
  if (viewer.classList.contains("expanded")) {
    viewer.style.setProperty("--room", room.clientHeight + "px");
  }
}
new ResizeObserver(fitViewer).observe(room);

function exitExpanded(leavingPage = false) {
  showExpanded(false);
  if (!leavingPage && !closingEntry && window.history.state?.sortlabViewer === viewEntry) {
    closingEntry = true;
    window.history.back();
  }
  if (fullscreenElement() === viewer) {
    const exit = document.exitFullscreen || document.webkitExitFullscreen;
    if (exit) Promise.resolve(exit.call(document)).catch(() => {});
  }
}

function closeViewer(leavingPage) {
  if (review.open) review.close();
  exitExpanded(leavingPage);
}

byId("expand").addEventListener("click", async () => {
  if (closingEntry || !active) return;
  if (viewer.classList.contains("expanded")) {
    exitExpanded();
    wakeCamera();
    return;
  }
  const source = active;
  showExpanded(true);
  // Keep mobile capture in the same inline media surface throughout the transition.
  const mobileCamera = !source.file && matchMedia("(pointer: coarse)").matches;
  const request = viewer.requestFullscreen || viewer.webkitRequestFullscreen;
  if (!mobileCamera && request) {
    try {
      await request.call(viewer);
      if (!viewer.classList.contains("expanded") && fullscreenElement() === viewer) exitExpanded();
      return;
    } catch { /* Use the viewport when native fullscreen is unavailable. */ }
  }
  if (active === source) enterViewport(source);
});
for (const event of ["fullscreenchange", "webkitfullscreenchange"]) {
  document.addEventListener(event, () => {
    if (!fullscreenElement() && window.history.state?.sortlabViewer !== viewEntry) showExpanded(false);
    wakeCamera();
  });
}
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !review.open && viewer.classList.contains("expanded")) exitExpanded();
});
video.addEventListener("webkitbeginfullscreen", () => {
  if (video.webkitSetPresentationMode) video.webkitSetPresentationMode("inline");
  else video.webkitExitFullscreen?.();
});

for (const [index, material] of materials.entries()) {
  byId("sample-label").add(new Option(material.name, String(index)));
}

function previewExample() {
  const obj = snapshot.items[Number(byId("sample-object").value)];
  const image = snapshot.image;
  const crop = byId("sample-crop");
  const context = crop.getContext("2d");
  const bounds = obj.capture ?? obj;
  const w = (bounds.right - bounds.left) * image.width;
  const h = (bounds.bottom - bounds.top) * image.height;
  const scale = Math.min(crop.width / w, crop.height / h);
  context.clearRect(0, 0, crop.width, crop.height);
  context.drawImage(image, bounds.left * image.width, bounds.top * image.height, w, h,
    (crop.width - w * scale) / 2, (crop.height - h * scale) / 2, w * scale, h * scale);
  byId("sample-label").value = String(obj.index);
}

byId("teach").addEventListener("click", () => {
  const items = objects;
  if (!items?.length) return;
  const image = document.createElement("canvas");
  image.width = resultFrame.width;
  image.height = resultFrame.height;
  image.getContext("2d").drawImage(resultFrame, 0, 0);
  snapshot = { image, items };
  const options = snapshot.items.map((obj, i) =>
    new Option("Vật " + (i + 1) + " · " + materials[obj.index].name + " " + percent(obj.score), String(i)));
  byId("sample-object").replaceChildren(...options);
  byId("sample-message").textContent = "Kiểm tra nhãn rồi tải ảnh để đưa vào Kho huấn luyện.";
  previewExample();
  review.showModal();
});
byId("sample-object").addEventListener("change", previewExample);
byId("close-review").addEventListener("click", () => review.close());
review.addEventListener("close", () => { snapshot = null; });
byId("save-example").addEventListener("click", () => {
  if (!snapshot) return;
  const { items, image } = snapshot;
  const item = items[Number(byId("sample-object").value)];
  const box = item.capture ?? item;
  const crop = document.createElement("canvas");
  crop.width = Math.max(1, Math.round((box.right - box.left) * image.width));
  crop.height = Math.max(1, Math.round((box.bottom - box.top) * image.height));
  crop.getContext("2d").drawImage(image, -box.left * image.width, -box.top * image.height);
  const link = document.createElement("a");
  link.href = crop.toDataURL("image/jpeg", 0.96);
  link.download = materials[Number(byId("sample-label").value)].name + "-" + Date.now() + ".jpg";
  link.click();
  review.close();
});
