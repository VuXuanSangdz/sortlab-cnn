"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const chromium = require("@sparticuz/chromium");
const puppeteer = require("puppeteer-core");

const mime = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript",
  ".wasm": "application/wasm", ".css": "text/css" };

async function checkOverlay(page, expanded) {
  await page.waitForFunction(wide => {
    const viewer = document.getElementById("viewer");
    const video = document.getElementById("preview");
    const overlay = document.getElementById("boxes");
    const area = overlay.getBoundingClientRect();
    const image = video.getBoundingClientRect();
    const near = (a, b) => Math.abs(a - b) <= 1.5;
    if (viewer.classList.contains("expanded") !== wide || !video.playsInline ||
        document.fullscreenElement === video || (!wide && document.fullscreenElement) ||
        (!wide && area.width >= window.innerWidth) || !area.height ||
        !near(area.height, area.width * video.videoHeight / video.videoWidth) ||
        !["left", "top", "width", "height"].every(key => near(area[key], image[key]))) return false;
    const boxes = [...overlay.querySelectorAll(".object-box")];
    const fills = [...document.querySelectorAll("#scores .fill")];
    if (boxes.length < 2 || new Set(fills.map(fill => getComputedStyle(fill).backgroundColor)).size !== 7) return false;
    const tags = [...overlay.querySelectorAll(".object-tag")].map(tag => tag.getBoundingClientRect());
    if (tags.some((a, i) => tags.slice(i + 1).some(b =>
      Math.min(a.right, b.right) > Math.max(a.left, b.left) + 1 &&
      Math.min(a.bottom, b.bottom) > Math.max(a.top, b.top) + 1))) return false;
    return boxes.length === objects.length && boxes.every((box, i) => {
      const obj = objects[i];
      const rect = box.getBoundingClientRect();
      const border = getComputedStyle(box);
      const tag = box.nextElementSibling;
      return near(rect.left, area.left + obj.left * area.width) &&
        near(rect.top, area.top + obj.top * area.height) &&
        near(rect.right, area.left + obj.right * area.width) &&
        near(rect.bottom, area.top + obj.bottom * area.height) &&
        parseFloat(border.borderLeftWidth) >= 1 &&
        tag.textContent.includes(materials[obj.index].name + " " + percent(obj.score)) &&
        tags[i].left >= area.left - 1 && tags[i].top >= area.top - 1 &&
        tags[i].right <= area.right + 1 && tags[i].bottom <= area.bottom + 1 &&
        border.borderLeftColor === getComputedStyle(tag).backgroundColor &&
        border.borderLeftColor === getComputedStyle(fills[obj.index]).backgroundColor &&
        border.borderLeftColor === getComputedStyle(tag).borderLeftColor;
    });
  }, { timeout: 15000 }, expanded);
}

async function checkSingle(page, side) {
  await page.waitForFunction(expected => {
    if (byId("single").getAttribute("aria-pressed") !== "true" || byId("focus-area").hidden ||
        objects?.length !== 1 || document.querySelectorAll(".object-box").length !== 1) return false;
    const item = objects[0];
    const center = (item.left + item.right) / 2;
    return (expected === "left" ? center < 0.5 : center > 0.5) &&
      byId("label").textContent === materials[item.index].name + " · " + percent(item.score) &&
      rows.every((row, i) => row.value.textContent === percent(item.values[i]));
  }, { timeout: 20000 }, side);
}

async function selectSide(page, side) {
  const rect = await page.$eval("#focus-area", area => {
    const { x, y, width, height } = area.getBoundingClientRect();
    return { x, y, width, height };
  });
  await page.touchscreen.tap(rect.x + rect.width * (side === "left" ? 0.25 : 0.75), rect.y + rect.height / 2);
  await checkSingle(page, side);
}

async function checkOcclusion(page) {
  // Replay the two real camera crops with controlled detector omissions.
  const report = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext("2d");
    const tracker = new MotionTracker();
    const crops = objects.map(o => o.capture ?? o).sort((a, b) => a.left - b.left);
    function draw(step) {
      ctx.fillStyle = "#555";
      ctx.fillRect(0, 0, 640, 480);
      return crops.map((crop, i) => {
        const x = (i === 0 ? 50 + step * 10 : 350 - step * 6);
        const y = 135 + step * 2 + i * 14;
        ctx.drawImage(resultFrame, crop.left * resultFrame.width, crop.top * resultFrame.height,
          (crop.right - crop.left) * resultFrame.width, (crop.bottom - crop.top) * resultFrame.height,
          x, y, 224, 180);
        return { ...crop, left: x / 640, right: (x + 224) / 640, top: y / 480, bottom: (y + 180) / 480,
          area: 224 * 180 / (640 * 480) };
      });
    }
    const both = draw(0);
    tracker.capture(canvas);
    const initial = tracker.commit(both);
    tracker.capture(canvas);
    tracker.commit(both);
    for (let step = 1; step <= 10; step++) {
      draw(step);
      tracker.advance(canvas);
    }
    const overlapping = draw(10);
    tracker.capture(canvas);
    const missing = tracker.commit([overlapping[1]]);
    const kept = missing.length === 2 && missing[0].held && missing[0].index === initial[0].index;
    const apart = draw(9);
    tracker.capture(canvas);
    const restored = tracker.commit([apart[1], apart[0]]);
    const same = restored.length === 2 && restored.every((o, i) =>
      o.id === initial[i].id && o.index === initial[i].index && !o.held);
    // Simulate a slower phone without depending on host CPU speed.
    tracker.lastCommit -= 800;
    for (const track of tracker.tracks) track.lastSeen -= 1250;
    tracker.capture(canvas);
    const slow = tracker.commit([]);
    const stayed = slow.length === 2 && slow.every(o => o.held);
    for (const track of tracker.tracks) track.lastSeen -= 850;
    const timeLimit = tracker.visible().length === 0;
    tracker.capture(canvas);
    tracker.commit(apart);
    tracker.capture(canvas);
    tracker.commit(apart);
    for (let gap = 0; gap < 4; gap++) {
      tracker.capture(canvas);
      tracker.commit([]);
    }
    const expired = tracker.visible().length === 0;
    tracker.capture(canvas);
    const again = tracker.commit([apart[1], apart[0]]);
    const reacquired = again.length === 2 && again.every((o, i) =>
      o.id === initial[i].id && o.index === initial[i].index && !o.held);
    return { kept, same, stayed, timeLimit, expired, reacquired };
  });
  assert.deepEqual(report, {
    kept: true, same: true, stayed: true, timeLimit: true, expired: true, reacquired: true
  });
  console.log("Partial occlusion, track identity, recovery and expiry verified.");
}

async function checkTracking(page) {
  await page.evaluate(async () => {
    await window.testClip;
    window.movePair(0);
  });
  await page.waitForFunction(() => video.videoHeight === 480 && objects?.length === 2 &&
    objects.some(o => o.index === 0 && o.bottom < 0.55) && objects.some(o => o.top > 0.45));
  await checkOcclusion(page);
  await page.evaluate(() => {
    const detect = window.detectObjects;
    window.detectObjects = async (...args) => {
      window.detectObjects = detect;
      const result = await detect(...args);
      await new Promise(resolve => { window.finishPass = resolve; });
      return result;
    };
  });
  await page.waitForFunction(() => window.finishPass);
  const report = await page.evaluate(async () => {
    const initialPass = active.passes;
    function positions() {
      const area = byId("boxes").getBoundingClientRect();
      return [...document.querySelectorAll(".object-box")].map(box => {
        const rect = box.getBoundingClientRect();
        return {
          x: (rect.left + rect.width / 2 - area.left) * 640 / area.width,
          y: (rect.top + rect.height / 2 - area.top) * 480 / area.height,
          width: rect.width,
          color: getComputedStyle(box).borderLeftColor
        };
      }).sort((a, b) => a.y - b.y);
    }
    const before = positions();
    const errors = [];
    for (let step = 1; step <= 12; step++) {
      window.movePair(step);
      await new Promise(resolve => video.requestVideoFrameCallback(() => video.requestVideoFrameCallback(resolve)));
      const pair = positions();
      if (pair.length !== 2 || pair.some((item, i) => item.color !== before[i].color)) {
        throw Error("Lost or duplicated a moving object, or swapped its color");
      }
      for (const [i, item] of pair.entries()) {
        const sign = i === 0 ? 1 : -1;
        errors.push(Math.hypot(item.x - before[i].x - sign * step * 7, item.y - before[i].y - sign * step * 3));
      }
    }
    for (const zoom of [1.04, 1.08, 1.12, 1.16]) {
      window.movePair(12, zoom);
      await new Promise(resolve => video.requestVideoFrameCallback(() => video.requestVideoFrameCallback(resolve)));
    }
    const zoomed = positions();
    const scale = zoomed[0].width / before[0].width;
    const fixed = zoomed[1].width / before[1].width;
    for (const zoom of [1.12, 1.08, 1.04, 1]) {
      window.movePair(12, zoom);
      await new Promise(resolve => video.requestVideoFrameCallback(() => video.requestVideoFrameCallback(resolve)));
    }
    const passes = active.passes - initialPass;
    window.finishPass();
    return { initialPass, passes, scale, fixed, averageError: errors.reduce((a, b) => a + b, 0) / errors.length };
  });
  assert.equal(report.passes, 0);
  assert.ok(report.averageError < 12, JSON.stringify(report));
  assert.ok(Math.abs(report.scale - 1.16) < 0.075 && Math.abs(report.fixed - 1) < 0.075, JSON.stringify(report));
  await page.waitForFunction(previous => active.passes > previous && objects?.length === 2, {}, report.initialPass);
  assert.ok(await page.evaluate(() => objects.every(o => {
    const x = (o.left + o.right) * 320;
    return Math.abs(x - (o.index === 0 ? 229 : 411)) < 18;
  })), "Late inference must not rewind the boxes");
  await checkOverlay(page, false);
  await page.evaluate(() => window.movePair(null));
  await page.waitForFunction(() => objects?.length === 0 && !document.querySelector(".object-box"));
  await page.evaluate(() => window.swapScene(false));
  await page.waitForFunction(() => video.videoHeight === 240 && objects?.length >= 2);
  console.log("Independent motion with CNN held, delayed results and object removal passed:", JSON.stringify(report));
}

async function main() {
  const root = path.resolve("dist");
  const server = http.createServer((request, response) => {
    const pathname = new URL(request.url, "http://localhost").pathname;
    const file = path.resolve(root, "." + (pathname === "/" ? "/index.html" : pathname));
    if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      response.writeHead(404).end();
      return;
    }
    response.setHeader("content-type", mime[path.extname(file)] ?? "application/octet-stream");
    fs.createReadStream(file).pipe(response);
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));

  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: await chromium.executablePath(), headless: true,
      args: [...chromium.args, "--autoplay-policy=no-user-gesture-required"],
      defaultViewport: { width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true }
    });
    const page = await browser.newPage();
    page.on("pageerror", error => console.error("Page error:", error.message));
    page.on("console", msg => { if (msg.type() === "error") console.error("Browser:", msg.text()); });
    let sawWorker = false;
    page.on("workercreated", () => { sawWorker = true; });
    await page.goto("http://127.0.0.1:" + server.address().port);
    const photos = ["metal", "plastic"].map(material =>
      "data:image/jpeg;base64," + fs.readFileSync(path.join(process.argv[2], material + ".jpg"), "base64"));
    await page.evaluate(async urls => {
      const [metal, plastic] = await Promise.all(urls.map(async src => {
        const img = new Image();
        img.src = src;
        await img.decode();
        return img;
      }));
      const scene = document.createElement("canvas");
      scene.width = 640;
      scene.height = 240;
      const context = scene.getContext("2d");
      window.movePair = (step, zoom = 1) => {
        if (scene.height !== 480) scene.height = 480;
        context.fillStyle = "#555";
        context.fillRect(0, 0, 640, 480);
        if (step === null) return;
        context.drawImage(metal, 145 + 7 * step - 120 * zoom, 130 + 3 * step - 90 * zoom, 240 * zoom, 180 * zoom);
        context.drawImage(plastic, 375 - 7 * step, 260 - 3 * step, 240, 180);
      };
      window.swapScene = swapped => {
        if (scene.height !== 240) scene.height = 240;
        context.drawImage(swapped ? plastic : metal, 0, 0, 320, 240);
        context.drawImage(swapped ? metal : plastic, 320, 0, 320, 240);
      };
      window.swapScene(false);
      const stream = scene.captureStream(24);
      let tick = 0;
      setInterval(() => {
        context.fillStyle = tick++ % 2 ? "#aaa" : "#fff";
        context.fillRect(0, 0, 24, 24);
      }, 40);
      window.cameraRequests = 0;
      Object.defineProperty(navigator.mediaDevices, "getUserMedia", { value: async () => {
        window.cameraRequests++;
        return stream.clone();
      }});
      const originalFetch = window.fetch;
      let firstLoad = true;
      window.fetch = (...args) => {
        if (firstLoad && String(args[0]).endsWith("detector.onnx")) {
          firstLoad = false;
          return Promise.resolve(new Response(null, {status: 503}));
        }
        return originalFetch(...args);
      };

      // A recorded clip exercises the same file-input path used on the phone.
      const recorder = new MediaRecorder(stream, { mimeType: "video/webm;codecs=vp8" });
      const chunks = [];
      recorder.ondataavailable = event => chunks.push(event.data);
      window.testClip = new Promise(resolve => {
        recorder.onstop = () => resolve(new File(chunks, "scene.webm", {type:"video/webm"}));
      });
      recorder.start();
      setTimeout(() => recorder.stop(), 2400);
    }, photos);
    await page.click("#camera");
    await page.waitForFunction(() => !byId("retry-analysis").hidden && !video.paused && video.currentTime > 0);
    assert.equal(await page.evaluate(() => window.cameraRequests), 1);
    await page.click("#retry-analysis");
    await page.waitForFunction(() => document.querySelectorAll(".object-box").length >= 2, { timeout: 75000 });
    assert.ok(sawWorker, "WASM inference should create a Web Worker");

    await checkOverlay(page, false);
    await page.waitForFunction(() => active.passes > 1);
    await checkTracking(page);
    await page.click("#single");
    await page.waitForFunction(() => objects?.length === 1);
    await selectSide(page, "left");
    await page.click("#expand");
    await page.waitForFunction(() => byId("viewer").classList.contains("expanded"));
    await selectSide(page, "right");
    await page.click("#multi");
    await checkOverlay(page, true);
    await page.setViewport({ width: 844, height: 390, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
    await checkOverlay(page, true);
    await page.click("#expand");
    await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
    await checkOverlay(page, false);

    // Exit with browser Back as on a handset, freeze the reported media clock,
    // and move the metal can to the other side. Stale boxes cannot pass this test.
    await page.click("#expand");
    await checkOverlay(page, true);
    await page.waitForFunction(() => Boolean(window.history.state?.sortlabViewer));
    await page.evaluate(async () => { await window.testClip; });
    const passBefore = await page.evaluate(() => {
      const passes = active.passes;
      Object.defineProperty(video, "currentTime", { configurable: true, get: () => 0 });
      window.history.back();
      return passes;
    });
    await page.waitForFunction(() => !byId("viewer").classList.contains("expanded"));
    await page.evaluate(() => {
      video.pause();
      video.dispatchEvent(new Event("webkitendfullscreen"));
      window.swapScene(true);
      const detect = window.detectObjects;
      window.detectObjects = (...args) => {
        window.detectObjects = detect;
        throw new DOMException("Temporarily unavailable frame", "InvalidStateError");
      };
    });
    await page.waitForFunction(before => active?.passes >= before + 2 && !video.paused &&
      video.currentTime === 0 && objects?.some(o => o.index === 0 && (o.left + o.right) / 2 > 0.5),
      {timeout: 45000}, passBefore);
    assert.equal(await page.evaluate(() => window.cameraRequests), 1);
    await checkOverlay(page, false);
    const beforeReopen = await page.evaluate(() => {
      delete video.currentTime;
      window.swapScene(false);
      const before = active.passes;
      const track = video.srcObject.getVideoTracks()[0];
      track.stop();
      track.dispatchEvent(new Event("ended"));
      return before;
    });
    await page.waitForFunction(before => window.cameraRequests === 2 && active?.passes >= before + 2 &&
      !video.paused && objects?.some(o => o.index === 0 && (o.left + o.right) / 2 < 0.5),
      {timeout: 45000}, beforeReopen);
    console.log("Camera recovered after Back, interrupted playback, a stalled media clock, failed frame, and ended track. Real CNN followed the moving can.");

    // Delay one result after a real inference to reproduce a slow phone, then count
    // video frames presented while detection is still busy.
    await page.evaluate(() => {
      const detect = window.detectObjects;
      window.detectObjects = async (...args) => {
        const result = await detect(...args);
        if (!window.holdingResult && !window.testFinished) {
          window.holdingResult = true;
          await new Promise(resolve => { window.releaseResult = resolve; });
        }
        return result;
      };
    });
    await page.waitForFunction(() => window.holdingResult);
    const sample = await page.evaluate(async () => {
      const video = document.getElementById("preview");
      const stage = document.getElementById("stage");
      const before = video.currentTime;
      let frames = 0;
      let callback;
      function count() {
        frames++;
        callback = video.requestVideoFrameCallback(count);
      }
      callback = video.requestVideoFrameCallback(count);
      await new Promise(resolve => setTimeout(resolve, 800));
      video.cancelVideoFrameCallback(callback);
      const covered = [...stage.querySelectorAll("canvas")].some(canvas => canvas.getClientRects().length > 0);
      window.testFinished = true;
      byId("single").click();
      window.releaseResult();
      return { frames, seconds: video.currentTime - before, covered, rows: document.querySelectorAll("#scores li").length };
    });
    assert.ok(sample.frames >= 3 && sample.seconds > 0.25, JSON.stringify(sample));
    assert.equal(sample.covered, false, "live video must remain visible during inference");
    assert.equal(sample.rows, 7);
    await page.waitForFunction(() => objects !== null);
    assert.equal(await page.evaluate(() => objects.length), 1, "Discard multi-object results after switching modes");
    await page.click("#multi");
    await checkOverlay(page, false);

    await page.click("#teach");
    await page.waitForSelector("#review[open]");
    const corrected = await page.evaluate(() => {
      if (byId("sample-object").options.length < 2) throw Error("Missing sample selection");
      const first = snapshot.items[0];
      // Assign a deliberately different label, exclusively inside the test browser.
      return { label: (first.index + 1) % materials.length, center: (first.left + first.right) / 2 };
    });
    await page.select("#sample-label", String(corrected.label));
    await page.click("#save-example");
    await page.waitForFunction(({label, center}) =>
      byId("example-status").textContent.startsWith("1 mẫu") && !byId("review").open &&
      objects?.some(o => o.index === label && Math.abs((o.left + o.right) / 2 - center) < 0.08),
      {timeout: 45000}, corrected);

    await page.evaluate(async () => {
      const file = document.getElementById("file");
      const transfer = new DataTransfer();
      transfer.items.add(await window.testClip);
      file.files = transfer.files;
      file.dispatchEvent(new Event("change"));
    });
    await page.waitForFunction(() => document.getElementById("mode").textContent === "Video" &&
      document.querySelectorAll(".object-box").length >= 2 && document.getElementById("preview").currentTime > 0,
      { timeout: 45000 });
    await page.waitForFunction(({label, center}) => objects?.some(o =>
      o.index === label && Math.abs((o.left + o.right) / 2 - center) < 0.08), {timeout: 20000}, corrected);
    await checkOverlay(page, false);
    await page.evaluate(() => {
      // Emulate mobile browsers that reserve native fullscreen for video alone.
      byId("viewer").requestFullscreen = () => Promise.reject(new Error("Unavailable"));
    });
    await page.click("#expand");
    await checkOverlay(page, true);
    assert.ok(await page.evaluate(() => !document.fullscreenElement));
    await page.click("#expand");
    await checkOverlay(page, false);
    await page.evaluate(() => video.pause());
    await page.waitForFunction(() => video.paused);
    const pausedAt = await page.evaluate(() => video.currentTime);
    await page.click("#single");
    await selectSide(page, "right");
    await page.click("#teach");
    await page.waitForSelector("#review[open]");
    assert.equal(await page.evaluate(() => byId("sample-object").options.length), 1);
    await page.click("#close-review");
    await page.click("#multi");
    await checkOverlay(page, false);
    assert.equal(await page.evaluate(() => video.currentTime), pausedAt);
    console.log("Touch selection, confidence labels, live switching and paused video reclassification passed.");
    await page.evaluate(() => window.dispatchEvent(new Event("focus")));
    assert.ok(await page.evaluate(() => video.paused), "a deliberately paused file must stay paused");
    await page.click("#stop");
    await page.waitForFunction(() => document.getElementById("preview").hidden && !document.querySelector(".object-box"));
    await page.reload();
    await page.waitForFunction(() => byId("example-status").textContent.startsWith("1 mẫu"));
    assert.ok(await page.evaluate(label => {
      const feature = examples[0].feature;
      const other = (label + 1) % materials.length;
      const base = { index: other, score: 1, values: materials.map((_, i) => i === other ? 1 : 0) };
      const similar = new Float32Array(feature);
      similar[0] += 0.02;
      const norm = Math.hypot(...similar);
      for (let i = 0; i < similar.length; i++) similar[i] /= norm;
      return applyExamples({...base, feature: similar}).index === label &&
        applyExamples({...base, feature: Float32Array.from(feature, x => -x)}).index === other;
    }, corrected.label));
    console.log("Inline, expanded, rotation, fallback, colored boxes and confirmed learning across video and reload passed.");
    console.log("Mobile preview check passed:", JSON.stringify(sample), "File playback and source cleanup passed.");
  } finally {
    try { await browser?.close(); }
    finally { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
