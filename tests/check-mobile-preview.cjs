"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");
const chromium = require("@sparticuz/chromium");
const puppeteer = require("puppeteer-core");

const mime = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript",
  ".wasm": "application/wasm", ".css": "text/css" };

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
      context.drawImage(metal, 0, 0, 320, 240);
      context.drawImage(plastic, 320, 0, 320, 240);
      const stream = scene.captureStream(24);
      let tick = 0;
      setInterval(() => {
        context.fillStyle = tick++ % 2 ? "#aaa" : "#fff";
        context.fillRect(0, 0, 24, 24);
      }, 40);
      Object.defineProperty(navigator.mediaDevices, "getUserMedia", { value: async () => stream });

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
    await page.waitForFunction(() => document.querySelectorAll(".object-box").length >= 2, { timeout: 75000 });
    assert.ok(sawWorker, "WASM inference should create a Web Worker");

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
      window.releaseResult();
      return { frames, seconds: video.currentTime - before, covered, rows: document.querySelectorAll("#scores li").length };
    });
    assert.ok(sample.frames >= 3 && sample.seconds > 0.25, JSON.stringify(sample));
    assert.equal(sample.covered, false, "live video must remain visible during inference");
    assert.equal(sample.rows, 7);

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
    await page.click("#stop");
    await page.waitForFunction(() => document.getElementById("preview").hidden && !document.querySelector(".object-box"));
    console.log("Mobile preview check passed:", JSON.stringify(sample), "File playback and source cleanup passed.");
  } finally {
    try { await browser?.close(); }
    finally { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
