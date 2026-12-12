"use strict";

// Normalized CNN descriptors for confirmed examples, local to this model revision.
const exampleLimit = 24;
let examples = [];
let exampleDB;
function openExamples() {
  if (!exampleDB) {
    exampleDB = new Promise((resolve, reject) => {
      const op = indexedDB.open("sortlab-iany-dc47cfd-features-v1", 1);
      op.onupgradeneeded = () => op.result.createObjectStore("examples", { keyPath: "id" });
      op.onerror = () => reject(op.error);
      op.onsuccess = () => resolve(op.result);
    }).catch(error => { exampleDB = null; throw error; });
  }
  return exampleDB;
}

async function readExamples() {
  const db = await openExamples();
  return new Promise((resolve, reject) => {
    const op = db.transaction("examples").objectStore("examples").getAll();
    op.onerror = () => reject(op.error);
    op.onsuccess = () => {
      examples = op.result;
      resolve();
    };
  });
}

async function teachExample(feature, label) {
  if (!Number.isInteger(label) || label < 0 || label >= materials.length) throw Error("Nhãn không hợp lệ.");
  const digest = await crypto.subtle.digest("SHA-256", feature);
  const id = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
  const db = await openExamples();
  await new Promise((resolve, reject) => {
    const tx = db.transaction("examples", "readwrite");
    const store = tx.objectStore("examples");
    const all = store.getAll();
    all.onsuccess = () => {
      const sameClass = all.result.filter(item => item.label === label && item.id !== id)
        .sort((a, b) => b.saved - a.saved);
      for (const old of sameClass.slice(exampleLimit - 1)) store.delete(old.id);
      store.put({ id, label, feature, saved: Date.now() });
    };
    tx.oncomplete = resolve;
    tx.onabort = () => reject(tx.error ?? Error("Không lưu được mẫu."));
  });
  await readExamples();
}

function applyExamples(object, samples = examples) {
  if (!samples.length) return object;
  const nearest = materials.map(() => -1);
  for (const sample of samples) {
    if (sample.feature.length !== object.feature.length) continue;
    let similarity = 0;
    for (let j = 0; j < object.feature.length; j++) similarity += object.feature[j] * sample.feature[j];
    nearest[sample.label] = Math.max(nearest[sample.label], similarity);
  }
  const best = Math.max(...nearest);
  if (best <= 0.80) return object;
  const winner = nearest.indexOf(best);
  const runnerUp = Math.max(...nearest.filter((_, index) => index !== winner));
  // Reduce the influence of conflicting labels or distant visual matches.
  const weight = 0.9 * Math.min(1, (best - 0.8) / 0.16) * Math.min(1, (best - runnerUp) / 0.10);
  const values = object.values.map((v, index) => (1 - weight) * v + (index === winner ? weight : 0));
  const score = Math.max(...values);
  return { ...object, values, score, index: values.indexOf(score) };
}
