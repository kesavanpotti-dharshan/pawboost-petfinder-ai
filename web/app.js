// PawBoost photo checker: scores a pet photo in the browser with models/pawpularity.onnx.
// Nothing is uploaded: the photo is decoded, resized and scored on the visitor's device.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

// From notebook 04 on the real adoption data: the 75th percentile of listings' first-photo scores.
const TOP_QUARTER = 44.1;
// Roughly the top 5% of first-photo scores in the notebook 04 histogram.
const STANDOUT = 60;
// An edit must beat the original by more than this to count as an improvement (model noise).
const MIN_GAIN = 1.0;

const $ = (id) => document.getElementById(id);
const status = (msg, isError = false) => {
  $("status").textContent = msg;
  $("status").classList.toggle("error", isError);
  // Messages that end in an ellipsis mean work is in progress: show the walking paws.
  $("status").classList.toggle("busy", !isError && msg.endsWith("…"));
};

let session = null;
let lastResult = null;
let imageSize = 224;

async function fetchFirst(urls) {
  for (const url of urls) {
    const res = await fetch(url);
    if (res.ok) return res;
  }
  throw new Error(`Could not load ${urls[0]}`);
}

async function loadModel() {
  // Deployed site: models/ next to index.html. Local dev from the repo root: ../models/.
  const bases = ["models/", "../models/"];
  try {
    const metaRes = await fetchFirst(bases.map((b) => b + "pawpularity_meta.json"));
    imageSize = (await metaRes.json()).image_size || 224;
  } catch { /* fall back to 224 */ }
  const modelRes = await fetchFirst(bases.map((b) => b + "pawpularity.onnx"));
  const bytes = new Uint8Array(await modelRes.arrayBuffer());
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

// ---- image helpers -------------------------------------------------------

function canvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

// Resize the whole photo to a square (no crop), exactly like training: pixels stay 0-255.
function toTensorData(source) {
  const c = canvas(imageSize, imageSize);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, imageSize, imageSize);
  const { data } = ctx.getImageData(0, 0, imageSize, imageSize);
  const plane = imageSize * imageSize;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    out[i] = data[i * 4];
    out[plane + i] = data[i * 4 + 1];
    out[2 * plane + i] = data[i * 4 + 2];
  }
  return out;
}

async function scoreMany(sources) {
  const n = sources.length;
  const size = 3 * imageSize * imageSize;
  const batch = new Float32Array(n * size);
  sources.forEach((s, i) => batch.set(toTensorData(s), i * size));
  const input = new ort.Tensor("float32", batch, [n, 3, imageSize, imageSize]);
  const out = await session.run({ [session.inputNames[0]]: input });
  return Array.from(out[session.outputNames[0]].data);
}

// Edited versions of the photo to test with the model.
function makeVariants(img) {
  const w = img.naturalWidth, h = img.naturalHeight;
  const crop = (frac) => {
    const cw = Math.round(w * frac), ch = Math.round(h * frac);
    const c = canvas(cw, ch);
    c.getContext("2d").drawImage(img, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, cw, ch);
    return c;
  };
  const filtered = (filter) => {
    const c = canvas(w, h);
    const ctx = c.getContext("2d");
    ctx.filter = filter;
    ctx.drawImage(img, 0, 0);
    return c;
  };
  const squareCrop = () => {
    const s = Math.min(w, h);
    const c = canvas(s, s);
    c.getContext("2d").drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, s, s);
    return c;
  };
  return [
    { name: "Crop closer", tip: "Fill more of the frame with your pet.", source: crop(0.75) },
    { name: "Square crop", tip: "Crop to a square around the pet, like a listing thumbnail.", source: squareCrop() },
    { name: "Brighter", tip: "Shoot near a window or in daylight, or raise brightness a little.", source: filtered("brightness(1.2)") },
    { name: "More contrast and colour", tip: "A little more contrast and saturation makes the pet stand out.", source: filtered("contrast(1.15) saturate(1.2)") },
  ];
}

// Simple pixel checks, shown as quick tips (not part of the model).
// Measured at up to 512 px on the long side, keeping the aspect ratio: stretching to a fixed
// square hid blur in the first version (a mildly blurred photo still passed).
const BLUR_THRESHOLD = 120; // Laplacian variance: sharp test photos 260-360, mild blur about 40

function quickChecks(img) {
  const scale = Math.min(1, 512 / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(3, Math.round(img.naturalWidth * scale));
  const h = Math.max(3, Math.round(img.naturalHeight * scale));
  const c = canvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const lum = new Float32Array(w * h);
  let sum = 0;
  for (let i = 0; i < lum.length; i++) {
    lum[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
    sum += lum[i];
  }
  const mean = sum / lum.length;
  // Sharpness: variance of the Laplacian (low = blurry).
  let lsum = 0, lsq = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = 4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - w] - lum[i + w];
      lsum += lap; lsq += lap * lap; n++;
    }
  }
  const sharp = lsq / n - (lsum / n) ** 2;
  const short = Math.min(img.naturalWidth, img.naturalHeight);
  return [
    mean < 70
      ? { ok: false, text: "The photo looks dark. Daylight or a brighter room usually helps." }
      : mean > 200
        ? { ok: false, text: "The photo looks very bright or washed out. Try softer light." }
        : { ok: true, text: "Brightness looks fine." },
    sharp < BLUR_THRESHOLD
      ? { ok: false, text: "The photo looks blurry. Hold the phone steady and tap the screen on your pet's eyes to focus." }
      : { ok: true, text: "The photo looks sharp." },
    short < 400
      ? { ok: false, text: `The photo is small (${img.naturalWidth}×${img.naturalHeight}). Use the original from your phone.` }
      : { ok: true, text: `Resolution is good (${img.naturalWidth}×${img.naturalHeight}).` },
  ].map((c, i) => (i === 1 ? { ...c, sharpness: Math.round(sharp) } : c));
}

// ---- UI ------------------------------------------------------------------

function render(score, variants, checks) {
  const blurry = checks.some((c) => c.sharpness !== undefined && !c.ok);
  $("score").textContent = score.toFixed(0);
  $("bar").style.width = `${Math.max(2, Math.min(100, score))}%`;
  $("mark").style.left = `${TOP_QUARTER}%`;
  $("mark").title = `Top 25% of listings starts at ${TOP_QUARTER}`;
  $("verdict").textContent = blurry
    ? "This photo is blurry, so retake it before using it. The appeal model judges composition and subject, not focus, so a blurry photo can still score high."
    : score >= STANDOUT
    ? "Pawsome! Well above most PetFinder listings' first photos."
    : score >= TOP_QUARTER
    ? "Good. Stronger than about 3 in 4 PetFinder listings' first photos."
    : `Below the top-quarter level of PetFinder listings (${TOP_QUARTER.toFixed(0)}). About ${Math.ceil(TOP_QUARTER - score)} more points would get there.`;

  const list = $("variants");
  list.replaceChildren();
  const sorted = [...variants].sort((a, b) => b.delta - a.delta);
  for (const v of sorted) {
    const li = document.createElement("li");
    const thumb = document.createElement("img");
    thumb.src = v.source.toDataURL("image/jpeg", 0.7);
    thumb.alt = v.name;
    const text = document.createElement("div");
    text.className = "v-text";
    const name = document.createElement("div");
    name.className = "v-name";
    name.textContent = v.name;
    const tip = document.createElement("div");
    tip.className = "muted";
    tip.textContent = v.delta > MIN_GAIN ? v.tip
      : v.delta < -MIN_GAIN ? "This edit would lower the score. Keep this part as it is."
      : "No clear difference for this photo.";
    text.append(name, tip);
    const delta = document.createElement("span");
    delta.className = "delta " + (v.delta > MIN_GAIN ? "up" : v.delta < -MIN_GAIN ? "down" : "flat");
    delta.textContent = `${v.delta >= 0 ? "+" : "−"}${Math.abs(v.delta).toFixed(1)}`;
    li.append(thumb, text, delta);
    list.append(li);
  }

  const checkList = $("checks");
  checkList.replaceChildren();
  for (const c of checks) {
    const li = document.createElement("li");
    const icon = document.createElement("span");
    icon.className = "icon";
    icon.textContent = c.ok ? "✅" : "💡";
    const t = document.createElement("span");
    t.textContent = c.text;
    li.append(icon, t);
    checkList.append(li);
  }
}

function loadImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("This file couldn't be opened as an image."));
    img.src = URL.createObjectURL(file);
  });
}

async function handleFile(file) {
  if (!file) return;
  if (!session) { status("The model is still loading. Try again in a moment."); return; }
  try {
    status("Sniffing out the details…");
    const img = await loadImage(file);
    $("preview").src = img.src;
    const variants = makeVariants(img);
    const t0 = performance.now();
    const [base, ...others] = await scoreMany([img, ...variants.map((v) => v.source)]);
    const ms = performance.now() - t0;
    variants.forEach((v, i) => { v.score = others[i]; v.delta = others[i] - base; });
    const checks = quickChecks(img);
    render(base, variants, checks);
    $("picker").hidden = true;
    $("result").hidden = false;
    status(`Scored ${variants.length + 1} versions in ${Math.round(ms)} ms on your device.`);
    lastResult = { img, score: base, blurry: !checks[1].ok };
    window.__pawboost = { sharpness: checks[1].sharpness, score: base, variants: variants.map(({ name, score, delta }) => ({ name, score, delta })), ms };
  } catch (err) {
    status(err.message || String(err), true);
  }
}

$("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
// Hand the checked photo to the sponsor page (kept in this browser tab only).
$("make-card").addEventListener("click", () => {
  if (!lastResult) return;
  const { img, score, blurry } = lastResult;
  const scale = Math.min(1, 640 / Math.max(img.naturalWidth, img.naturalHeight));
  const c = canvas(Math.round(img.naturalWidth * scale), Math.round(img.naturalHeight * scale));
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  try {
    sessionStorage.setItem("pawboost:draft-photo", JSON.stringify({
      photo: c.toDataURL("image/jpeg", 0.85), score: Math.round(score), blurry,
    }));
  } catch { /* storage full: the sponsor page will ask for the photo again */ }
  location.href = "sponsor.html#new";
});

$("again").addEventListener("click", () => {
  $("result").hidden = true;
  $("picker").hidden = false;
  $("file").value = "";
  status("Ready. Choose another photo.");
});

loadModel()
  .then(() => status("Ready. Choose a photo."))
  .catch((err) => status(`Couldn't load the model: ${err.message}`, true));
