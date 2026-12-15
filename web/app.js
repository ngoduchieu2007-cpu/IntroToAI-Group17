import * as ort from "./vendor/onnxruntime-web/ort.wasm.bundle.min.mjs";
import { toInput } from "./preprocess.js";

const MAX_BYTES = 20 * 1024 * 1024;

const drop = document.getElementById("drop");
const pick = document.getElementById("pick");
const input = document.getElementById("file");
const statusLine = document.getElementById("status");
const dialog = document.getElementById("result");
const photo = document.getElementById("result-photo");
const dishName = document.getElementById("dish-name");
const dishAbout = document.getElementById("dish-about");

let busy = false;
let loading = true;
let photoUrl = null;
let dragDepth = 0;

function setStatus(text, isError = false) {
  statusLine.textContent = text;
  statusLine.classList.toggle("error", isError);
}

function setBusy(on) {
  busy = on;
  pick.disabled = on;
  if (on) drop.setAttribute("aria-busy", "true");
  else drop.removeAttribute("aria-busy");
}

// Downloads the model once; the browser keeps it in its cache for later visits.
async function fetchWithProgress(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("Content-Length")) || 0;
  if (!total || !res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (loading) setStatus(`Loading the model, ${Math.min(99, Math.floor((received / total) * 100))}%`);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

async function loadModel() {
  if (location.protocol === "file:") {
    throw new Error("Open this page through a web server, for example python -m http.server. See the README.");
  }
  setStatus("Loading the model...");
  try {
    const settings = await (await fetch("model/resnet50.json")).json();
    const bytes = await fetchWithProgress("model/resnet50.onnx");
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    return { settings, session };
  } catch (err) {
    console.error(err);
    throw new Error("Could not load the model. Reload the page to try again.");
  } finally {
    loading = false;
  }
}

const model = loadModel();
model.then(
  () => { if (!busy) setStatus(""); },
  (err) => setStatus(err.message, true),
);

function nextPaint() {
  return new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve)));
}

async function recognize(file) {
  const { settings, session } = await model;
  setStatus("Recognizing...");
  await nextPaint();
  let data;
  try {
    data = await toInput(file, settings);
  } catch {
    throw new Error("This browser could not open that image.");
  }
  const { crop } = settings;
  const output = await session.run({ image: new ort.Tensor("float32", data, [1, 3, crop, crop]) });
  const logits = output.logits.data;
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  return settings.dishes[best];
}

async function classify(file) {
  if (busy || !file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setStatus("That file is not an image.", true);
    return;
  }
  if (file.size > MAX_BYTES) {
    setStatus("That image is larger than 20 MB.", true);
    return;
  }

  setBusy(true);
  try {
    const dish = await recognize(file);
    setStatus("");
    showResult(file, dish);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    setBusy(false);
    input.value = "";
  }
}

function showResult(file, dish) {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  photo.src = photoUrl;
  dishName.textContent = dish.name;
  dishAbout.textContent = dish.about;
  dialog.showModal();
}

function hasFiles(event) {
  return Boolean(event.dataTransfer) && Array.from(event.dataTransfer.types).includes("Files");
}

drop.addEventListener("click", () => {
  if (!busy) input.click();
});

input.addEventListener("change", () => classify(input.files[0]));

window.addEventListener("dragenter", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth += 1;
  drop.classList.add("over");
});

window.addEventListener("dragover", (event) => {
  if (hasFiles(event)) event.preventDefault();
});

window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) drop.classList.remove("over");
});

window.addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  drop.classList.remove("over");
  if (dialog.open) dialog.close();
  classify(event.dataTransfer.files[0]);
});

document.addEventListener("paste", (event) => {
  const items = Array.from(event.clipboardData ? event.clipboardData.items : []);
  const item = items.find((i) => i.kind === "file" && i.type.startsWith("image/"));
  if (!item) return;
  event.preventDefault();
  if (dialog.open) dialog.close();
  classify(item.getAsFile());
});

document.getElementById("again").addEventListener("click", () => {
  dialog.close();
  input.click();
});

document.getElementById("close").addEventListener("click", () => dialog.close());

dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});
