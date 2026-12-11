// Dedicated Web Worker for ONNX Runtime Web (WebGPU + WASM SIMD)
// Handles IndexedDB weight caching, emap protobuf extraction, ArcFace (w600k_r50), and InSwapper-128 inference.

const ORT_MODULE_URLS = [
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs",
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs"
];
const ORT_WASM_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const MODEL_SPECS = {
  arcface: {
    key: "w600k_r50.onnx",
    label: "w600k_r50.onnx",
    urls: [
      "https://huggingface.co/maze/faceX/resolve/main/w600k_r50.onnx",
      "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/buffalo_l/w600k_r50.onnx"
    ]
  },
  inswapper: {
    key: "inswapper_128.onnx",
    label: "inswapper_128.onnx",
    urls: [
      "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
      "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx"
    ]
  }
};

const DB_NAME = "facefusion-web-models-v1";
const DB_STORE = "weights";
const EMAP_CACHE_KEY = "inswapper_128_emap_f32";

let ort = null;
let activeEP = "wasm";
let arcfaceSession = null;
let swapperSession = null;
let emapMatrix = null; // Float32Array(512 * 512)
let activeLatent = null; // Float32Array(512)

/* -------------------------------------------------------------------------- */
/* IndexedDB Cache Helpers                                                    */
/* -------------------------------------------------------------------------- */

function openModelDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(DB_STORE)) {
        db.createObjectStore(DB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB."));
  });
}

async function idbGet(key) {
  const db = await openModelDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readonly");
    const store = tx.objectStore(DB_STORE);
    const req = store.get(key);
    req.onsuccess = () => resolve(req.result ?? null);
    req.onerror = () => reject(req.error);
  });
}

async function idbSet(key, value) {
  const db = await openModelDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readwrite");
    const store = tx.objectStore(DB_STORE);
    const req = store.put(value, key);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

async function idbClearAll() {
  const db = await openModelDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readwrite");
    const store = tx.objectStore(DB_STORE);
    const req = store.clear();
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

async function checkCacheStatus() {
  try {
    const [arc, swp, emap] = await Promise.all([
      idbGet(MODEL_SPECS.arcface.key),
      idbGet(MODEL_SPECS.inswapper.key),
      idbGet(EMAP_CACHE_KEY)
    ]);
    return {
      arcfaceCached: Boolean(arc),
      inswapperCached: Boolean(swp),
      emapCached: Boolean(emap)
    };
  } catch {
    return { arcfaceCached: false, inswapperCached: false, emapCached: false };
  }
}

/* -------------------------------------------------------------------------- */
/* Zero-Dependency ONNX Protobuf emap Extractor (512 x 512 Float32)           */
/* -------------------------------------------------------------------------- */

function readVarint(bytes, state) {
  let result = 0;
  let shift = 0;
  while (state.pos < bytes.length) {
    const b = bytes[state.pos++];
    result += (b & 0x7f) * Math.pow(2, shift);
    if ((b & 0x80) === 0) return result;
    shift += 7;
  }
  throw new Error("Unexpected EOF while reading protobuf varint.");
}

function skipField(bytes, state, wireType) {
  if (wireType === 0) {
    readVarint(bytes, state);
  } else if (wireType === 1) {
    state.pos += 8;
  } else if (wireType === 2) {
    const len = readVarint(bytes, state);
    state.pos += len;
  } else if (wireType === 5) {
    state.pos += 4;
  } else {
    throw new Error(`Unsupported protobuf wireType: ${wireType}`);
  }
}

function parseTensorProtoForEmap(bytes, start, end) {
  const state = { pos: start };
  const dims = [];
  let rawStart = -1;
  let rawEnd = -1;
  let floatDataBytes = null;

  while (state.pos < end) {
    const tag = readVarint(bytes, state);
    const field = tag >>> 3;
    const wire = tag & 0x07;

    if (field === 1) {
      if (wire === 2) {
        const len = readVarint(bytes, state);
        const packEnd = state.pos + len;
        while (state.pos < packEnd) {
          dims.push(readVarint(bytes, state));
        }
      } else {
        dims.push(readVarint(bytes, state));
      }
    } else if (field === 4) {
      if (wire === 2) {
        const len = readVarint(bytes, state);
        floatDataBytes = bytes.slice(state.pos, state.pos + len);
        state.pos += len;
      } else if (wire === 5) {
        if (!floatDataBytes) floatDataBytes = [];
        const view = new DataView(bytes.buffer, bytes.byteOffset + state.pos, 4);
        floatDataBytes.push(view.getFloat32(0, true));
        state.pos += 4;
      } else {
        skipField(bytes, state, wire);
      }
    } else if (field === 9 && wire === 2) {
      const len = readVarint(bytes, state);
      rawStart = state.pos;
      rawEnd = state.pos + len;
      state.pos += len;
    } else {
      skipField(bytes, state, wire);
    }
  }

  const isEmapDims = dims.length === 2 && dims[0] === 512 && dims[1] === 512;
  const expectedFloats = 512 * 512;

  if (rawStart >= 0 && rawEnd - rawStart === expectedFloats * 4 && (isEmapDims || dims.length === 0)) {
    // Copy into fresh 4-byte-aligned ArrayBuffer before constructing Float32Array
    const alignedCopy = bytes.slice(rawStart, rawEnd);
    return new Float32Array(alignedCopy.buffer);
  }

  if (floatDataBytes instanceof Uint8Array && floatDataBytes.byteLength === expectedFloats * 4 && isEmapDims) {
    return new Float32Array(floatDataBytes.buffer);
  }

  if (Array.isArray(floatDataBytes) && floatDataBytes.length === expectedFloats && isEmapDims) {
    return new Float32Array(floatDataBytes);
  }

  return null;
}

function extractEmapFromOnnxBuffer(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const modelState = { pos: 0 };
  let graphStart = -1;
  let graphEnd = -1;

  while (modelState.pos < bytes.length) {
    const tag = readVarint(bytes, modelState);
    const field = tag >>> 3;
    const wire = tag & 0x07;

    if (field === 7 && wire === 2) {
      const len = readVarint(bytes, modelState);
      graphStart = modelState.pos;
      graphEnd = modelState.pos + len;
      break;
    }
    skipField(bytes, modelState, wire);
  }

  if (graphStart < 0) {
    throw new Error("ONNX ModelProto missing GraphProto (field 7).");
  }

  const initializers = [];
  const graphState = { pos: graphStart };
  while (graphState.pos < graphEnd) {
    const tag = readVarint(bytes, graphState);
    const field = tag >>> 3;
    const wire = tag & 0x07;

    if (field === 5 && wire === 2) {
      const len = readVarint(bytes, graphState);
      initializers.push({ start: graphState.pos, end: graphState.pos + len });
      graphState.pos += len;
    } else {
      skipField(bytes, graphState, wire);
    }
  }

  // Scan initializers backwards (emap is typically the very last initializer)
  for (let i = initializers.length - 1; i >= 0; i -= 1) {
    const { start, end } = initializers[i];
    if (end - start < 512 * 512 * 4) continue;
    const parsed = parseTensorProtoForEmap(bytes, start, end);
    if (parsed) return parsed;
  }

  throw new Error("Could not locate 512x512 emap initializer inside inswapper_128.onnx.");
}

/* -------------------------------------------------------------------------- */
/* Streaming Model Downloader with Mirror Fallback                            */
/* -------------------------------------------------------------------------- */

async function fetchModelWithProgress(spec, onProgress) {
  let lastErr = null;

  for (const url of spec.urls) {
    try {
      postMessage({ type: "log", level: "info", message: `Fetching ${spec.label} from ${new URL(url).hostname}...` });
      const res = await fetch(url, { mode: "cors" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      const contentLength = Number(res.headers.get("content-length")) || 0;
      if (!res.body || !res.body.getReader) {
        const buf = await res.arrayBuffer();
        onProgress(buf.byteLength, buf.byteLength);
        return buf;
      }

      const reader = res.body.getReader();
      const chunks = [];
      let loaded = 0;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        onProgress(loaded, contentLength);
      }

      const merged = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      return merged.buffer;
    } catch (err) {
      lastErr = err;
      postMessage({
        type: "log",
        level: "warning",
        message: `Mirror failed for ${spec.label}: ${err.message}`
      });
    }
  }

  throw lastErr || new Error(`All CDN mirrors failed for ${spec.label}.`);
}

async function getOrDownloadModel(spec, modelId) {
  postMessage({ type: "model-status", modelId, status: "loading" });

  let cached = await idbGet(spec.key);
  if (cached instanceof Blob) {
    cached = await cached.arrayBuffer();
  }
  if (cached instanceof ArrayBuffer && cached.byteLength > 1000000) {
    postMessage({ type: "model-status", modelId, status: "cached" });
    postMessage({ type: "log", level: "success", message: `Loaded ${spec.label} from IndexedDB cache.` });
    return cached;
  }

  const buffer = await fetchModelWithProgress(spec, (loaded, total) => {
    postMessage({
      type: "download-progress",
      modelId,
      label: spec.label,
      loaded,
      total
    });
  });

  try {
    await idbSet(spec.key, new Blob([buffer]));
    postMessage({ type: "log", level: "info", message: `Cached ${spec.label} in IndexedDB.` });
  } catch (cacheErr) {
    postMessage({
      type: "log",
      level: "warning",
      message: `IndexedDB cache write skipped (${cacheErr.message}); using in-memory weights.`
    });
  }

  postMessage({ type: "model-status", modelId, status: "cached" });
  return buffer;
}

/* -------------------------------------------------------------------------- */
/* ONNX Runtime Initialization & Session Creation                             */
/* -------------------------------------------------------------------------- */

async function ensureOrtLoaded() {
  if (ort) return;

  let lastErr = null;
  for (const url of ORT_MODULE_URLS) {
    try {
      const mod = await import(url);
      ort = mod.default?.InferenceSession ? mod.default : mod;
      ort.env.wasm.wasmPaths = ORT_WASM_BASE;
      ort.env.wasm.simd = true;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
      ort.env.logLevel = "error";
      return;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to import onnxruntime-web.");
}

async function createSessionWithEp(buffer, preferredEp) {
  const tryOrder =
    preferredEp === "wasm"
      ? ["wasm"]
      : preferredEp === "webgpu"
        ? ["webgpu", "wasm"]
        : typeof navigator !== "undefined" && navigator.gpu
          ? ["webgpu", "wasm"]
          : ["wasm"];

  let lastErr = null;
  for (const ep of tryOrder) {
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: [ep],
        graphOptimizationLevel: "all"
      });
      return { session, ep };
    } catch (err) {
      lastErr = err;
      postMessage({
        type: "log",
        level: "warning",
        message: `Execution provider '${ep}' unavailable for session (${err.message}).`
      });
    }
  }
  throw lastErr || new Error("Failed to create ONNX InferenceSession.");
}

async function loadModelsAndSessions(preferredEp = "auto") {
  await ensureOrtLoaded();

  if (arcfaceSession) {
    try { await arcfaceSession.release(); } catch (_) {}
    arcfaceSession = null;
  }
  if (swapperSession) {
    try { await swapperSession.release(); } catch (_) {}
    swapperSession = null;
  }

  const arcBuffer = await getOrDownloadModel(MODEL_SPECS.arcface, "arcface");
  postMessage({ type: "log", level: "info", message: "Compiling w600k_r50.onnx session..." });
  const arcRes = await createSessionWithEp(arcBuffer, preferredEp);
  arcfaceSession = arcRes.session;

  const swapBuffer = await getOrDownloadModel(MODEL_SPECS.inswapper, "inswapper");

  // Load or extract 512x512 emap matrix
  let cachedEmap = await idbGet(EMAP_CACHE_KEY);
  if (cachedEmap instanceof ArrayBuffer && cachedEmap.byteLength === 512 * 512 * 4) {
    emapMatrix = new Float32Array(cachedEmap);
  } else {
    postMessage({ type: "log", level: "info", message: "Extracting 512x512 emap matrix from inswapper_128.onnx..." });
    emapMatrix = extractEmapFromOnnxBuffer(swapBuffer);
    try {
      await idbSet(EMAP_CACHE_KEY, emapMatrix.buffer.slice(0));
    } catch (_) {}
  }

  postMessage({ type: "log", level: "info", message: "Compiling inswapper_128.onnx session..." });
  const swapRes = await createSessionWithEp(swapBuffer, preferredEp);
  swapperSession = swapRes.session;
  activeEP = swapRes.ep;

  postMessage({
    type: "models-ready",
    ep: activeEP,
    arcInputs: arcfaceSession.inputNames,
    swapInputs: swapperSession.inputNames
  });
}

/* -------------------------------------------------------------------------- */
/* Neural Inference: ArcFace Embedding & InSwapper-128                        */
/* -------------------------------------------------------------------------- */

function l2Normalize(vec) {
  let sqSum = 0;
  for (let i = 0; i < vec.length; i += 1) {
    sqSum += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sqSum) || 1e-12;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = vec[i] / norm;
  }
  return out;
}

async function runArcFaceEmbedding(rgbaBuffer) {
  if (!arcfaceSession) {
    throw new Error("w600k_r50.onnx session is not loaded.");
  }

  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const size = 112;
  const plane = size * size;
  const inputData = new Float32Array(3 * plane);

  // NCHW RGB normalized as (pixel - 127.5) / 127.5
  for (let i = 0; i < plane; i += 1) {
    const p = i * 4;
    inputData[i] = (rgba[p] - 127.5) / 127.5;
    inputData[plane + i] = (rgba[p + 1] - 127.5) / 127.5;
    inputData[2 * plane + i] = (rgba[p + 2] - 127.5) / 127.5;
  }

  let inputTensor = null;
  let outputs = null;

  try {
    inputTensor = new ort.Tensor("float32", inputData, [1, 3, size, size]);
    const inputName = arcfaceSession.inputNames[0];
    outputs = await arcfaceSession.run({ [inputName]: inputTensor });
    const outName = arcfaceSession.outputNames[0];
    const outTensor = outputs[outName];
    const normalized = l2Normalize(outTensor.data);
    return normalized;
  } finally {
    if (inputTensor) inputTensor.dispose();
    if (outputs) {
      for (const t of Object.values(outputs)) {
        if (t && typeof t.dispose === "function") t.dispose();
      }
    }
  }
}

function setAverageSourceEmbeddings(embeddingArrays) {
  if (!emapMatrix) {
    throw new Error("emap matrix is not loaded.");
  }
  if (!embeddingArrays || embeddingArrays.length === 0) {
    activeLatent = null;
    return;
  }

  const avg = new Float32Array(512);
  for (const emb of embeddingArrays) {
    const f = new Float32Array(emb);
    for (let i = 0; i < 512; i += 1) {
      avg[i] += f[i];
    }
  }

  const normEmb = l2Normalize(avg);
  const projected = new Float32Array(512);

  // latent = normEmb (1x512) @ emap (512x512)
  for (let col = 0; col < 512; col += 1) {
    let sum = 0;
    for (let row = 0; row < 512; row += 1) {
      sum += normEmb[row] * emapMatrix[row * 512 + col];
    }
    projected[col] = sum;
  }

  activeLatent = l2Normalize(projected);
}

async function runInSwapper128(rgbaBuffer) {
  if (!swapperSession || !activeLatent) {
    throw new Error("inswapper_128.onnx session or source latent vector is not ready.");
  }

  const rgba = new Uint8ClampedArray(rgbaBuffer);
  const size = 128;
  const plane = size * size;
  const targetData = new Float32Array(3 * plane);

  // NCHW RGB scaled to [0, 1]
  for (let i = 0; i < plane; i += 1) {
    const p = i * 4;
    targetData[i] = rgba[p] / 255.0;
    targetData[plane + i] = rgba[p + 1] / 255.0;
    targetData[2 * plane + i] = rgba[p + 2] / 255.0;
  }

  let targetTensor = null;
  let latentTensor = null;
  let outputs = null;

  try {
    targetTensor = new ort.Tensor("float32", targetData, [1, 3, size, size]);
    latentTensor = new ort.Tensor("float32", activeLatent, [1, 512]);

    const imgInputName =
      swapperSession.inputNames.find((n) => /target|img|input/i.test(n)) ||
      swapperSession.inputNames[0];
    const embInputName =
      swapperSession.inputNames.find((n) => /source|latent|emb/i.test(n)) ||
      swapperSession.inputNames[1];

    outputs = await swapperSession.run({
      [imgInputName]: targetTensor,
      [embInputName]: latentTensor
    });

    const outTensor = outputs[swapperSession.outputNames[0]];
    const outFloat = outTensor.data;
    const outRgba = new Uint8ClampedArray(plane * 4);

    for (let i = 0; i < plane; i += 1) {
      const p = i * 4;
      outRgba[p] = Math.round(Math.min(1, Math.max(0, outFloat[i])) * 255);
      outRgba[p + 1] = Math.round(Math.min(1, Math.max(0, outFloat[plane + i])) * 255);
      outRgba[p + 2] = Math.round(Math.min(1, Math.max(0, outFloat[2 * plane + i])) * 255);
      outRgba[p + 3] = 255;
    }

    return outRgba;
  } finally {
    if (targetTensor) targetTensor.dispose();
    if (latentTensor) latentTensor.dispose();
    if (outputs) {
      for (const t of Object.values(outputs)) {
        if (t && typeof t.dispose === "function") t.dispose();
      }
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Worker Message Dispatcher                                                  */
/* -------------------------------------------------------------------------- */

self.onmessage = async (event) => {
  const { id, action, payload } = event.data;

  try {
    if (action === "init-runtime") {
      await ensureOrtLoaded();
      const cache = await checkCacheStatus();
      const hasWebGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
      postMessage({ id, ok: true, result: { hasWebGpu, cache } });
      return;
    }

    if (action === "load-models") {
      await loadModelsAndSessions(payload?.ep || "auto");
      postMessage({ id, ok: true, result: { ep: activeEP } });
      return;
    }

    if (action === "clear-cache") {
      await idbClearAll();
      postMessage({ id, ok: true });
      return;
    }

    if (action === "extract-embedding") {
      const embedding = await runArcFaceEmbedding(payload.rgbaBuffer);
      postMessage(
        { id, ok: true, result: { embeddingBuffer: embedding.buffer } },
        [embedding.buffer]
      );
      return;
    }

    if (action === "set-source-embeddings") {
      setAverageSourceEmbeddings(payload.embeddings);
      postMessage({ id, ok: true, result: { ready: Boolean(activeLatent) } });
      return;
    }

    if (action === "swap-face") {
      const outRgba = await runInSwapper128(payload.rgbaBuffer);
      postMessage(
        { id, ok: true, result: { rgbaBuffer: outRgba.buffer } },
        [outRgba.buffer]
      );
      return;
    }

    throw new Error(`Unknown worker action: ${action}`);
  } catch (err) {
    postMessage({ id, ok: false, error: err?.message || String(err) });
  }
};
