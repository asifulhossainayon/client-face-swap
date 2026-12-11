// FaceFusion Web Studio — Main Orchestrator
// Unrestricted 100% Local Pipeline: MediaPipe 5-Keypoint Alignment + ONNX Runtime Web (ArcFace + InSwapper-128) + WebCodecs MP4

const MEDIAPIPE_CDNS = [
  {
    name: "jsDelivr (0.10.21)",
    moduleUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs",
    wasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
  },
  {
    name: "jsDelivr (latest)",
    moduleUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs",
    wasmUrl: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
  }
];

const MODEL_TASK_URLS = [
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
];

const MP4BOX_CDN = "https://cdn.jsdelivr.net/npm/mp4box@0.5.4/+esm";
const MP4MUXER_CDN = "https://cdn.jsdelivr.net/npm/mp4-muxer@5.1.3/+esm";

// InsightFace canonical 5-point templates
const ARCFACE_DST_112 = [
  { x: 38.2946, y: 51.6963 },
  { x: 73.5318, y: 51.5014 },
  { x: 56.0252, y: 71.7366 },
  { x: 41.5493, y: 92.3655 },
  { x: 70.7299, y: 92.2041 }
];

// 128x128 template applies InsightFace diff_x = 8.0 horizontal centering offset
const INSWAPPER_DST_128 = ARCFACE_DST_112.map((p) => ({
  x: p.x + 8.0,
  y: p.y
}));

const MAX_OCCLUSION_HOLD_FRAMES = 5;

const state = {
  detectorReady: false,
  imageLandmarker: null,
  videoLandmarker: null,

  worker: null,
  workerMsgId: 1,
  workerPending: new Map(),
  modelsReady: false,
  activeEP: "wasm",

  sourcePhotos: [], // [{ id, url, img, width, height, embedding: Float32Array }]
  sourceIdentityReady: false,

  videoFile: null,
  videoUrl: null,
  videoLoaded: false,
  videoMeta: { width: 0, height: 0, duration: 0, fps: 30, codec: "—" },

  faceClusters: [], // [{ id, thumbUrl, embedding: Float32Array }]
  selectedClusterId: -1, // -1 = Swap All Faces

  viewMode: "split", // split | side-by-side | swapped
  splitPercent: 50,

  isRendering: false,
  cancelRenderRequested: false,
  isPreviewPlaying: false,
  monotonicTsMs: 1000,

  // Per-slot EMA smoothing + 5-frame occlusion hold
  trackHoldMap: new Map(), // slotIdx -> { keypoints, missed }

  outputBlob: null,
  outputUrl: null,
  outputExt: "mp4",

  audioCtx: null,
  audioSrcNode: null,
  audioDestNode: null,
  speakerGainNode: null
};

// Reusable offscreen processing canvases
const originalFrameCanvas = document.createElement("canvas");
const exportCanvas = document.createElement("canvas");
const align112Canvas = document.createElement("canvas");
align112Canvas.width = 112;
align112Canvas.height = 112;
const align128Canvas = document.createElement("canvas");
align128Canvas.width = 128;
align128Canvas.height = 128;
const swapped128Canvas = document.createElement("canvas");
swapped128Canvas.width = 128;
swapped128Canvas.height = 128;
const mask128Canvas = document.createElement("canvas");
mask128Canvas.width = 128;
mask128Canvas.height = 128;
const sharp128Canvas = document.createElement("canvas");
sharp128Canvas.width = 128;
sharp128Canvas.height = 128;

const el = {
  epBadge: document.getElementById("epBadge"),
  epBadgeText: document.getElementById("epBadgeText"),
  detectorBadge: document.getElementById("detectorBadge"),
  detectorBadgeText: document.getElementById("detectorBadgeText"),
  cacheBadge: document.getElementById("cacheBadge"),
  cacheBadgeText: document.getElementById("cacheBadgeText"),

  epSelect: document.getElementById("epSelect"),
  arcfaceStatus: document.getElementById("arcfaceStatus"),
  inswapperStatus: document.getElementById("inswapperStatus"),
  modelDownloadBox: document.getElementById("modelDownloadBox"),
  modelDlLabel: document.getElementById("modelDlLabel"),
  modelDlPct: document.getElementById("modelDlPct"),
  modelDlFill: document.getElementById("modelDlFill"),
  loadModelsBtn: document.getElementById("loadModelsBtn"),
  clearCacheBtn: document.getElementById("clearCacheBtn"),

  confidenceSlider: document.getElementById("confidenceSlider"),
  confidenceVal: document.getElementById("confidenceVal"),
  smoothingSlider: document.getElementById("smoothingSlider"),
  smoothingVal: document.getElementById("smoothingVal"),
  occlusionHoldToggle: document.getElementById("occlusionHoldToggle"),

  maskBlurSlider: document.getElementById("maskBlurSlider"),
  maskBlurVal: document.getElementById("maskBlurVal"),
  maskPaddingSlider: document.getElementById("maskPaddingSlider"),
  maskPaddingVal: document.getElementById("maskPaddingVal"),
  opacitySlider: document.getElementById("opacitySlider"),
  opacityVal: document.getElementById("opacityVal"),
  colorTransferToggle: document.getElementById("colorTransferToggle"),
  sharpenToggle: document.getElementById("sharpenToggle"),

  viewTabBtns: Array.from(document.querySelectorAll(".tab-btn")),
  viewportPlaceholder: document.getElementById("viewportPlaceholder"),
  viewportCanvas: document.getElementById("viewportCanvas"),
  splitSliderOverlay: document.getElementById("splitSliderOverlay"),
  splitLineVisual: document.getElementById("splitLineVisual"),
  splitRange: document.getElementById("splitRange"),

  playPreviewBtn: document.getElementById("playPreviewBtn"),
  scrubTimeCur: document.getElementById("scrubTimeCur"),
  frameScrubBar: document.getElementById("frameScrubBar"),
  scrubTimeDur: document.getElementById("scrubTimeDur"),
  refreshFrameBtn: document.getElementById("refreshFrameBtn"),

  scanFacesBtn: document.getElementById("scanFacesBtn"),
  faceStrip: document.getElementById("faceStrip"),
  swapAllChip: document.getElementById("swapAllChip"),

  consoleLog: document.getElementById("consoleLog"),
  clearConsoleBtn: document.getElementById("clearConsoleBtn"),

  sourceFaceInput: document.getElementById("sourceFaceInput"),
  sourceDropzone: document.getElementById("sourceDropzone"),
  sourceThumbs: document.getElementById("sourceThumbs"),
  embeddingStatus: document.getElementById("embeddingStatus"),

  targetVideoInput: document.getElementById("targetVideoInput"),
  videoDropzone: document.getElementById("videoDropzone"),
  videoDzEmpty: document.getElementById("videoDzEmpty"),
  hiddenSourceVideo: document.getElementById("hiddenSourceVideo"),
  specRes: document.getElementById("specRes"),
  specFps: document.getElementById("specFps"),
  specCodec: document.getElementById("specCodec"),
  specDur: document.getElementById("specDur"),

  pipelineModeText: document.getElementById("pipelineModeText"),
  renderStageLabel: document.getElementById("renderStageLabel"),
  renderPctLabel: document.getElementById("renderPctLabel"),
  renderProgressFill: document.getElementById("renderProgressFill"),
  statFrames: document.getElementById("statFrames"),
  statFps: document.getElementById("statFps"),
  statEta: document.getElementById("statEta"),
  statHeld: document.getElementById("statHeld"),

  renderVideoBtn: document.getElementById("renderVideoBtn"),
  cancelRenderBtn: document.getElementById("cancelRenderBtn"),
  downloadOutputBtn: document.getElementById("downloadOutputBtn"),
  outputPreviewWrap: document.getElementById("outputPreviewWrap"),
  outputSizeLabel: document.getElementById("outputSizeLabel"),
  outputVideoPlayer: document.getElementById("outputVideoPlayer")
};

/* -------------------------------------------------------------------------- */
/* Console Logging & UI State Helpers                                         */
/* -------------------------------------------------------------------------- */

function logMsg(message, level = "info") {
  const row = document.createElement("div");
  row.className = `log-row ${level}`;

  const ts = document.createElement("span");
  ts.className = "log-ts";
  ts.textContent = new Date().toTimeString().slice(0, 8);

  const txt = document.createElement("span");
  txt.className = "log-txt";
  txt.textContent = message;

  row.append(ts, txt);
  el.consoleLog.appendChild(row);
  el.consoleLog.scrollTop = el.consoleLog.scrollHeight;
}

function setPill(pillEl, textEl, kind, text) {
  pillEl.className = `pill pill-${kind}`;
  textEl.textContent = text;
}

function formatClock(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function formatShortEta(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "—";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function updateButtons() {
  const canPreview = state.detectorReady && state.videoLoaded && !state.isRendering;
  el.playPreviewBtn.disabled = !canPreview;
  el.frameScrubBar.disabled = !canPreview;
  el.refreshFrameBtn.disabled = !canPreview;
  el.scanFacesBtn.disabled = !(state.detectorReady && state.modelsReady && state.videoLoaded && !state.isRendering);

  const canRender =
    state.detectorReady &&
    state.modelsReady &&
    state.sourceIdentityReady &&
    state.videoLoaded &&
    !state.isRendering;

  el.renderVideoBtn.disabled = !canRender;
  el.renderVideoBtn.classList.toggle("hidden", state.isRendering);
  el.cancelRenderBtn.classList.toggle("hidden", !state.isRendering);
  el.downloadOutputBtn.disabled = !state.outputBlob || state.isRendering;
  el.loadModelsBtn.disabled = state.isRendering;

  if (!state.isRendering && !state.outputBlob) {
    if (!state.modelsReady) {
      el.renderStageLabel.textContent = "Click 'Load / Download Models' to initialize ONNX weights";
    } else if (!state.sourceIdentityReady) {
      el.renderStageLabel.textContent = "Add one or more source face photos";
    } else if (!state.videoLoaded) {
      el.renderStageLabel.textContent = "Upload a target video to begin";
    } else {
      el.renderStageLabel.textContent = "Ready — scrub preview or click 'Render Full Video'";
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Web Worker RPC Bridge                                                      */
/* -------------------------------------------------------------------------- */

function callWorker(action, payload = {}, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = state.workerMsgId++;
    state.workerPending.set(id, { resolve, reject });
    state.worker.postMessage({ id, action, payload }, transfer);
  });
}

function initWorker() {
  state.worker = new Worker("inference.worker.js", { type: "module" });

  state.worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "log") {
      logMsg(msg.message, msg.level);
      return;
    }
    if (msg.type === "model-status") {
      const targetEl = msg.modelId === "arcface" ? el.arcfaceStatus : el.inswapperStatus;
      targetEl.className = `mini-status ${msg.status}`;
      targetEl.textContent =
        msg.status === "cached" ? "Ready" : msg.status === "loading" ? "Loading..." : msg.status;
      return;
    }
    if (msg.type === "download-progress") {
      el.modelDownloadBox.classList.remove("hidden");
      const mbLoaded = (msg.loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = msg.total ? (msg.total / (1024 * 1024)).toFixed(1) : "?";
      const pct = msg.total ? Math.min(100, (msg.loaded / msg.total) * 100) : 0;
      el.modelDlLabel.textContent = `Downloading ${msg.label} (${mbLoaded}/${mbTotal} MB)`;
      el.modelDlPct.textContent = `${pct.toFixed(0)}%`;
      el.modelDlFill.style.width = `${pct.toFixed(1)}%`;
      return;
    }
    if (msg.type === "models-ready") {
      el.modelDownloadBox.classList.add("hidden");
      state.activeEP = msg.ep;
      state.modelsReady = true;
      const epLabel = msg.ep === "webgpu" ? "WebGPU" : "WASM SIMD";
      setPill(el.epBadge, el.epBadgeText, "ready", `ONNX: ${epLabel}`);
      setPill(el.cacheBadge, el.cacheBadgeText, "ready", "Models: Cached ✓");
      logMsg(`Neural models ready on ${epLabel}.`, "success");
      updateButtons();
      return;
    }

    const pending = state.workerPending.get(msg.id);
    if (!pending) return;
    state.workerPending.delete(msg.id);
    if (msg.ok) pending.resolve(msg.result);
    else pending.reject(new Error(msg.error || "Worker error"));
  };

  state.worker.onerror = (err) => {
    logMsg(`Inference Worker error: ${err.message}`, "error");
    setPill(el.epBadge, el.epBadgeText, "error", "Worker Error");
  };

  callWorker("init-runtime")
    .then(({ hasWebGpu, cache }) => {
      const epText = hasWebGpu ? "WebGPU Ready" : "WASM SIMD Ready";
      setPill(el.epBadge, el.epBadgeText, "idle", epText);

      if (cache.arcfaceCached) {
        el.arcfaceStatus.className = "mini-status cached";
        el.arcfaceStatus.textContent = "Cached";
      }
      if (cache.inswapperCached) {
        el.inswapperStatus.className = "mini-status cached";
        el.inswapperStatus.textContent = "Cached";
      }

      if (cache.arcfaceCached && cache.inswapperCached) {
        setPill(el.cacheBadge, el.cacheBadgeText, "idle", "Models: Cached (Click Load)");
        logMsg("Cached ONNX weights found in IndexedDB. Auto-loading sessions...", "info");
        triggerModelLoad();
      } else {
        logMsg("ONNX Runtime Worker ready. Click 'Load / Download Models' to fetch weights.", "info");
      }
    })
    .catch((err) => {
      setPill(el.epBadge, el.epBadgeText, "error", "Runtime Init Failed");
      logMsg(`ONNX runtime initialization failed: ${err.message}`, "error");
    });
}

async function triggerModelLoad() {
  try {
    state.modelsReady = false;
    updateButtons();
    setPill(el.epBadge, el.epBadgeText, "loading", "Compiling ONNX...");
    await callWorker("load-models", { ep: el.epSelect.value });
    if (state.sourcePhotos.length > 0) {
      await extractAllSourceEmbeddings();
    }
  } catch (err) {
    setPill(el.epBadge, el.epBadgeText, "error", "Model Load Failed");
    el.modelDownloadBox.classList.add("hidden");
    logMsg(`Model loading failed: ${err.message}`, "error");
    updateButtons();
  }
}

/* -------------------------------------------------------------------------- */
/* MediaPipe 5-Keypoint Detector (Unrestricted Low-Threshold Support)         */
/* -------------------------------------------------------------------------- */

async function createMediaPipeLandmarker(FilesetResolver, FaceLandmarker, vision, runningMode, confidence) {
  const delegates = ["GPU", "CPU"];
  let lastErr = null;

  for (const modelUrl of MODEL_TASK_URLS) {
    for (const delegate of delegates) {
      try {
        return await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelUrl, delegate },
          runningMode,
          numFaces: 5,
          minFaceDetectionConfidence: confidence,
          minFacePresenceConfidence: confidence,
          minTrackingConfidence: confidence,
          outputFaceBlendshapes: false,
          outputFacialTransformationMatrixes: false
        });
      } catch (err) {
        lastErr = err;
      }
    }
  }
  throw lastErr || new Error(`Failed to initialize FaceLandmarker (${runningMode}).`);
}

async function initKeypointDetector() {
  setPill(el.detectorBadge, el.detectorBadgeText, "loading", "Loading 5-KP Detector...");
  const confidence = Number(el.confidenceSlider.value);

  for (const cdn of MEDIAPIPE_CDNS) {
    try {
      const pkg = await import(cdn.moduleUrl);
      const { FilesetResolver, FaceLandmarker } = pkg;
      const vision = await FilesetResolver.forVisionTasks(cdn.wasmUrl);

      state.imageLandmarker = await createMediaPipeLandmarker(
        FilesetResolver,
        FaceLandmarker,
        vision,
        "IMAGE",
        confidence
      );
      state.videoLandmarker = await createMediaPipeLandmarker(
        FilesetResolver,
        FaceLandmarker,
        vision,
        "VIDEO",
        confidence
      );

      state.detectorReady = true;
      setPill(el.detectorBadge, el.detectorBadgeText, "ready", "5-KP Detector Ready");
      logMsg(`MediaPipe 5-keypoint detector ready (${cdn.name}, threshold=${confidence}).`, "success");
      updateButtons();
      return;
    } catch (err) {
      logMsg(`Detector CDN ${cdn.name} failed: ${err.message}`, "warning");
    }
  }

  setPill(el.detectorBadge, el.detectorBadgeText, "error", "Detector Failed");
  logMsg("Failed to initialize MediaPipe keypoint detector.", "error");
}

function updateDetectorConfidence() {
  const c = Number(el.confidenceSlider.value);
  if (!state.detectorReady) return;
  try {
    state.imageLandmarker?.setOptions({
      minFaceDetectionConfidence: c,
      minFacePresenceConfidence: c,
      minTrackingConfidence: c
    });
    state.videoLandmarker?.setOptions({
      minFaceDetectionConfidence: c,
      minFacePresenceConfidence: c,
      minTrackingConfidence: c
    });
  } catch (err) {
    logMsg(`Confidence update note: ${err.message}`, "warning");
  }
}

function extract5KeypointsPx(landmarks, width, height) {
  const avg = (idxA, idxB) => ({
    x: ((landmarks[idxA].x + landmarks[idxB].x) * 0.5) * width,
    y: ((landmarks[idxA].y + landmarks[idxB].y) * 0.5) * height
  });

  // Left eye, Right eye, Nose tip, Left mouth corner, Right mouth corner
  return [
    avg(33, 133),
    avg(362, 263),
    { x: landmarks[1].x * width, y: landmarks[1].y * height },
    { x: landmarks[61].x * width, y: landmarks[61].y * height },
    { x: landmarks[291].x * width, y: landmarks[291].y * height }
  ];
}

function computeFaceBoundingBox(keypoints, width, height) {
  const eyeDist = Math.hypot(keypoints[1].x - keypoints[0].x, keypoints[1].y - keypoints[0].y);
  const cx = (keypoints[0].x + keypoints[1].x + keypoints[2].x + keypoints[3].x + keypoints[4].x) / 5;
  const cy = (keypoints[0].y + keypoints[1].y + keypoints[2].y + keypoints[3].y + keypoints[4].y) / 5;
  const boxSize = Math.max(40, eyeDist * 2.75);
  const x = Math.max(0, Math.round(cx - boxSize * 0.5));
  const y = Math.max(0, Math.round(cy - boxSize * 0.48));
  const w = Math.min(width - x, Math.round(boxSize));
  const h = Math.min(height - y, Math.round(boxSize));
  return { x, y, w, h };
}

/* -------------------------------------------------------------------------- */
/* Umeyama 2D Similarity Transform & Inverse Warp                             */
/* -------------------------------------------------------------------------- */

function estimateSimilarityTransform(srcPts, dstPts) {
  const n = srcPts.length;
  let sxMean = 0, syMean = 0, dxMean = 0, dyMean = 0;

  for (let i = 0; i < n; i += 1) {
    sxMean += srcPts[i].x;
    syMean += srcPts[i].y;
    dxMean += dstPts[i].x;
    dyMean += dstPts[i].y;
  }
  sxMean /= n;
  syMean /= n;
  dxMean /= n;
  dyMean /= n;

  let varSrc = 0;
  let a = 0;
  let b = 0;

  for (let i = 0; i < n; i += 1) {
    const sx = srcPts[i].x - sxMean;
    const sy = srcPts[i].y - syMean;
    const dx = dstPts[i].x - dxMean;
    const dy = dstPts[i].y - dyMean;

    varSrc += sx * sx + sy * sy;
    a += dx * sx + dy * sy;
    b += dy * sx - dx * sy;
  }

  varSrc /= n;
  a /= n;
  b /= n;

  const normAB = Math.hypot(a, b) || 1e-9;
  const scale = normAB / Math.max(1e-9, varSrc);
  const cos = a / normAB;
  const sin = b / normAB;

  const m00 = scale * cos;
  const m01 = -scale * sin;
  const m10 = scale * sin;
  const m11 = scale * cos;

  const tx = dxMean - (m00 * sxMean + m01 * syMean);
  const ty = dyMean - (m10 * sxMean + m11 * syMean);

  return { a: m00, b: m10, c: m01, d: m11, e: tx, f: ty };
}

function invertAffineMatrix(m) {
  const det = m.a * m.d - m.b * m.c;
  if (Math.abs(det) < 1e-9) {
    return { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
  }
  const invDet = 1 / det;
  const a = m.d * invDet;
  const b = -m.b * invDet;
  const c = -m.c * invDet;
  const d = m.a * invDet;
  const e = (m.c * m.f - m.d * m.e) * invDet;
  const f = (m.b * m.e - m.a * m.f) * invDet;
  return { a, b, c, d, e, f };
}

function warpToAlignedCanvas(sourceCanvas, matrix, dstCanvas) {
  const ctx = dstCanvas.getContext("2d", { willReadFrequently: true });
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, dstCanvas.width, dstCanvas.height);
  ctx.setTransform(matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.restore();
}

/* -------------------------------------------------------------------------- */
/* Source Face Reference Photos & ArcFace 512-D Averaging                     */
/* -------------------------------------------------------------------------- */

function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
  }
  return dot;
}

async function extractEmbeddingForCanvas(srcCanvas, keypoints) {
  const m112 = estimateSimilarityTransform(keypoints, ARCFACE_DST_112);
  warpToAlignedCanvas(srcCanvas, m112, align112Canvas);
  const imgData = align112Canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, 112, 112);
  const copyBuf = imgData.data.buffer.slice(0);
  const { embeddingBuffer } = await callWorker("extract-embedding", { rgbaBuffer: copyBuf }, [copyBuf]);
  return new Float32Array(embeddingBuffer);
}

async function syncSourceEmbeddingsToWorker() {
  const valid = state.sourcePhotos.filter((p) => p.embedding instanceof Float32Array);
  if (valid.length === 0) {
    state.sourceIdentityReady = false;
    el.embeddingStatus.textContent = "Identity Vector: Not extracted";
    await callWorker("set-source-embeddings", { embeddings: [] });
    updateButtons();
    return;
  }

  const rawBuffers = valid.map((p) => p.embedding.buffer.slice(0));
  await callWorker("set-source-embeddings", { embeddings: rawBuffers }, rawBuffers);
  state.sourceIdentityReady = true;
  el.embeddingStatus.textContent = `Identity Vector: Locked (${valid.length} photo${
    valid.length > 1 ? "s" : ""
  } averaged, 512-D)`;
  updateButtons();

  if (state.videoLoaded) {
    await swapAndDisplayCurrentFrame();
  }
}

async function extractAllSourceEmbeddings() {
  if (!state.detectorReady || !state.modelsReady) return;

  for (const photo of state.sourcePhotos) {
    if (photo.embedding) continue;
    try {
      const tmp = document.createElement("canvas");
      tmp.width = photo.width;
      tmp.height = photo.height;
      tmp.getContext("2d").drawImage(photo.img, 0, 0, photo.width, photo.height);

      const res = state.imageLandmarker.detect(tmp);
      if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
        logMsg(`No face detected in reference photo "${photo.name}".`, "warning");
        continue;
      }

      const kps = extract5KeypointsPx(res.faceLandmarks[0], photo.width, photo.height);
      photo.embedding = await extractEmbeddingForCanvas(tmp, kps);
      logMsg(`Extracted 512-D ArcFace embedding from "${photo.name}".`, "success");
    } catch (err) {
      logMsg(`Embedding failed for "${photo.name}": ${err.message}`, "error");
    }
  }

  await syncSourceEmbeddingsToWorker();
}

function renderSourceThumbnails() {
  el.sourceThumbs.innerHTML = "";
  el.sourceThumbs.classList.toggle("hidden", state.sourcePhotos.length === 0);

  state.sourcePhotos.forEach((photo) => {
    const chip = document.createElement("div");
    chip.className = "src-thumb-chip";

    const img = document.createElement("img");
    img.src = photo.url;
    img.alt = photo.name;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "src-remove-btn";
    btn.textContent = "×";
    btn.title = "Remove reference photo";
    btn.addEventListener("click", async () => {
      URL.revokeObjectURL(photo.url);
      state.sourcePhotos = state.sourcePhotos.filter((p) => p.id !== photo.id);
      renderSourceThumbnails();
      if (state.modelsReady) {
        await syncSourceEmbeddingsToWorker();
      }
    });

    chip.append(img, btn);
    el.sourceThumbs.appendChild(chip);
  });
}

async function handleSourcePhotoFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (files.length === 0) return;

  for (const file of files) {
    const url = URL.createObjectURL(file);
    const img = await new Promise((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = reject;
      i.src = url;
    }).catch(() => null);

    if (!img) {
      URL.revokeObjectURL(url);
      continue;
    }

    const scale = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
    state.sourcePhotos.push({
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      name: file.name,
      url,
      img,
      width: Math.max(1, Math.round(img.naturalWidth * scale)),
      height: Math.max(1, Math.round(img.naturalHeight * scale)),
      embedding: null
    });
  }

  renderSourceThumbnails();
  if (state.detectorReady && state.modelsReady) {
    await extractAllSourceEmbeddings();
  } else {
    el.embeddingStatus.textContent = "Photos queued — load ONNX models to extract 512-D embeddings.";
  }
}

/* -------------------------------------------------------------------------- */
/* Color Transfer, Feathered Mask & Unsharp Detail Enhancement                */
/* -------------------------------------------------------------------------- */

function harmonizeAndSharpen128(orig128Data, swapped128Data) {
  const applyColor = el.colorTransferToggle.checked;
  const applySharpen = el.sharpenToggle.checked;
  const total = 128 * 128;

  if (applyColor) {
    // Compute RGB mean/std in inner face core (x in [24..104], y in [24..108])
    let oR = 0, oG = 0, oB = 0;
    let sR = 0, sG = 0, sB = 0;
    let cnt = 0;

    for (let y = 24; y < 108; y += 2) {
      for (let x = 24; x < 104; x += 2) {
        const p = (y * 128 + x) * 4;
        oR += orig128Data[p];
        oG += orig128Data[p + 1];
        oB += orig128Data[p + 2];
        sR += swapped128Data[p];
        sG += swapped128Data[p + 1];
        sB += swapped128Data[p + 2];
        cnt += 1;
      }
    }

    const meanOR = oR / cnt, meanOG = oG / cnt, meanOB = oB / cnt;
    const meanSR = sR / cnt, meanSG = sG / cnt, meanSB = sB / cnt;

    let vOR = 0, vOG = 0, vOB = 0;
    let vSR = 0, vSG = 0, vSB = 0;

    for (let y = 24; y < 108; y += 2) {
      for (let x = 24; x < 104; x += 2) {
        const p = (y * 128 + x) * 4;
        vOR += (orig128Data[p] - meanOR) ** 2;
        vOG += (orig128Data[p + 1] - meanOG) ** 2;
        vOB += (orig128Data[p + 2] - meanOB) ** 2;
        vSR += (swapped128Data[p] - meanSR) ** 2;
        vSG += (swapped128Data[p + 1] - meanSG) ** 2;
        vSB += (swapped128Data[p + 2] - meanSB) ** 2;
      }
    }

    const scaleR = Math.min(1.45, Math.max(0.65, Math.sqrt(vOR / cnt) / Math.max(8, Math.sqrt(vSR / cnt))));
    const scaleG = Math.min(1.45, Math.max(0.65, Math.sqrt(vOG / cnt) / Math.max(8, Math.sqrt(vSG / cnt))));
    const scaleB = Math.min(1.45, Math.max(0.65, Math.sqrt(vOB / cnt) / Math.max(8, Math.sqrt(vSB / cnt))));

    for (let i = 0; i < total; i += 1) {
      const p = i * 4;
      const r = (swapped128Data[p] - meanSR) * scaleR + meanOR;
      const g = (swapped128Data[p + 1] - meanSG) * scaleG + meanOG;
      const b = (swapped128Data[p + 2] - meanSB) * scaleB + meanOB;

      // Blend 80% transferred tone + 20% original generator chromaticity for natural look
      swapped128Data[p] = Math.round(Math.min(255, Math.max(0, r * 0.8 + swapped128Data[p] * 0.2)));
      swapped128Data[p + 1] = Math.round(Math.min(255, Math.max(0, g * 0.8 + swapped128Data[p + 1] * 0.2)));
      swapped128Data[p + 2] = Math.round(Math.min(255, Math.max(0, b * 0.8 + swapped128Data[p + 2] * 0.2)));
    }
  }

  if (applySharpen) {
    // Fast 3x3 unsharp kernel (amount = 0.28)
    const copy = new Uint8ClampedArray(swapped128Data);
    const amt = 0.28;
    for (let y = 1; y < 127; y += 1) {
      for (let x = 1; x < 127; x += 1) {
        const idx = (y * 128 + x) * 4;
        for (let c = 0; c < 3; c += 1) {
          const center = copy[idx + c];
          const avgNeighbor =
            (copy[idx - 4 + c] +
              copy[idx + 4 + c] +
              copy[idx - 512 + c] +
              copy[idx + 512 + c]) *
            0.25;
          const sharpened = center + amt * (center - avgNeighbor);
          swapped128Data[idx + c] = Math.round(Math.min(255, Math.max(0, sharpened)));
        }
      }
    }
  }
}

function buildFeathered128Mask() {
  const blurPx = Number(el.maskBlurSlider.value);
  const paddingPct = Number(el.maskPaddingSlider.value) / 100;
  const opacity = Number(el.opacitySlider.value) / 100;

  const ctx = mask128Canvas.getContext("2d", { willReadFrequently: true });
  ctx.clearRect(0, 0, 128, 128);

  const margin = Math.max(4, Math.round(14 - paddingPct * 40));
  const rx = Math.max(20, 64 - margin);
  const ry = Math.max(24, 64 - margin * 0.82);

  ctx.save();
  if ("filter" in ctx) {
    ctx.filter = `blur(${Math.max(1, Math.round(blurPx * 0.55))}px)`;
  }
  ctx.globalAlpha = opacity;
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.ellipse(64, 65, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/* -------------------------------------------------------------------------- */
/* Multi-Face Target Clustering & Frame Swapping                              */
/* -------------------------------------------------------------------------- */

function smoothKeypoints(prev, next, alpha) {
  if (!prev || alpha <= 0.01) return next;
  const keep = alpha;
  const take = 1 - keep;
  return next.map((p, i) => ({
    x: prev[i].x * keep + p.x * take,
    y: prev[i].y * keep + p.y * take
  }));
}

async function detectFrameFacesWithHold(sourceCanvas) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  state.monotonicTsMs += 33;

  let detectedList = [];
  try {
    const res = state.videoLandmarker.detectForVideo(sourceCanvas, state.monotonicTsMs);
    if (res.faceLandmarks && res.faceLandmarks.length > 0) {
      detectedList = res.faceLandmarks.map((lms) => extract5KeypointsPx(lms, w, h));
    }
  } catch (err) {
    logMsg(`Video keypoint detection warning: ${err.message}`, "warning");
  }

  const smoothFactor = Number(el.smoothingSlider.value) / 100;
  const holdEnabled = el.occlusionHoldToggle.checked;
  const activeFaces = [];
  let heldFramesThisTick = 0;

  if (detectedList.length > 0) {
    detectedList.forEach((kps, idx) => {
      const prev = state.trackHoldMap.get(idx);
      const smoothed = smoothKeypoints(prev?.keypoints, kps, smoothFactor);
      state.trackHoldMap.set(idx, { keypoints: smoothed, missed: 0 });
      activeFaces.push(smoothed);
    });
    // Trim extra stale slots
    for (const key of state.trackHoldMap.keys()) {
      if (key >= detectedList.length) state.trackHoldMap.delete(key);
    }
  } else if (holdEnabled) {
    for (const [idx, entry] of state.trackHoldMap.entries()) {
      entry.missed += 1;
      if (entry.missed <= MAX_OCCLUSION_HOLD_FRAMES && entry.keypoints) {
        activeFaces.push(entry.keypoints);
        heldFramesThisTick += 1;
      } else {
        state.trackHoldMap.delete(idx);
      }
    }
  } else {
    state.trackHoldMap.clear();
  }

  return { activeFaces, held: heldFramesThisTick > 0 };
}

async function shouldSwapFace(sourceCanvas, keypoints) {
  if (state.selectedClusterId === -1 || state.faceClusters.length === 0) {
    return true;
  }
  const targetCluster = state.faceClusters.find((c) => c.id === state.selectedClusterId);
  if (!targetCluster) return true;

  try {
    const emb = await extractEmbeddingForCanvas(sourceCanvas, keypoints);
    const sim = cosineSimilarity(emb, targetCluster.embedding);
    return sim >= 0.32;
  } catch {
    return true;
  }
}

async function processFrameIntoExportCanvas() {
  const w = originalFrameCanvas.width;
  const h = originalFrameCanvas.height;

  exportCanvas.width = w;
  exportCanvas.height = h;
  const outCtx = exportCanvas.getContext("2d");
  outCtx.drawImage(originalFrameCanvas, 0, 0);

  if (!state.detectorReady) return { held: false };

  const { activeFaces, held } = await detectFrameFacesWithHold(originalFrameCanvas);
  if (!state.modelsReady || !state.sourceIdentityReady || activeFaces.length === 0) {
    return { held };
  }

  buildFeathered128Mask();

  for (const keypoints of activeFaces) {
    const match = await shouldSwapFace(originalFrameCanvas, keypoints);
    if (!match) continue;

    // 1. Align target face onto 128x128 template via Umeyama similarity transform
    const m128 = estimateSimilarityTransform(keypoints, INSWAPPER_DST_128);
    warpToAlignedCanvas(originalFrameCanvas, m128, align128Canvas);

    const alignCtx = align128Canvas.getContext("2d", { willReadFrequently: true });
    const orig128ImgData = alignCtx.getImageData(0, 0, 128, 128);
    const transferBuf = orig128ImgData.data.buffer.slice(0);

    // 2. Run inswapper_128.onnx inside Web Worker
    const { rgbaBuffer } = await callWorker("swap-face", { rgbaBuffer: transferBuf }, [transferBuf]);
    const swappedBytes = new Uint8ClampedArray(rgbaBuffer);

    // 3. Harmonize lighting/color + optional sharpening on 128x128 patch
    harmonizeAndSharpen128(orig128ImgData.data, swappedBytes);

    const swpCtx = swapped128Canvas.getContext("2d", { willReadFrequently: true });
    swpCtx.putImageData(new ImageData(swappedBytes, 128, 128), 0, 0);

    // Apply feathered elliptical mask onto sharp128Canvas
    const sCtx = sharp128Canvas.getContext("2d");
    sCtx.clearRect(0, 0, 128, 128);
    sCtx.drawImage(swapped128Canvas, 0, 0);
    sCtx.globalCompositeOperation = "destination-in";
    sCtx.drawImage(mask128Canvas, 0, 0);
    sCtx.globalCompositeOperation = "source-over";

    // 4. Inverse-warp 128x128 feathered swapped face back onto full-res frame
    const invM = invertAffineMatrix(m128);
    outCtx.save();
    outCtx.setTransform(invM.a, invM.b, invM.c, invM.d, invM.e, invM.f);
    outCtx.imageSmoothingEnabled = true;
    outCtx.imageSmoothingQuality = "high";
    outCtx.drawImage(sharp128Canvas, 0, 0);
    outCtx.restore();
  }

  return { held };
}

function renderViewportDisplay() {
  if (!originalFrameCanvas.width || !exportCanvas.width) return;

  const w = exportCanvas.width;
  const h = exportCanvas.height;
  const vp = el.viewportCanvas;
  const ctx = vp.getContext("2d");

  el.viewportPlaceholder.classList.add("hidden");
  vp.classList.remove("hidden");
  el.splitSliderOverlay.classList.toggle("hidden", state.viewMode !== "split");

  if (state.viewMode === "side-by-side") {
    vp.width = w * 2;
    vp.height = h;
    ctx.drawImage(originalFrameCanvas, 0, 0);
    ctx.drawImage(exportCanvas, w, 0);
    ctx.fillStyle = "#22d3ee";
    ctx.fillRect(w - 1, 0, 2, h);
  } else if (state.viewMode === "split") {
    vp.width = w;
    vp.height = h;
    ctx.drawImage(exportCanvas, 0, 0);

    const splitX = Math.round((state.splitPercent / 100) * w);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, h);
    ctx.clip();
    ctx.drawImage(originalFrameCanvas, 0, 0);
    ctx.restore();

    ctx.fillStyle = "#22d3ee";
    ctx.fillRect(splitX - 1, 0, 2, h);
    el.splitLineVisual.style.left = `${state.splitPercent}%`;
  } else {
    vp.width = w;
    vp.height = h;
    ctx.drawImage(exportCanvas, 0, 0);
  }
}

async function swapAndDisplayCurrentFrame() {
  if (!state.videoLoaded || !el.hiddenSourceVideo.videoWidth) return;
  const vw = el.hiddenSourceVideo.videoWidth;
  const vh = el.hiddenSourceVideo.videoHeight;

  originalFrameCanvas.width = vw;
  originalFrameCanvas.height = vh;
  originalFrameCanvas.getContext("2d").drawImage(el.hiddenSourceVideo, 0, 0, vw, vh);

  await processFrameIntoExportCanvas();
  renderViewportDisplay();
}

/* -------------------------------------------------------------------------- */
/* Multi-Face Video Scanner                                                   */
/* -------------------------------------------------------------------------- */

function renderFaceSelectorStrip() {
  el.faceStrip.innerHTML = "";
  el.faceStrip.appendChild(el.swapAllChip);
  el.swapAllChip.classList.toggle("active", state.selectedClusterId === -1);

  state.faceClusters.forEach((cluster, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `face-target-card ${state.selectedClusterId === cluster.id ? "active" : ""}`;

    const img = document.createElement("img");
    img.src = cluster.thumbUrl;
    img.alt = `Person #${idx + 1}`;

    const lbl = document.createElement("span");
    lbl.className = "face-label";
    lbl.textContent = `Person #${idx + 1}`;

    btn.append(img, lbl);
    btn.addEventListener("click", async () => {
      state.selectedClusterId = cluster.id;
      renderFaceSelectorStrip();
      if (!state.isRendering && state.videoLoaded) {
        await swapAndDisplayCurrentFrame();
      }
    });
    el.faceStrip.appendChild(btn);
  });
}

async function scanVideoFaces() {
  if (!state.detectorReady || !state.modelsReady || !state.videoLoaded || state.isRendering) return;

  el.scanFacesBtn.disabled = true;
  el.scanFacesBtn.textContent = "Scanning...";
  logMsg("Scanning video timeline to identify unique target faces...", "info");

  const prevTime = el.hiddenSourceVideo.currentTime;
  el.hiddenSourceVideo.pause();

  state.faceClusters.forEach((c) => URL.revokeObjectURL(c.thumbUrl));
  state.faceClusters = [];
  state.selectedClusterId = -1;

  const duration = el.hiddenSourceVideo.duration || 1;
  const sampleCount = Math.min(8, Math.max(3, Math.floor(duration)));
  const scanCanvas = document.createElement("canvas");
  const vw = el.hiddenSourceVideo.videoWidth;
  const vh = el.hiddenSourceVideo.videoHeight;
  scanCanvas.width = vw;
  scanCanvas.height = vh;
  const scanCtx = scanCanvas.getContext("2d");

  try {
    for (let s = 0; s < sampleCount; s += 1) {
      const targetTime = Math.min(duration - 0.05, (duration * (s + 0.5)) / sampleCount);
      await seekVideo(el.hiddenSourceVideo, targetTime);
      scanCtx.drawImage(el.hiddenSourceVideo, 0, 0, vw, vh);

      const res = state.imageLandmarker.detect(scanCanvas);
      if (!res.faceLandmarks) continue;

      for (const lms of res.faceLandmarks) {
        const kps = extract5KeypointsPx(lms, vw, vh);
        const emb = await extractEmbeddingForCanvas(scanCanvas, kps);

        const existing = state.faceClusters.find((c) => cosineSimilarity(c.embedding, emb) >= 0.42);
        if (!existing) {
          const box = computeFaceBoundingBox(kps, vw, vh);
          const thumbCanvas = document.createElement("canvas");
          thumbCanvas.width = 96;
          thumbCanvas.height = 96;
          thumbCanvas.getContext("2d").drawImage(scanCanvas, box.x, box.y, box.w, box.h, 0, 0, 96, 96);
          const thumbBlob = await new Promise((r) => thumbCanvas.toBlob(r, "image/jpeg", 0.9));
          state.faceClusters.push({
            id: state.faceClusters.length + 1,
            thumbUrl: URL.createObjectURL(thumbBlob),
            embedding: emb
          });
        }
      }
    }

    logMsg(`Video scan complete: found ${state.faceClusters.length} unique face(s).`, "success");
    renderFaceSelectorStrip();
  } catch (err) {
    logMsg(`Face scan warning: ${err.message}`, "warning");
  } finally {
    await seekVideo(el.hiddenSourceVideo, prevTime);
    el.scanFacesBtn.textContent = "Scan Video Faces";
    updateButtons();
  }
}

/* -------------------------------------------------------------------------- */
/* Video Loading & Probe                                                      */
/* -------------------------------------------------------------------------- */

function seekVideo(videoEl, timeSec) {
  return new Promise((resolve) => {
    if (Math.abs(videoEl.currentTime - timeSec) < 0.015) {
      resolve();
      return;
    }
    const onSeeked = () => {
      videoEl.removeEventListener("seeked", onSeeked);
      resolve();
    };
    videoEl.addEventListener("seeked", onSeeked);
    videoEl.currentTime = timeSec;
  });
}

async function probeMp4Metadata(file) {
  try {
    const { default: MP4Box } = await import(MP4BOX_CDN);
    const mp4file = MP4Box.createFile();
    const headChunk = await file.slice(0, Math.min(file.size, 8 * 1024 * 1024)).arrayBuffer();
    headChunk.fileStart = 0;

    return await new Promise((resolve) => {
      let done = false;
      mp4file.onReady = (info) => {
        if (done) return;
        done = true;
        const vt = info.videoTracks?.[0];
        if (!vt) {
          resolve(null);
          return;
        }
        const durSec = vt.duration / (vt.timescale || 1);
        const fps = vt.nb_samples && durSec > 0 ? Math.round(vt.nb_samples / durSec) : 30;
        resolve({
          codec: vt.codec || "avc1",
          fps: Math.max(1, Math.min(120, fps))
        });
      };
      mp4file.onError = () => {
        if (!done) { done = true; resolve(null); }
      };
      mp4file.appendBuffer(headChunk);
      setTimeout(() => { if (!done) { done = true; resolve(null); } }, 1200);
    });
  } catch {
    return null;
  }
}

async function handleTargetVideoFile(file) {
  if (!file) return;
  if (state.isRendering) return;

  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoFile = file;
  state.videoUrl = URL.createObjectURL(file);
  state.videoLoaded = false;
  state.trackHoldMap.clear();

  el.hiddenSourceVideo.src = state.videoUrl;
  el.hiddenSourceVideo.load();
  el.videoDzEmpty.classList.add("hidden");
  el.hiddenSourceVideo.classList.remove("hidden");

  const mp4Info = await probeMp4Metadata(file);
  if (mp4Info) {
    state.videoMeta.fps = mp4Info.fps;
    state.videoMeta.codec = mp4Info.codec;
    el.specFps.textContent = `${mp4Info.fps} fps`;
    el.specCodec.textContent = mp4Info.codec;
  } else {
    state.videoMeta.fps = 30;
    state.videoMeta.codec = file.type || "container";
    el.specFps.textContent = "~30 fps";
    el.specCodec.textContent = file.type ? file.type.split("/")[1] : "video";
  }

  logMsg(`Loaded target video "${file.name}" (${(file.size / (1024 * 1024)).toFixed(2)} MB).`, "info");
}

/* -------------------------------------------------------------------------- */
/* Hardware-Accelerated WebCodecs + mp4box + mp4-muxer Pipeline               */
/* -------------------------------------------------------------------------- */

async function demuxMp4WithMp4Box(file) {
  const mp4Mod = await import(MP4BOX_CDN);
  const MP4Box = mp4Mod.default || mp4Mod;
  const DataStream = mp4Mod.DataStream || MP4Box.DataStream;

  const buffer = await file.arrayBuffer();
  buffer.fileStart = 0;

  return new Promise((resolve, reject) => {
    const mp4file = MP4Box.createFile();
    let videoTrack = null;
    let audioTrack = null;
    const videoSamples = [];
    const audioSamples = [];

    mp4file.onError = (e) => reject(new Error(`MP4Box demux error: ${e}`));

    mp4file.onReady = (info) => {
      videoTrack = info.videoTracks?.[0] || null;
      audioTrack = info.audioTracks?.[0] || null;

      if (!videoTrack) {
        reject(new Error("No video track found in MP4 container."));
        return;
      }

      mp4file.setExtractionOptions(videoTrack.id, "video", { nbSamples: 1000000 });
      if (audioTrack) {
        mp4file.setExtractionOptions(audioTrack.id, "audio", { nbSamples: 1000000 });
      }
      mp4file.start();
    };

    mp4file.onSamples = (id, user, samples) => {
      if (videoTrack && id === videoTrack.id) {
        videoSamples.push(...samples);
      } else if (audioTrack && id === audioTrack.id) {
        audioSamples.push(...samples);
      }
    };

    mp4file.appendBuffer(buffer);
    mp4file.flush();

    if (!videoTrack || videoSamples.length === 0) {
      reject(new Error("MP4Box could not extract video samples."));
      return;
    }

    let videoDescription = undefined;
    const vTrak = mp4file.getTrackById(videoTrack.id);
    for (const entry of vTrak.mdia.minf.stbl.stsd.entries) {
      const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C;
      if (box && DataStream) {
        const stream = new DataStream(undefined, 0, DataStream.BIG_ENDIAN);
        box.write(stream);
        videoDescription = new Uint8Array(stream.buffer, 8);
        break;
      }
    }

    // Extract AAC AudioSpecificConfig from esds if present
    let audioDescription = undefined;
    if (audioTrack) {
      try {
        const aTrak = mp4file.getTrackById(audioTrack.id);
        for (const entry of aTrak.mdia.minf.stbl.stsd.entries) {
          if (entry.esds?.esd?.descs?.[0]?.descs?.[0]?.data) {
            audioDescription = new Uint8Array(entry.esds.esd.descs[0].descs[0].data);
            break;
          }
        }
      } catch (_) {}
    }

    resolve({
      videoTrack,
      audioTrack,
      videoDescription,
      audioDescription,
      videoSamples,
      audioSamples
    });
  });
}

async function renderWithWebCodecsMp4() {
  if (typeof VideoDecoder === "undefined" || typeof VideoEncoder === "undefined") {
    throw new Error("WebCodecs VideoDecoder/VideoEncoder not available.");
  }

  const demuxed = await demuxMp4WithMp4Box(state.videoFile);
  const { videoTrack, audioTrack, videoDescription, audioDescription, videoSamples, audioSamples } = demuxed;

  const width = videoTrack.video.width || state.videoMeta.width;
  const height = videoTrack.video.height || state.videoMeta.height;
  const decoderConfig = {
    codec: videoTrack.codec,
    codedWidth: width,
    codedHeight: height
  };
  if (videoDescription) decoderConfig.description = videoDescription;

  const decSupport = await VideoDecoder.isConfigSupported(decoderConfig);
  if (!decSupport.supported) {
    throw new Error(`WebCodecs VideoDecoder does not support codec '${videoTrack.codec}'.`);
  }

  const encCodec = width * height > 2073600 ? "avc1.640033" : "avc1.640028";
  const encSupport = await VideoEncoder.isConfigSupported({
    codec: encCodec,
    width,
    height,
    bitrate: 8_000_000,
    framerate: state.videoMeta.fps || 30
  });
  if (!encSupport.supported) {
    throw new Error("WebCodecs H.264 VideoEncoder configuration unsupported.");
  }

  const { Muxer, ArrayBufferTarget } = await import(MP4MUXER_CDN);

  const canMuxAac =
    audioTrack &&
    audioSamples.length > 0 &&
    /^mp4a/i.test(audioTrack.codec || "") &&
    audioTrack.audio;

  const muxerOptions = {
    target: new ArrayBufferTarget(),
    video: {
      codec: "avc",
      width,
      height
    },
    fastStart: "in-memory",
    firstTimestampBehavior: "offset"
  };

  if (canMuxAac) {
    muxerOptions.audio = {
      codec: "aac",
      numberOfChannels: audioTrack.audio.channel_count || 2,
      sampleRate: audioTrack.audio.sample_rate || 44100
    };
  }

  const muxer = new Muxer(muxerOptions);
  el.pipelineModeText.textContent = "Pipeline: WebCodecs (Zero-Drop H.264 MP4)";
  logMsg(
    `WebCodecs MP4 pipeline active (${videoSamples.length} frames, ${width}x${height}${
      canMuxAac ? ", lossless AAC audio" : ""
    }).`,
    "info"
  );

  const totalFrames = videoSamples.length;
  let processedFrames = 0;
  let heldFrames = 0;
  const startMs = performance.now();

  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      muxer.addVideoChunk(chunk, meta);
    },
    error: (err) => {
      logMsg(`VideoEncoder error: ${err.message}`, "error");
    }
  });

  encoder.configure({
    codec: encCodec,
    width,
    height,
    bitrate: 8_000_000,
    framerate: state.videoMeta.fps || 30
  });

  // Serialized frame processing queue to guarantee presentation order + Zero-OOM backpressure
  let frameQueueChain = Promise.resolve();
  let queuedFrames = 0;

  const decoder = new VideoDecoder({
    output: (videoFrame) => {
      queuedFrames += 1;
      frameQueueChain = frameQueueChain
        .then(async () => {
          try {
            if (state.cancelRenderRequested) return;

            const fw = videoFrame.displayWidth || width;
            const fh = videoFrame.displayHeight || height;

            originalFrameCanvas.width = fw;
            originalFrameCanvas.height = fh;
            originalFrameCanvas.getContext("2d").drawImage(videoFrame, 0, 0, fw, fh);

            const frameTimestamp = videoFrame.timestamp;
            const frameDuration = videoFrame.duration || Math.round(1_000_000 / (state.videoMeta.fps || 30));

            // Immediately close decoded VideoFrame before heavy neural work
            videoFrame.close();

            const { held } = await processFrameIntoExportCanvas();
            processedFrames += 1;
            if (held) heldFrames += 1;

            if (processedFrames % 2 === 0 || processedFrames === totalFrames) {
              renderViewportDisplay();
            }

            while (encoder.encodeQueueSize >= 6 && !state.cancelRenderRequested) {
              await new Promise((r) => setTimeout(r, 8));
            }

            const outFrame = new VideoFrame(exportCanvas, {
              timestamp: frameTimestamp,
              duration: frameDuration
            });
            try {
              encoder.encode(outFrame, { keyFrame: processedFrames % 60 === 1 });
            } finally {
              outFrame.close();
            }

            const pct = Math.min(100, (processedFrames / totalFrames) * 100);
            const elapsedSec = Math.max(0.01, (performance.now() - startMs) / 1000);
            const fps = processedFrames / elapsedSec;
            const etaSec = fps > 0 ? (totalFrames - processedFrames) / fps : 0;

            el.renderProgressFill.style.width = `${pct.toFixed(1)}%`;
            el.renderPctLabel.textContent = `${pct.toFixed(1)}%`;
            el.renderStageLabel.textContent = `Swapping frame ${processedFrames} / ${totalFrames}...`;
            el.statFrames.textContent = `${processedFrames} / ${totalFrames}`;
            el.statFps.textContent = fps.toFixed(1);
            el.statEta.textContent = formatShortEta(etaSec);
            el.statHeld.textContent = String(heldFrames);
          } finally {
            try { videoFrame.close(); } catch (_) {}
            queuedFrames -= 1;
          }
        })
        .catch((err) => {
          try { videoFrame.close(); } catch (_) {}
          queuedFrames -= 1;
          logMsg(`Frame pipeline error: ${err.message}`, "error");
        });
    },
    error: (err) => {
      logMsg(`VideoDecoder error: ${err.message}`, "error");
    }
  });

  decoder.configure(decoderConfig);

  const timescale = videoTrack.timescale || 1000;
  for (let i = 0; i < totalFrames; i += 1) {
    if (state.cancelRenderRequested) break;

    while ((decoder.decodeQueueSize >= 5 || queuedFrames >= 4) && !state.cancelRenderRequested) {
      await new Promise((r) => setTimeout(r, 10));
    }

    const s = videoSamples[i];
    const chunk = new EncodedVideoChunk({
      type: s.is_sync ? "key" : "delta",
      timestamp: Math.round((s.cts * 1_000_000) / timescale),
      duration: Math.round((s.duration * 1_000_000) / timescale),
      data: s.data
    });
    decoder.decode(chunk);
  }

  await decoder.flush();
  await frameQueueChain;

  if (state.cancelRenderRequested) {
    decoder.close();
    encoder.close();
    throw new Error("Render cancelled by user.");
  }

  await encoder.flush();
  decoder.close();
  encoder.close();

  if (canMuxAac) {
    const aScale = audioTrack.timescale || 44100;
    for (let i = 0; i < audioSamples.length; i += 1) {
      const s = audioSamples[i];
      const meta =
        i === 0 && audioDescription
          ? { decoderConfig: { codec: audioTrack.codec, numberOfChannels: audioTrack.audio.channel_count || 2, sampleRate: audioTrack.audio.sample_rate || 44100, description: audioDescription } }
          : undefined;
      muxer.addAudioChunkRaw(
        s.data,
        s.is_sync ? "key" : "delta",
        Math.round((s.cts * 1_000_000) / aScale),
        Math.round((s.duration * 1_000_000) / aScale),
        meta
      );
    }
  }

  muxer.finalize();
  return {
    blob: new Blob([muxer.target.buffer], { type: "video/mp4" }),
    ext: "mp4",
    frames: processedFrames,
    held: heldFrames
  };
}

/* -------------------------------------------------------------------------- */
/* Fallback Pipeline: Deterministic Video Seek + MediaRecorder                */
/* -------------------------------------------------------------------------- */

function ensureAudioGraphForFallback() {
  if (state.audioCtx) {
    if (state.audioCtx.state === "suspended") state.audioCtx.resume().catch(() => {});
    return;
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;

  try {
    state.audioCtx = new AudioCtx();
    state.audioSrcNode = state.audioCtx.createMediaElementSource(el.hiddenSourceVideo);
    state.audioDestNode = state.audioCtx.createMediaStreamDestination();
    state.speakerGainNode = state.audioCtx.createGain();
    state.audioSrcNode.connect(state.audioDestNode);
    state.audioSrcNode.connect(state.speakerGainNode);
    state.speakerGainNode.connect(state.audioCtx.destination);
    state.speakerGainNode.gain.setValueAtTime(0, state.audioCtx.currentTime);
  } catch (_) {}
}

async function renderWithMediaRecorderFallback() {
  el.pipelineModeText.textContent = "Pipeline: MediaRecorder Fallback (WebM/MP4)";
  logMsg("Using MediaRecorder fallback pipeline with WebAudio capture...", "info");

  ensureAudioGraphForFallback();
  const video = el.hiddenSourceVideo;
  video.pause();
  video.loop = false;
  await seekVideo(video, 0);

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  originalFrameCanvas.width = vw;
  originalFrameCanvas.height = vh;
  exportCanvas.width = vw;
  exportCanvas.height = vh;

  originalFrameCanvas.getContext("2d").drawImage(video, 0, 0, vw, vh);
  await processFrameIntoExportCanvas();

  const mimeCandidates = [
    { mime: "video/mp4;codecs=avc1,mp4a.40.2", ext: "mp4" },
    { mime: "video/webm;codecs=vp9,opus", ext: "webm" },
    { mime: "video/webm;codecs=vp8,opus", ext: "webm" },
    { mime: "video/webm", ext: "webm" }
  ];
  const chosen = mimeCandidates.find((c) => MediaRecorder.isTypeSupported(c.mime)) || { mime: "", ext: "webm" };

  const tracks = [...exportCanvas.captureStream(state.videoMeta.fps || 30).getVideoTracks()];
  if (state.audioDestNode) {
    tracks.push(...state.audioDestNode.stream.getAudioTracks());
  }

  const recorder = new MediaRecorder(
    new MediaStream(tracks),
    chosen.mime ? { mimeType: chosen.mime, videoBitsPerSecond: 6_000_000 } : { videoBitsPerSecond: 6_000_000 }
  );
  const chunks = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const dur = video.duration || 1;
  const estTotal = Math.max(1, Math.round(dur * (state.videoMeta.fps || 30)));
  let frames = 0;
  let heldCount = 0;
  const startMs = performance.now();

  await new Promise((resolve, reject) => {
    let finished = false;
    const done = (cancelled) => {
      if (finished) return;
      finished = true;
      video.pause();
      if (recorder.state !== "inactive") {
        recorder.onstop = () => (cancelled ? reject(new Error("Render cancelled by user.")) : resolve());
        recorder.stop();
      } else {
        cancelled ? reject(new Error("Render cancelled by user.")) : resolve();
      }
    };

    video.addEventListener("ended", () => done(false), { once: true });

    const step = async () => {
      if (state.cancelRenderRequested) {
        done(true);
        return;
      }
      if (video.ended || finished) return;

      originalFrameCanvas.getContext("2d").drawImage(video, 0, 0, vw, vh);
      const { held } = await processFrameIntoExportCanvas();
      frames += 1;
      if (held) heldCount += 1;
      renderViewportDisplay();

      const pct = Math.min(99.9, (video.currentTime / dur) * 100);
      const elapsedSec = Math.max(0.01, (performance.now() - startMs) / 1000);
      const fps = frames / elapsedSec;
      const etaSec = pct > 0.5 ? elapsedSec / (pct / 100) - elapsedSec : 0;

      el.renderProgressFill.style.width = `${pct.toFixed(1)}%`;
      el.renderPctLabel.textContent = `${pct.toFixed(1)}%`;
      el.renderStageLabel.textContent = `Swapping frame ${frames} / ~${estTotal}...`;
      el.statFrames.textContent = `${frames} / ~${estTotal}`;
      el.statFps.textContent = fps.toFixed(1);
      el.statEta.textContent = formatShortEta(etaSec);
      el.statHeld.textContent = String(heldCount);

      if (typeof video.requestVideoFrameCallback === "function") {
        video.requestVideoFrameCallback(step);
      } else {
        requestAnimationFrame(step);
      }
    };

    recorder.start(250);
    video
      .play()
      .then(() => {
        if (typeof video.requestVideoFrameCallback === "function") {
          video.requestVideoFrameCallback(step);
        } else {
          requestAnimationFrame(step);
        }
      })
      .catch((err) => {
        done(true);
        reject(err);
      });
  });

  return {
    blob: new Blob(chunks, { type: chosen.mime || "video/webm" }),
    ext: chosen.ext,
    frames,
    held: heldCount
  };
}

async function startFullVideoRender() {
  if (!state.detectorReady || !state.modelsReady || !state.sourceIdentityReady || !state.videoLoaded || state.isRendering) {
    return;
  }

  state.isRendering = true;
  state.isPreviewPlaying = false;
  el.playPreviewBtn.textContent = "Play";
  el.hiddenSourceVideo.pause();
  state.cancelRenderRequested = false;
  state.trackHoldMap.clear();
  if (state.outputUrl) {
    URL.revokeObjectURL(state.outputUrl);
    state.outputUrl = null;
  }
  state.outputBlob = null;
  el.outputPreviewWrap.classList.add("hidden");
  updateButtons();

  try {
    let result = null;
    const isMp4Like = /\.(mp4|mov|m4v)$/i.test(state.videoFile?.name || "") || /mp4|quicktime/i.test(state.videoFile?.type || "");

    if (isMp4Like) {
      try {
        result = await renderWithWebCodecsMp4();
      } catch (wcErr) {
        if (state.cancelRenderRequested) throw wcErr;
        logMsg(`WebCodecs MP4 unavailable (${wcErr.message}); switching to MediaRecorder fallback.`, "warning");
        result = await renderWithMediaRecorderFallback();
      }
    } else {
      result = await renderWithMediaRecorderFallback();
    }

    state.outputBlob = result.blob;
    state.outputUrl = URL.createObjectURL(result.blob);
    state.outputExt = result.ext;

    el.renderProgressFill.style.width = "100%";
    el.renderPctLabel.textContent = "100.0%";
    el.renderStageLabel.textContent = `Render complete (${result.frames} frames, ${result.held} held).`;
    el.statEta.textContent = "00:00";

    el.downloadOutputBtn.textContent = `Download ${result.ext.toUpperCase()}`;
    el.outputSizeLabel.textContent = `${(result.blob.size / (1024 * 1024)).toFixed(2)} MB • ${result.ext.toUpperCase()}`;
    el.outputVideoPlayer.src = state.outputUrl;
    el.outputPreviewWrap.classList.remove("hidden");

    logMsg(
      `Render complete! ${result.frames} frames processed, output ${(result.blob.size / (1024 * 1024)).toFixed(
        2
      )} MB (${result.ext.toUpperCase()}).`,
      "success"
    );
  } catch (err) {
    el.renderStageLabel.textContent = state.cancelRenderRequested ? "Render cancelled." : `Render failed: ${err.message}`;
    logMsg(state.cancelRenderRequested ? "Render cancelled by user." : `Render failed: ${err.message}`, state.cancelRenderRequested ? "warning" : "error");
  } finally {
    state.isRendering = false;
    updateButtons();
  }
}

/* -------------------------------------------------------------------------- */
/* Event Wiring                                                               */
/* -------------------------------------------------------------------------- */

function bindDragDrop(elZone, onFiles) {
  ["dragenter", "dragover"].forEach((evt) => {
    elZone.addEventListener(evt, (e) => {
      e.preventDefault();
      elZone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    elZone.addEventListener(evt, (e) => {
      e.preventDefault();
      elZone.classList.remove("drag-over");
    });
  });
  elZone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) onFiles(e.dataTransfer.files);
  });
}

function bindSlider(slider, valEl, fmt, onLiveUpdate) {
  const sync = () => {
    valEl.textContent = fmt(slider.value);
  };
  sync();
  slider.addEventListener("input", () => {
    sync();
    if (onLiveUpdate) onLiveUpdate();
  });
}

function wireEvents() {
  el.loadModelsBtn.addEventListener("click", triggerModelLoad);
  el.clearCacheBtn.addEventListener("click", async () => {
    await callWorker("clear-cache");
    state.modelsReady = false;
    el.arcfaceStatus.className = "mini-status pending";
    el.arcfaceStatus.textContent = "Pending";
    el.inswapperStatus.className = "mini-status pending";
    el.inswapperStatus.textContent = "Pending";
    setPill(el.cacheBadge, el.cacheBadgeText, "idle", "Models: Cleared");
    logMsg("IndexedDB ONNX weight cache cleared.", "info");
    updateButtons();
  });

  el.sourceFaceInput.addEventListener("change", (e) => handleSourcePhotoFiles(e.target.files));
  bindDragDrop(el.sourceDropzone, handleSourcePhotoFiles);

  el.targetVideoInput.addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) handleTargetVideoFile(f);
  });
  bindDragDrop(el.videoDropzone, (files) => handleTargetVideoFile(files[0]));

  el.hiddenSourceVideo.addEventListener("loadedmetadata", async () => {
    const v = el.hiddenSourceVideo;
    state.videoMeta.width = v.videoWidth;
    state.videoMeta.height = v.videoHeight;
    state.videoMeta.duration = v.duration || 0;
    state.videoLoaded = true;

    el.specRes.textContent = `${v.videoWidth}×${v.videoHeight}`;
    el.specDur.textContent = formatShortEta(v.duration);
    el.frameScrubBar.max = String(v.duration || 100);
    el.frameScrubBar.value = "0";
    el.scrubTimeDur.textContent = formatClock(v.duration);
    el.scrubTimeCur.textContent = formatClock(0);

    updateButtons();
    await swapAndDisplayCurrentFrame();
  });

  el.hiddenSourceVideo.addEventListener("timeupdate", () => {
    const v = el.hiddenSourceVideo;
    el.frameScrubBar.value = String(v.currentTime);
    el.scrubTimeCur.textContent = formatClock(v.currentTime);
  });

  el.hiddenSourceVideo.addEventListener("seeked", () => {
    if (!state.isRendering && !state.isPreviewPlaying) {
      swapAndDisplayCurrentFrame();
    }
  });

  el.frameScrubBar.addEventListener("input", () => {
    if (!state.videoLoaded || state.isRendering) return;
    el.hiddenSourceVideo.pause();
    state.isPreviewPlaying = false;
    el.playPreviewBtn.textContent = "Play";
    el.hiddenSourceVideo.currentTime = Number(el.frameScrubBar.value);
  });

  el.playPreviewBtn.addEventListener("click", () => {
    if (!state.videoLoaded || state.isRendering) return;
    const v = el.hiddenSourceVideo;
    if (v.paused || v.ended) {
      state.isPreviewPlaying = true;
      el.playPreviewBtn.textContent = "Pause";
      v.play();
      const tick = async () => {
        if (!state.isPreviewPlaying || v.paused || v.ended || state.isRendering) {
          state.isPreviewPlaying = false;
          el.playPreviewBtn.textContent = "Play";
          return;
        }
        await swapAndDisplayCurrentFrame();
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    } else {
      state.isPreviewPlaying = false;
      v.pause();
      el.playPreviewBtn.textContent = "Play";
    }
  });

  el.refreshFrameBtn.addEventListener("click", swapAndDisplayCurrentFrame);
  el.scanFacesBtn.addEventListener("click", scanVideoFaces);

  el.swapAllChip.addEventListener("click", async () => {
    state.selectedClusterId = -1;
    renderFaceSelectorStrip();
    if (!state.isRendering && state.videoLoaded) {
      await swapAndDisplayCurrentFrame();
    }
  });

  el.viewTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.viewTabBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.view;
      renderViewportDisplay();
    });
  });

  el.splitRange.addEventListener("input", () => {
    state.splitPercent = Number(el.splitRange.value);
    renderViewportDisplay();
  });

  el.clearConsoleBtn.addEventListener("click", () => {
    el.consoleLog.innerHTML = "";
  });

  el.renderVideoBtn.addEventListener("click", startFullVideoRender);
  el.cancelRenderBtn.addEventListener("click", () => {
    state.cancelRenderRequested = true;
    logMsg("Cancellation requested...", "warning");
  });

  el.downloadOutputBtn.addEventListener("click", () => {
    if (!state.outputBlob || !state.outputUrl) return;
    const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const a = document.createElement("a");
    a.href = state.outputUrl;
    a.download = `facefusion-swap-${ts}.${state.outputExt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    logMsg(`Downloaded facefusion-swap-${ts}.${state.outputExt}`, "success");
  });

  const liveRefresh = () => {
    if (!state.isRendering && state.videoLoaded && originalFrameCanvas.width) {
      processFrameIntoExportCanvas().then(renderViewportDisplay);
    }
  };

  bindSlider(el.confidenceSlider, el.confidenceVal, (v) => Number(v).toFixed(2), () => {
    updateDetectorConfidence();
    liveRefresh();
  });
  bindSlider(el.smoothingSlider, el.smoothingVal, (v) => `${v}%`);
  bindSlider(el.maskBlurSlider, el.maskBlurVal, (v) => `${v} px`, liveRefresh);
  bindSlider(el.maskPaddingSlider, el.maskPaddingVal, (v) => `${Number(v) >= 0 ? "+" : ""}${v}%`, liveRefresh);
  bindSlider(el.opacitySlider, el.opacityVal, (v) => `${v}%`, liveRefresh);

  el.colorTransferToggle.addEventListener("change", liveRefresh);
  el.sharpenToggle.addEventListener("change", liveRefresh);
}

wireEvents();
updateButtons();
initWorker();
initKeypointDetector();
