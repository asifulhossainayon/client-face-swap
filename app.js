// Client-Side Full-Video Face Swapper
// MediaPipe FaceLandmarker (478 3D landmarks) + Delaunay Triangulation + 2D Affine Warping + WebAudio/MediaRecorder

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
  },
  {
    name: "unpkg (0.10.21)",
    moduleUrl: "https://unpkg.com/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs",
    wasmUrl: "https://unpkg.com/@mediapipe/tasks-vision@0.10.21/wasm"
  }
];

const MODEL_URLS = [
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
];

// MediaPipe FaceMesh canonical outer jawline + forehead oval (36 indices)
const FACE_OVAL_INDICES = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
];

// Dense interior facial anchors (eyebrows, eyes, nose, mouth, cheeks, forehead)
const INTERIOR_ANCHOR_INDICES = [
  // Eyebrows
  70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
  // Left eye & Right eye
  33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
  // Nose bridge, tip & wings
  168, 6, 197, 195, 5, 4, 1, 98, 327, 129, 358,
  // Outer & inner lips
  61, 39, 0, 269, 291, 405, 17, 181, 78, 13, 308, 14,
  // Forehead & cheeks
  151, 9, 8, 50, 205, 280, 425, 36, 266
];

const MESH_VERTEX_INDICES = Array.from(
  new Set([...FACE_OVAL_INDICES, ...INTERIOR_ANCHOR_INDICES])
);

const MAX_MISSED_FRAMES = 5;

const state = {
  engineReady: false,
  imageLandmarker: null,
  videoLandmarker: null,
  activeDelegate: "GPU",

  videoLoaded: false,
  videoHasAudio: true,
  videoObjectUrl: null,

  faceLoaded: false,
  faceLocked: false,
  targetImageObjectUrl: null,
  targetLandmarksPx: null,
  delaunayTriangles: [], // Array of [meshIdxA, meshIdxB, meshIdxC] referencing MESH_VERTEX_INDICES

  viewMode: "side-by-side",
  splitPercent: 50,
  isProcessing: false,
  cancelRequested: false,
  monotonicVideoTsMs: 1000,

  lastValidLandmarks: null,
  missedFrames: 0,

  exportedBlob: null,
  exportedUrl: null,
  exportedMime: "video/webm",
  exportedExt: "webm",

  // Persistent WebAudio graph for <video>
  audioCtx: null,
  audioSourceNode: null,
  audioDestNode: null,
  speakerGainNode: null
};

// Offscreen processing canvases
const targetFaceCanvas = document.createElement("canvas");
const originalFrameCanvas = document.createElement("canvas");
const exportCanvas = document.createElement("canvas");
const warpCanvas = document.createElement("canvas");
const maskCanvas = document.createElement("canvas");

const el = {
  enginePill: document.getElementById("enginePill"),
  engineStatusText: document.getElementById("engineStatusText"),
  retryEngineBtn: document.getElementById("retryEngineBtn"),

  videoInput: document.getElementById("videoInput"),
  videoDropzone: document.getElementById("videoDropzone"),
  videoEmptyState: document.getElementById("videoEmptyState"),
  sourceVideo: document.getElementById("sourceVideo"),
  videoMetaResolution: document.getElementById("videoMetaResolution"),
  videoMetaDuration: document.getElementById("videoMetaDuration"),
  videoMetaAudio: document.getElementById("videoMetaAudio"),

  faceInput: document.getElementById("faceInput"),
  faceDropzone: document.getElementById("faceDropzone"),
  faceEmptyState: document.getElementById("faceEmptyState"),
  facePreviewCanvas: document.getElementById("facePreviewCanvas"),
  faceLockBadge: document.getElementById("faceLockBadge"),

  colorMatchSlider: document.getElementById("colorMatchSlider"),
  colorMatchValue: document.getElementById("colorMatchValue"),
  featherSlider: document.getElementById("featherSlider"),
  featherValue: document.getElementById("featherValue"),
  opacitySlider: document.getElementById("opacitySlider"),
  opacityValue: document.getElementById("opacityValue"),
  smoothingSlider: document.getElementById("smoothingSlider"),
  smoothingValue: document.getElementById("smoothingValue"),
  showMeshCheckbox: document.getElementById("showMeshCheckbox"),

  diagnosticLog: document.getElementById("diagnosticLog"),
  clearLogBtn: document.getElementById("clearLogBtn"),

  modeBtns: Array.from(document.querySelectorAll(".mode-btn")),
  startSwapBtn: document.getElementById("startSwapBtn"),
  stopSwapBtn: document.getElementById("stopSwapBtn"),
  previewFrameBtn: document.getElementById("previewFrameBtn"),
  muteDuringProcessCheckbox: document.getElementById("muteDuringProcessCheckbox"),
  downloadVideoBtn: document.getElementById("downloadVideoBtn"),

  progressStatusLabel: document.getElementById("progressStatusLabel"),
  progressPercentLabel: document.getElementById("progressPercentLabel"),
  progressFill: document.getElementById("progressFill"),
  fpsStat: document.getElementById("fpsStat"),
  framesStat: document.getElementById("framesStat"),
  heldStat: document.getElementById("heldStat"),
  elapsedStat: document.getElementById("elapsedStat"),
  etaStat: document.getElementById("etaStat"),
  codecStat: document.getElementById("codecStat"),

  viewportEmptyState: document.getElementById("viewportEmptyState"),
  previewCanvas: document.getElementById("previewCanvas"),
  splitOverlay: document.getElementById("splitOverlay"),
  splitRange: document.getElementById("splitRange"),

  exportResultPanel: document.getElementById("exportResultPanel"),
  exportFileInfo: document.getElementById("exportFileInfo"),
  exportedVideoPlayer: document.getElementById("exportedVideoPlayer")
};

/* -------------------------------------------------------------------------- */
/* Diagnostic Logging & UI State                                              */
/* -------------------------------------------------------------------------- */

function logDiag(message, level = "info") {
  const row = document.createElement("div");
  row.className = `log-line ${level}`;

  const time = document.createElement("span");
  time.className = "log-time";
  const now = new Date();
  time.textContent = now.toTimeString().slice(0, 8);

  const msg = document.createElement("span");
  msg.className = "log-msg";
  msg.textContent = message;

  row.append(time, msg);
  el.diagnosticLog.appendChild(row);
  el.diagnosticLog.scrollTop = el.diagnosticLog.scrollHeight;
}

function setEngineStatus(kind, text) {
  el.enginePill.className = `engine-pill ${kind}`;
  el.engineStatusText.textContent = text;
  el.retryEngineBtn.classList.toggle("hidden", kind !== "error");
}

function updateActionButtons() {
  const ready = state.engineReady && state.videoLoaded && state.faceLocked;
  el.startSwapBtn.disabled = !ready || state.isProcessing;
  el.previewFrameBtn.disabled = !ready || state.isProcessing;
  el.stopSwapBtn.classList.toggle("hidden", !state.isProcessing);
  el.startSwapBtn.classList.toggle("hidden", state.isProcessing);
  el.downloadVideoBtn.disabled = !state.exportedBlob || state.isProcessing;

  if (!state.isProcessing) {
    if (!state.engineReady) {
      el.progressStatusLabel.textContent = "Initializing MediaPipe 478-landmark detector...";
    } else if (!state.videoLoaded && !state.faceLocked) {
      el.progressStatusLabel.textContent = "Upload a source video and target replacement face photo.";
    } else if (!state.videoLoaded) {
      el.progressStatusLabel.textContent = "Target face locked. Now upload a source video.";
    } else if (!state.faceLocked) {
      el.progressStatusLabel.textContent = "Video loaded. Upload a clear frontal target face photo.";
    } else if (!state.exportedBlob) {
      el.progressStatusLabel.textContent = 'Ready! Click "Preview Current Frame" or "Start Full Video Swap".';
    }
  }
}

function formatDuration(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/* -------------------------------------------------------------------------- */
/* MediaPipe FaceLandmarker Initialization (with CDN & Delegate Fallback)     */
/* -------------------------------------------------------------------------- */

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function createLandmarkerWithFallback(FilesetResolver, FaceLandmarker, vision, runningMode) {
  const delegates = ["GPU", "CPU"];
  let lastError = null;

  for (const modelUrl of MODEL_URLS) {
    for (const delegate of delegates) {
      try {
        const landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: modelUrl,
            delegate
          },
          runningMode,
          numFaces: 1,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
          outputFaceBlendshapes: false,
          outputFacialTransformationMatrixes: false
        });
        state.activeDelegate = delegate;
        return landmarker;
      } catch (err) {
        lastError = err;
        logDiag(
          `FaceLandmarker (${runningMode}, ${delegate}) failed on ${modelUrl.split("/").slice(-2).join("/")}: ${err.message}`,
          "warning"
        );
      }
    }
  }

  throw lastError || new Error(`Unable to initialize FaceLandmarker (${runningMode}).`);
}

async function initMediaPipeEngine() {
  setEngineStatus("loading", "Loading MediaPipe Vision...");
  state.engineReady = false;
  updateActionButtons();

  let lastError = null;

  for (let i = 0; i < MEDIAPIPE_CDNS.length; i += 1) {
    const cdn = MEDIAPIPE_CDNS[i];
    try {
      logDiag(`Attempting MediaPipe import from ${cdn.name}...`, "info");
      setEngineStatus("loading", `Loading MediaPipe (${i + 1}/${MEDIAPIPE_CDNS.length})...`);

      const visionPkg = await import(cdn.moduleUrl);
      const { FilesetResolver, FaceLandmarker } = visionPkg;
      if (!FilesetResolver || !FaceLandmarker) {
        throw new Error("vision_bundle.mjs missing FilesetResolver or FaceLandmarker.");
      }

      const vision = await FilesetResolver.forVisionTasks(cdn.wasmUrl);
      logDiag(`WASM runtime resolved from ${cdn.name}. Loading 478-landmark models...`, "info");

      if (state.imageLandmarker) {
        try { state.imageLandmarker.close(); } catch (_) {}
      }
      if (state.videoLandmarker) {
        try { state.videoLandmarker.close(); } catch (_) {}
      }

      state.imageLandmarker = await createLandmarkerWithFallback(
        FilesetResolver,
        FaceLandmarker,
        vision,
        "IMAGE"
      );
      state.videoLandmarker = await createLandmarkerWithFallback(
        FilesetResolver,
        FaceLandmarker,
        vision,
        "VIDEO"
      );

      state.engineReady = true;
      setEngineStatus("ready", `MediaPipe Ready (${state.activeDelegate})`);
      logDiag(`MediaPipe FaceLandmarker ready (${state.activeDelegate} delegate, 478 landmarks).`, "success");
      updateActionButtons();

      // Re-detect target face if user already uploaded a photo before engine finished
      if (state.faceLoaded && !state.faceLocked) {
        detectTargetFaceLandmarks();
      }
      return;
    } catch (err) {
      lastError = err;
      logDiag(`CDN ${cdn.name} failed: ${err.message}`, "warning");
      await delay(500);
    }
  }

  setEngineStatus("error", "MediaPipe Load Failed");
  logDiag(`All MediaPipe CDNs failed: ${lastError ? lastError.message : "Unknown error"}`, "error");
  updateActionButtons();
}

/* -------------------------------------------------------------------------- */
/* Bowyer-Watson Delaunay Triangulation & Geometry Helpers                    */
/* -------------------------------------------------------------------------- */

function isPointInPolygon(px, py, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;

    const intersect =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function circumcircleContains(p1, p2, p3, p) {
  const ax = p1.x - p.x;
  const ay = p1.y - p.y;
  const bx = p2.x - p.x;
  const by = p2.y - p.y;
  const cx = p3.x - p.x;
  const cy = p3.y - p.y;

  const orient =
    (p2.x - p1.x) * (p3.y - p1.y) - (p2.y - p1.y) * (p3.x - p1.x);

  const det =
    (ax * ax + ay * ay) * (bx * cy - cx * by) -
    (bx * bx + by * by) * (ax * cy - cx * ay) +
    (cx * cx + cy * cy) * (ax * by - bx * ay);

  return orient > 0 ? det > 0 : det < 0;
}

function computeDelaunayTriangles(points, ovalPolygon) {
  if (points.length < 3) return [];

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  const dx = maxX - minX;
  const dy = maxY - minY;
  const deltaMax = Math.max(dx, dy, 10);
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;

  const st0 = { x: midX - 20 * deltaMax, y: midY - deltaMax, _super: true };
  const st1 = { x: midX, y: midY + 20 * deltaMax, _super: true };
  const st2 = { x: midX + 20 * deltaMax, y: midY - deltaMax, _super: true };

  const allPts = [...points, st0, st1, st2];
  const superIdx0 = points.length;
  const superIdx1 = points.length + 1;
  const superIdx2 = points.length + 2;

  let triangles = [[superIdx0, superIdx1, superIdx2]];

  for (let i = 0; i < points.length; i += 1) {
    const pt = allPts[i];
    const badTriangles = [];

    for (let t = 0; t < triangles.length; t += 1) {
      const [a, b, c] = triangles[t];
      if (circumcircleContains(allPts[a], allPts[b], allPts[c], pt)) {
        badTriangles.push(triangles[t]);
      }
    }

    const edgeCount = new Map();
    const addEdge = (u, v) => {
      const key = u < v ? `${u}_${v}` : `${v}_${u}`;
      const existing = edgeCount.get(key);
      if (existing) {
        existing.count += 1;
      } else {
        edgeCount.set(key, { u, v, count: 1 });
      }
    };

    for (const tri of badTriangles) {
      addEdge(tri[0], tri[1]);
      addEdge(tri[1], tri[2]);
      addEdge(tri[2], tri[0]);
    }

    const badSet = new Set(badTriangles);
    triangles = triangles.filter((t) => !badSet.has(t));

    for (const edge of edgeCount.values()) {
      if (edge.count === 1) {
        triangles.push([edge.u, edge.v, i]);
      }
    }
  }

  // Remove super-triangle vertices and prune any triangle outside the facial oval
  const validTriangles = [];
  for (const [a, b, c] of triangles) {
    if (a >= superIdx0 || b >= superIdx0 || c >= superIdx0) continue;
    const pa = points[a];
    const pb = points[b];
    const pc = points[c];

    const cx = (pa.x + pb.x + pc.x) / 3;
    const cy = (pa.y + pb.y + pc.y) / 3;
    if (isPointInPolygon(cx, cy, ovalPolygon)) {
      validTriangles.push([a, b, c]);
    }
  }

  return validTriangles;
}

function normalizedToPixelPoints(landmarks, width, height) {
  return landmarks.map((lm) => ({
    x: lm.x * width,
    y: lm.y * height,
    z: lm.z || 0
  }));
}

/* -------------------------------------------------------------------------- */
/* Target Face Photo Upload & 478-Landmark Locking                            */
/* -------------------------------------------------------------------------- */

function renderTargetFacePreview() {
  if (!state.faceLoaded) return;
  const canvas = el.facePreviewCanvas;
  canvas.width = targetFaceCanvas.width;
  canvas.height = targetFaceCanvas.height;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(targetFaceCanvas, 0, 0);

  if (state.faceLocked && state.targetLandmarksPx && el.showMeshCheckbox.checked) {
    ctx.save();
    // Draw Delaunay mesh wireframe
    ctx.strokeStyle = "rgba(34, 211, 238, 0.38)";
    ctx.lineWidth = Math.max(1, canvas.width / 420);

    const meshPts = MESH_VERTEX_INDICES.map((idx) => state.targetLandmarksPx[idx]);
    ctx.beginPath();
    for (const [a, b, c] of state.delaunayTriangles) {
      const pa = meshPts[a];
      const pb = meshPts[b];
      const pc = meshPts[c];
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.lineTo(pc.x, pc.y);
      ctx.closePath();
    }
    ctx.stroke();

    // Draw 478 landmark dots
    ctx.fillStyle = "rgba(16, 185, 129, 0.85)";
    const dotRadius = Math.max(1.2, canvas.width / 320);
    for (const pt of state.targetLandmarksPx) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, dotRadius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  el.faceEmptyState.classList.add("hidden");
  canvas.classList.remove("hidden");
}

function detectTargetFaceLandmarks() {
  if (!state.faceLoaded) return;
  if (!state.engineReady || !state.imageLandmarker) {
    logDiag("Target photo loaded; waiting for MediaPipe ImageLandmarker...", "info");
    return;
  }

  try {
    const result = state.imageLandmarker.detect(targetFaceCanvas);
    if (!result.faceLandmarks || result.faceLandmarks.length === 0) {
      state.faceLocked = false;
      state.targetLandmarksPx = null;
      state.delaunayTriangles = [];
      el.faceLockBadge.className = "lock-badge failed";
      el.faceLockBadge.textContent = "No Face Found";
      logDiag("No face detected in target photo. Use a clear, front-facing portrait.", "warning");
      renderTargetFacePreview();
      updateActionButtons();
      return;
    }

    const rawLandmarks = result.faceLandmarks[0];
    const pxPts = normalizedToPixelPoints(
      rawLandmarks,
      targetFaceCanvas.width,
      targetFaceCanvas.height
    );

    const meshPoints = MESH_VERTEX_INDICES.map((idx) => pxPts[idx]);
    const ovalPolygon = FACE_OVAL_INDICES.map((idx) => pxPts[idx]);
    const triangles = computeDelaunayTriangles(meshPoints, ovalPolygon);

    if (triangles.length < 10) {
      throw new Error("Delaunay triangulation produced insufficient facial triangles.");
    }

    state.targetLandmarksPx = pxPts;
    state.delaunayTriangles = triangles;
    state.faceLocked = true;

    el.faceLockBadge.className = "lock-badge locked";
    el.faceLockBadge.textContent = "Face Locked ✓";
    logDiag(
      `Target face locked (${rawLandmarks.length} landmarks, ${triangles.length} Delaunay triangles).`,
      "success"
    );

    renderTargetFacePreview();
    updateActionButtons();
  } catch (err) {
    state.faceLocked = false;
    el.faceLockBadge.className = "lock-badge failed";
    el.faceLockBadge.textContent = "Detection Error";
    logDiag(`Target face detection error: ${err.message}`, "error");
    updateActionButtons();
  }
}

function handleFacePhotoUpload(file) {
  if (!file || !file.type.startsWith("image/")) {
    logDiag("Invalid file type for target face. Please select JPG, PNG, or WebP.", "warning");
    return;
  }

  if (state.targetImageObjectUrl) {
    URL.revokeObjectURL(state.targetImageObjectUrl);
  }
  state.targetImageObjectUrl = URL.createObjectURL(file);

  const img = new Image();
  img.onload = () => {
    const maxDim = 1024;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    targetFaceCanvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    targetFaceCanvas.height = Math.max(1, Math.round(img.naturalHeight * scale));

    const ctx = targetFaceCanvas.getContext("2d");
    ctx.clearRect(0, 0, targetFaceCanvas.width, targetFaceCanvas.height);
    ctx.drawImage(img, 0, 0, targetFaceCanvas.width, targetFaceCanvas.height);

    state.faceLoaded = true;
    state.faceLocked = false;
    logDiag(
      `Target photo "${file.name}" loaded (${targetFaceCanvas.width}x${targetFaceCanvas.height}).`,
      "info"
    );
    renderTargetFacePreview();
    detectTargetFaceLandmarks();
  };
  img.onerror = () => {
    logDiag("Failed to decode target face image.", "error");
  };
  img.src = state.targetImageObjectUrl;
}

/* -------------------------------------------------------------------------- */
/* Source Video Loading & Audio Stream Setup                                  */
/* -------------------------------------------------------------------------- */

function handleVideoUpload(file) {
  if (!file || !file.type.startsWith("video/")) {
    logDiag("Invalid video file. Please upload MP4, WebM, or MOV.", "warning");
    return;
  }

  if (state.isProcessing) {
    stopVideoProcessing(true);
  }

  if (state.videoObjectUrl) {
    URL.revokeObjectURL(state.videoObjectUrl);
  }
  state.videoObjectUrl = URL.createObjectURL(file);

  el.sourceVideo.src = state.videoObjectUrl;
  el.sourceVideo.load();
  el.videoEmptyState.classList.add("hidden");
  el.sourceVideo.classList.remove("hidden");

  state.videoLoaded = true;
  state.lastValidLandmarks = null;
  state.missedFrames = 0;

  logDiag(`Source video "${file.name}" selected (${(file.size / (1024 * 1024)).toFixed(2)} MB).`, "info");
  updateActionButtons();
}

function ensureAudioGraph() {
  if (state.audioCtx) {
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume().catch(() => {});
    }
    return;
  }

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    logDiag("WebAudio API unavailable; exporting video track without audio muxing.", "warning");
    return;
  }

  try {
    state.audioCtx = new AudioCtx();
    state.audioSourceNode = state.audioCtx.createMediaElementSource(el.sourceVideo);
    state.audioDestNode = state.audioCtx.createMediaStreamDestination();
    state.speakerGainNode = state.audioCtx.createGain();

    state.audioSourceNode.connect(state.audioDestNode);
    state.audioSourceNode.connect(state.speakerGainNode);
    state.speakerGainNode.connect(state.audioCtx.destination);
    syncSpeakerMute();
  } catch (err) {
    logDiag(`AudioContext setup warning: ${err.message}`, "warning");
  }
}

function syncSpeakerMute() {
  if (!state.speakerGainNode || !state.audioCtx) return;
  const shouldMute = state.isProcessing && el.muteDuringProcessCheckbox.checked;
  state.speakerGainNode.gain.setValueAtTime(shouldMute ? 0 : 1, state.audioCtx.currentTime);
}

/* -------------------------------------------------------------------------- */
/* 2D Affine Triangle Warping + Color Match + Feathered Blending              */
/* -------------------------------------------------------------------------- */

function computeOvalBoundingBox(ovalPts, frameW, frameH, pad = 8) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const p of ovalPts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }

  const x = Math.max(0, Math.floor(minX - pad));
  const y = Math.max(0, Math.floor(minY - pad));
  const right = Math.min(frameW, Math.ceil(maxX + pad));
  const bottom = Math.min(frameH, Math.ceil(maxY + pad));

  return {
    x,
    y,
    w: Math.max(1, right - x),
    h: Math.max(1, bottom - y)
  };
}

function expandTriangleVertices(p0, p1, p2, expandPx = 0.65) {
  const cx = (p0.x + p1.x + p2.x) / 3;
  const cy = (p0.y + p1.y + p2.y) / 3;

  const push = (p) => {
    const vx = p.x - cx;
    const vy = p.y - cy;
    const len = Math.hypot(vx, vy) || 1;
    return {
      x: p.x + (vx / len) * expandPx,
      y: p.y + (vy / len) * expandPx
    };
  };

  return [push(p0), push(p1), push(p2)];
}

function drawTexturedAffineTriangle(ctx, srcImg, s0, s1, s2, d0, d1, d2) {
  const denom = s0.x * (s1.y - s2.y) + s1.x * (s2.y - s0.y) + s2.x * (s0.y - s1.y);
  if (Math.abs(denom) < 1e-3) return;

  const a = (d0.x * (s1.y - s2.y) + d1.x * (s2.y - s0.y) + d2.x * (s0.y - s1.y)) / denom;
  const c = (d0.x * (s2.x - s1.x) + d1.x * (s0.x - s2.x) + d2.x * (s1.x - s0.x)) / denom;
  const e =
    (d0.x * (s1.x * s2.y - s2.x * s1.y) +
      d1.x * (s2.x * s0.y - s0.x * s2.y) +
      d2.x * (s0.x * s1.y - s1.x * s0.y)) /
    denom;

  const b = (d0.y * (s1.y - s2.y) + d1.y * (s2.y - s0.y) + d2.y * (s0.y - s1.y)) / denom;
  const d = (d0.y * (s2.x - s1.x) + d1.y * (s0.x - s2.x) + d2.y * (s1.x - s0.x)) / denom;
  const f =
    (d0.y * (s1.x * s2.y - s2.x * s1.y) +
      d1.y * (s2.x * s0.y - s0.x * s2.y) +
      d2.y * (s0.x * s1.y - s1.x * s0.y)) /
    denom;

  const [e0, e1, e2] = expandTriangleVertices(d0, d1, d2, 0.65);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(e0.x, e0.y);
  ctx.lineTo(e1.x, e1.y);
  ctx.lineTo(e2.x, e2.y);
  ctx.closePath();
  ctx.clip();

  ctx.setTransform(a, b, c, d, e, f);
  ctx.drawImage(srcImg, 0, 0);
  ctx.restore();
}

function warpAndBlendFaceOntoExport(frameLandmarksNorm) {
  const frameW = originalFrameCanvas.width;
  const frameH = originalFrameCanvas.height;

  exportCanvas.width = frameW;
  exportCanvas.height = frameH;
  const exportCtx = exportCanvas.getContext("2d");
  exportCtx.drawImage(originalFrameCanvas, 0, 0);

  if (!frameLandmarksNorm || !state.faceLocked || !state.targetLandmarksPx) {
    return;
  }

  const dstAllPts = normalizedToPixelPoints(frameLandmarksNorm, frameW, frameH);
  const dstOval = FACE_OVAL_INDICES.map((idx) => dstAllPts[idx]);
  const box = computeOvalBoundingBox(dstOval, frameW, frameH, 10);

  if (box.w < 12 || box.h < 12) return;

  // 1. Warp every Delaunay triangle into ROI warpCanvas (box.w x box.h)
  warpCanvas.width = box.w;
  warpCanvas.height = box.h;
  const warpCtx = warpCanvas.getContext("2d", { willReadFrequently: true });
  warpCtx.clearRect(0, 0, box.w, box.h);

  const srcMeshPts = MESH_VERTEX_INDICES.map((idx) => state.targetLandmarksPx[idx]);
  const dstMeshPtsRoi = MESH_VERTEX_INDICES.map((idx) => ({
    x: dstAllPts[idx].x - box.x,
    y: dstAllPts[idx].y - box.y
  }));

  for (const [ia, ib, ic] of state.delaunayTriangles) {
    drawTexturedAffineTriangle(
      warpCtx,
      targetFaceCanvas,
      srcMeshPts[ia],
      srcMeshPts[ib],
      srcMeshPts[ic],
      dstMeshPtsRoi[ia],
      dstMeshPtsRoi[ib],
      dstMeshPtsRoi[ic]
    );
  }

  // 2. Build feathered facial oval mask inside maskCanvas
  const featherPx = Number(el.featherSlider.value);
  const opacity = Number(el.opacitySlider.value) / 100;
  const colorMatchStrength = Number(el.colorMatchSlider.value) / 100;

  maskCanvas.width = box.w;
  maskCanvas.height = box.h;
  const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
  maskCtx.clearRect(0, 0, box.w, box.h);

  // Compute oval centroid in ROI space and inset slightly so outer edges fade inside jawline
  let ocx = 0;
  let ocy = 0;
  for (const p of dstOval) {
    ocx += p.x - box.x;
    ocy += p.y - box.y;
  }
  ocx /= dstOval.length;
  ocy /= dstOval.length;

  const insetScale = 0.91;
  maskCtx.save();
  if ("filter" in maskCtx) {
    maskCtx.filter = `blur(${featherPx}px)`;
  }
  maskCtx.fillStyle = "#ffffff";
  maskCtx.beginPath();
  dstOval.forEach((p, idx) => {
    const rx = ocx + (p.x - box.x - ocx) * insetScale;
    const ry = ocy + (p.y - box.y - ocy) * insetScale;
    if (idx === 0) maskCtx.moveTo(rx, ry);
    else maskCtx.lineTo(rx, ry);
  });
  maskCtx.closePath();
  maskCtx.fill();
  maskCtx.restore();

  // 3. Color / Luminance matching + feathered alpha composite in ROI pixel buffer
  const origCtx = originalFrameCanvas.getContext("2d", { willReadFrequently: true });
  const origRoi = origCtx.getImageData(box.x, box.y, box.w, box.h);
  const warpRoi = warpCtx.getImageData(0, 0, box.w, box.h);
  const maskRoi = maskCtx.getImageData(0, 0, box.w, box.h);

  const origData = origRoi.data;
  const warpData = warpRoi.data;
  const maskData = maskRoi.data;

  // Estimate mean RGB on the inner core of the face (mask alpha > 180)
  let sumOr = 0, sumOg = 0, sumOb = 0;
  let sumWr = 0, sumWg = 0, sumWb = 0;
  let sampleCount = 0;

  const totalPixels = box.w * box.h;
  for (let i = 0; i < totalPixels; i += 3) {
    const p = i * 4;
    if (maskData[p + 3] > 180 && warpData[p + 3] > 200) {
      sumOr += origData[p];
      sumOg += origData[p + 1];
      sumOb += origData[p + 2];
      sumWr += warpData[p];
      sumWg += warpData[p + 1];
      sumWb += warpData[p + 2];
      sampleCount += 1;
    }
  }

  let gainR = 1;
  let gainG = 1;
  let gainB = 1;
  if (sampleCount > 20 && colorMatchStrength > 0.01) {
    const meanOr = sumOr / sampleCount;
    const meanOg = sumOg / sampleCount;
    const meanOb = sumOb / sampleCount;
    const meanWr = Math.max(12, sumWr / sampleCount);
    const meanWg = Math.max(12, sumWg / sampleCount);
    const meanWb = Math.max(12, sumWb / sampleCount);

    const rawGainR = Math.min(1.65, Math.max(0.55, meanOr / meanWr));
    const rawGainG = Math.min(1.65, Math.max(0.55, meanOg / meanWg));
    const rawGainB = Math.min(1.65, Math.max(0.55, meanOb / meanWb));

    gainR = 1 + (rawGainR - 1) * colorMatchStrength;
    gainG = 1 + (rawGainG - 1) * colorMatchStrength;
    gainB = 1 + (rawGainB - 1) * colorMatchStrength;
  }

  // Blend color-matched warped face onto original ROI using feathered mask
  for (let i = 0; i < totalPixels; i += 1) {
    const p = i * 4;
    const warpAlpha = warpData[p + 3] / 255;
    if (warpAlpha <= 0.01) continue;

    const maskAlpha = maskData[p + 3] / 255;
    const alpha = maskAlpha * warpAlpha * opacity;
    if (alpha <= 0.004) continue;

    const wr = Math.min(255, warpData[p] * gainR);
    const wg = Math.min(255, warpData[p + 1] * gainG);
    const wb = Math.min(255, warpData[p + 2] * gainB);

    const inv = 1 - alpha;
    origData[p] = Math.round(wr * alpha + origData[p] * inv);
    origData[p + 1] = Math.round(wg * alpha + origData[p + 1] * inv);
    origData[p + 2] = Math.round(wb * alpha + origData[p + 2] * inv);
    origData[p + 3] = 255;
  }

  exportCtx.putImageData(origRoi, box.x, box.y);
}

/* -------------------------------------------------------------------------- */
/* Live Viewport Rendering (Side-by-Side / Split / Swapped Only)              */
/* -------------------------------------------------------------------------- */

function renderPreviewViewport() {
  if (!originalFrameCanvas.width || !exportCanvas.width) return;

  const w = exportCanvas.width;
  const h = exportCanvas.height;
  const preview = el.previewCanvas;
  const ctx = preview.getContext("2d");

  el.viewportEmptyState.classList.add("hidden");
  preview.classList.remove("hidden");
  el.splitOverlay.classList.toggle("hidden", state.viewMode !== "split");

  if (state.viewMode === "side-by-side") {
    preview.width = w * 2;
    preview.height = h;
    ctx.drawImage(originalFrameCanvas, 0, 0);
    ctx.drawImage(exportCanvas, w, 0);

    // Subtle divider & labels
    ctx.fillStyle = "rgba(6, 182, 212, 0.8)";
    ctx.fillRect(w - 1, 0, 2, h);

    const badgeH = Math.max(24, Math.round(h * 0.055));
    const fontSize = Math.max(12, Math.round(badgeH * 0.55));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;

    ctx.fillStyle = "rgba(6, 9, 17, 0.72)";
    ctx.fillRect(12, 12, 102, badgeH);
    ctx.fillRect(w + 12, 12, 102, badgeH);

    ctx.fillStyle = "#94a3b8";
    ctx.fillText("ORIGINAL", 22, 12 + badgeH * 0.68);
    ctx.fillStyle = "#67e8f9";
    ctx.fillText("SWAPPED", w + 22, 12 + badgeH * 0.68);
  } else if (state.viewMode === "split") {
    preview.width = w;
    preview.height = h;
    ctx.drawImage(exportCanvas, 0, 0);

    const splitX = Math.round((state.splitPercent / 100) * w);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, h);
    ctx.clip();
    ctx.drawImage(originalFrameCanvas, 0, 0);
    ctx.restore();

    ctx.fillStyle = "#22d3ee";
    ctx.fillRect(splitX - 1.5, 0, 3, h);
  } else {
    preview.width = w;
    preview.height = h;
    ctx.drawImage(exportCanvas, 0, 0);
  }
}

/* -------------------------------------------------------------------------- */
/* Landmark Stabilization & Frame-by-Frame Tracking                           */
/* -------------------------------------------------------------------------- */

function smoothLandmarks(prev, next, smoothFactor) {
  if (!prev || smoothFactor <= 0.01) return next;
  const keep = smoothFactor;
  const update = 1 - keep;
  return next.map((pt, i) => ({
    x: prev[i].x * keep + pt.x * update,
    y: prev[i].y * keep + pt.y * update,
    z: (prev[i].z || 0) * keep + (pt.z || 0) * update
  }));
}

function detectAndProcessCurrentVideoFrame() {
  const vw = el.sourceVideo.videoWidth;
  const vh = el.sourceVideo.videoHeight;
  if (!vw || !vh) return { held: false };

  originalFrameCanvas.width = vw;
  originalFrameCanvas.height = vh;
  const origCtx = originalFrameCanvas.getContext("2d", { willReadFrequently: true });
  origCtx.drawImage(el.sourceVideo, 0, 0, vw, vh);

  // Strictly monotonic timestamp required by MediaPipe detectForVideo
  state.monotonicVideoTsMs += 33;

  let activeLandmarks = null;
  let held = false;

  try {
    const res = state.videoLandmarker.detectForVideo(
      originalFrameCanvas,
      state.monotonicVideoTsMs
    );

    if (res.faceLandmarks && res.faceLandmarks.length > 0) {
      const detected = res.faceLandmarks[0];
      const smoothFactor = Number(el.smoothingSlider.value) / 100;
      activeLandmarks = smoothLandmarks(state.lastValidLandmarks, detected, smoothFactor);
      state.lastValidLandmarks = activeLandmarks;
      state.missedFrames = 0;
    } else {
      state.missedFrames += 1;
      if (state.missedFrames <= MAX_MISSED_FRAMES && state.lastValidLandmarks) {
        activeLandmarks = state.lastValidLandmarks;
        held = true;
      } else {
        state.lastValidLandmarks = null;
      }
    }
  } catch (err) {
    state.missedFrames += 1;
    if (state.missedFrames <= MAX_MISSED_FRAMES && state.lastValidLandmarks) {
      activeLandmarks = state.lastValidLandmarks;
      held = true;
    }
    logDiag(`Frame landmark inference warning: ${err.message}`, "warning");
  }

  warpAndBlendFaceOntoExport(activeLandmarks);
  renderPreviewViewport();
  return { held };
}

function previewSingleFrame() {
  if (!state.engineReady || !state.videoLoaded || !state.faceLocked) return;
  el.sourceVideo.pause();
  detectAndProcessCurrentVideoFrame();
  logDiag(`Previewed frame at ${el.sourceVideo.currentTime.toFixed(2)}s.`, "info");
}

/* -------------------------------------------------------------------------- */
/* Full Video Processing, Audio Muxing & MediaRecorder Export                 */
/* -------------------------------------------------------------------------- */

function selectBestRecorderMime() {
  const candidates = [
    { mime: "video/webm;codecs=vp9,opus", ext: "webm" },
    { mime: "video/webm;codecs=vp8,opus", ext: "webm" },
    { mime: "video/webm;codecs=vp9", ext: "webm" },
    { mime: "video/webm;codecs=vp8", ext: "webm" },
    { mime: "video/webm", ext: "webm" },
    { mime: "video/mp4;codecs=avc1,mp4a.40.2", ext: "mp4" },
    { mime: "video/mp4", ext: "mp4" }
  ];

  if (typeof MediaRecorder === "undefined") {
    throw new Error("MediaRecorder API is not supported in this browser.");
  }

  for (const cand of candidates) {
    if (MediaRecorder.isTypeSupported(cand.mime)) {
      return cand;
    }
  }
  return { mime: "", ext: "webm" };
}

function seekVideoToStart() {
  return new Promise((resolve) => {
    if (Math.abs(el.sourceVideo.currentTime) < 0.02) {
      resolve();
      return;
    }
    const onSeeked = () => {
      el.sourceVideo.removeEventListener("seeked", onSeeked);
      resolve();
    };
    el.sourceVideo.addEventListener("seeked", onSeeked);
    el.sourceVideo.currentTime = 0;
  });
}

let activeRecorder = null;
let activeCancelHandler = null;

function stopVideoProcessing(cancelled = true) {
  state.cancelRequested = cancelled;
  if (activeCancelHandler) {
    activeCancelHandler(cancelled);
  }
}

async function startFullVideoSwap() {
  if (!state.engineReady || !state.videoLoaded || !state.faceLocked || state.isProcessing) {
    return;
  }

  state.isProcessing = true;
  state.cancelRequested = false;
  state.lastValidLandmarks = null;
  state.missedFrames = 0;

  if (state.exportedUrl) {
    URL.revokeObjectURL(state.exportedUrl);
    state.exportedUrl = null;
  }
  state.exportedBlob = null;
  el.exportResultPanel.classList.add("hidden");

  updateActionButtons();
  ensureAudioGraph();
  syncSpeakerMute();

  try {
    el.sourceVideo.pause();
    el.sourceVideo.loop = false;
    await seekVideoToStart();

    const vw = el.sourceVideo.videoWidth;
    const vh = el.sourceVideo.videoHeight;
    if (!vw || !vh) {
      throw new Error("Source video dimensions unavailable.");
    }

    // Initialize exportCanvas dimensions BEFORE calling captureStream()
    originalFrameCanvas.width = vw;
    originalFrameCanvas.height = vh;
    exportCanvas.width = vw;
    exportCanvas.height = vh;

    // Render frame 0 immediately so stream has valid initial pixels
    detectAndProcessCurrentVideoFrame();

    const { mime, ext } = selectBestRecorderMime();
    state.exportedMime = mime || "video/webm";
    state.exportedExt = ext;
    el.codecStat.textContent = mime ? mime.split(";")[0] : "webm";

    const canvasStream = exportCanvas.captureStream(30);
    const tracks = [...canvasStream.getVideoTracks()];

    if (state.audioDestNode) {
      const audioTracks = state.audioDestNode.stream.getAudioTracks();
      if (audioTracks.length > 0) {
        tracks.push(...audioTracks);
        logDiag("Audio track attached via WebAudio MediaStreamDestination.", "info");
      }
    }

    const combinedStream = new MediaStream(tracks);
    const recorderOpts = {
      videoBitsPerSecond: 6_000_000
    };
    if (mime) recorderOpts.mimeType = mime;

    const recorder = new MediaRecorder(combinedStream, recorderOpts);
    activeRecorder = recorder;
    const recordedChunks = [];

    recorder.ondataavailable = (evt) => {
      if (evt.data && evt.data.size > 0) {
        recordedChunks.push(evt.data);
      }
    };

    const duration = el.sourceVideo.duration || 1;
    const startWallMs = performance.now();
    let framesProcessed = 0;
    let heldCount = 0;
    let frameHandle = null;
    const usesRvfc = typeof el.sourceVideo.requestVideoFrameCallback === "function";

    logDiag(
      `Starting full-video swap (${vw}x${vh}, ${duration.toFixed(1)}s) via ${
        usesRvfc ? "requestVideoFrameCallback" : "requestAnimationFrame"
      }...`,
      "info"
    );

    const finishPromise = new Promise((resolve, reject) => {
      let finalized = false;

      const cleanupAndFinalize = (cancelled) => {
        if (finalized) return;
        finalized = true;

        if (frameHandle !== null) {
          if (usesRvfc && typeof el.sourceVideo.cancelVideoFrameCallback === "function") {
            el.sourceVideo.cancelVideoFrameCallback(frameHandle);
          } else {
            cancelAnimationFrame(frameHandle);
          }
          frameHandle = null;
        }

        el.sourceVideo.pause();
        el.sourceVideo.removeEventListener("ended", onVideoEnded);

        if (recorder.state !== "inactive") {
          recorder.onstop = () => {
            if (cancelled) {
              reject(new Error("Processing cancelled by user."));
            } else {
              resolve();
            }
          };
          recorder.stop();
        } else if (cancelled) {
          reject(new Error("Processing cancelled by user."));
        } else {
          resolve();
        }
      };

      activeCancelHandler = cleanupAndFinalize;

      const onVideoEnded = () => {
        el.progressFill.style.width = "100%";
        el.progressPercentLabel.textContent = "100.0%";
        cleanupAndFinalize(false);
      };

      el.sourceVideo.addEventListener("ended", onVideoEnded);

      const processLoopTick = () => {
        if (state.cancelRequested || finalized) return;
        if (el.sourceVideo.ended) {
          onVideoEnded();
          return;
        }

        const { held } = detectAndProcessCurrentVideoFrame();
        framesProcessed += 1;
        if (held) heldCount += 1;

        const curTime = el.sourceVideo.currentTime;
        const pct = Math.min(99.9, (curTime / duration) * 100);
        const elapsedSec = Math.max(0.001, (performance.now() - startWallMs) / 1000);
        const fps = framesProcessed / elapsedSec;
        const remainingSec = pct > 0.5 ? (elapsedSec / (pct / 100)) - elapsedSec : 0;

        el.progressFill.style.width = `${pct.toFixed(1)}%`;
        el.progressPercentLabel.textContent = `${pct.toFixed(1)}%`;
        el.progressStatusLabel.textContent = `Processing video frame-by-frame (${formatDuration(
          curTime
        )} / ${formatDuration(duration)})...`;
        el.fpsStat.textContent = fps.toFixed(1);
        el.framesStat.textContent = String(framesProcessed);
        el.heldStat.textContent = String(heldCount);
        el.elapsedStat.textContent = formatDuration(elapsedSec);
        el.etaStat.textContent = remainingSec > 0 ? formatDuration(remainingSec) : "00:00";

        if (usesRvfc) {
          frameHandle = el.sourceVideo.requestVideoFrameCallback(processLoopTick);
        } else {
          frameHandle = requestAnimationFrame(processLoopTick);
        }
      };

      recorder.start(250);
      el.sourceVideo
        .play()
        .then(() => {
          if (usesRvfc) {
            frameHandle = el.sourceVideo.requestVideoFrameCallback(processLoopTick);
          } else {
            frameHandle = requestAnimationFrame(processLoopTick);
          }
        })
        .catch((playErr) => {
          cleanupAndFinalize(true);
          reject(playErr);
        });
    });

    await finishPromise;

    const finalBlob = new Blob(recordedChunks, { type: state.exportedMime });
    state.exportedBlob = finalBlob;
    state.exportedUrl = URL.createObjectURL(finalBlob);

    el.exportedVideoPlayer.src = state.exportedUrl;
    el.exportFileInfo.textContent = `${(finalBlob.size / (1024 * 1024)).toFixed(2)} MB • ${state.exportedExt.toUpperCase()}`;
    el.exportResultPanel.classList.remove("hidden");
    el.progressStatusLabel.textContent = `Complete! Processed ${framesProcessed} frames (${heldCount} blur-held).`;
    el.etaStat.textContent = "00:00";

    logDiag(
      `Export complete: ${framesProcessed} frames (${heldCount} held), ${(finalBlob.size / (1024 * 1024)).toFixed(
        2
      )} MB ${state.exportedExt.toUpperCase()}.`,
      "success"
    );
  } catch (err) {
    if (state.cancelRequested) {
      el.progressStatusLabel.textContent = "Processing stopped by user.";
      logDiag("Video processing cancelled.", "warning");
    } else {
      el.progressStatusLabel.textContent = `Processing error: ${err.message}`;
      logDiag(`Full-video swap failed: ${err.message}`, "error");
    }
  } finally {
    activeRecorder = null;
    activeCancelHandler = null;
    state.isProcessing = false;
    syncSpeakerMute();
    updateActionButtons();
  }
}

function downloadExportedVideo() {
  if (!state.exportedBlob || !state.exportedUrl) return;
  const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const filename = `face-swap-video-${ts}.${state.exportedExt}`;

  const link = document.createElement("a");
  link.href = state.exportedUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();

  logDiag(`Downloaded ${filename}`, "success");
}

/* -------------------------------------------------------------------------- */
/* Event Wiring                                                               */
/* -------------------------------------------------------------------------- */

function bindDragDrop(zone, onFile) {
  ["dragenter", "dragover"].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
    });
  });

  zone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

function bindSlider(inputEl, labelEl, formatter) {
  const sync = () => {
    labelEl.textContent = formatter(inputEl.value);
  };
  sync();
  inputEl.addEventListener("input", () => {
    sync();
    if (!state.isProcessing && state.engineReady && state.videoLoaded && state.faceLocked && originalFrameCanvas.width) {
      detectAndProcessCurrentVideoFrame();
    }
  });
}

function wireEvents() {
  el.retryEngineBtn.addEventListener("click", initMediaPipeEngine);

  el.videoInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleVideoUpload(file);
  });
  bindDragDrop(el.videoDropzone, handleVideoUpload);

  el.sourceVideo.addEventListener("loadedmetadata", () => {
    const vw = el.sourceVideo.videoWidth;
    const vh = el.sourceVideo.videoHeight;
    const dur = el.sourceVideo.duration;
    el.videoMetaResolution.textContent = `Res: ${vw}x${vh}`;
    el.videoMetaDuration.textContent = `Duration: ${formatDuration(dur)}`;
    el.videoMetaAudio.textContent = "Audio: Ready";
    logDiag(`Video metadata: ${vw}x${vh}, duration ${formatDuration(dur)}.`, "info");
    updateActionButtons();
  });

  el.sourceVideo.addEventListener("error", () => {
    logDiag("Browser could not decode the uploaded video codec. Try H.264 MP4 or WebM.", "error");
  });

  el.faceInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFacePhotoUpload(file);
  });
  bindDragDrop(el.faceDropzone, handleFacePhotoUpload);

  el.showMeshCheckbox.addEventListener("change", renderTargetFacePreview);
  el.muteDuringProcessCheckbox.addEventListener("change", syncSpeakerMute);

  el.clearLogBtn.addEventListener("click", () => {
    el.diagnosticLog.innerHTML = "";
  });

  el.modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      el.modeBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.mode;
      renderPreviewViewport();
    });
  });

  el.splitRange.addEventListener("input", () => {
    state.splitPercent = Number(el.splitRange.value);
    renderPreviewViewport();
  });

  el.previewFrameBtn.addEventListener("click", previewSingleFrame);
  el.startSwapBtn.addEventListener("click", startFullVideoSwap);
  el.stopSwapBtn.addEventListener("click", () => stopVideoProcessing(true));
  el.downloadVideoBtn.addEventListener("click", downloadExportedVideo);

  bindSlider(el.colorMatchSlider, el.colorMatchValue, (v) => `${v}%`);
  bindSlider(el.featherSlider, el.featherValue, (v) => `${v} px`);
  bindSlider(el.opacitySlider, el.opacityValue, (v) => `${v}%`);
  bindSlider(el.smoothingSlider, el.smoothingValue, (v) => `${v}%`);
}

wireEvents();
updateActionButtons();
initMediaPipeEngine();
