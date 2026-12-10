(() => {
  "use strict";

  const OPENCV_CDN_URLS = [
    "https://docs.opencv.org/4.10.0/opencv.js",
    "https://docs.opencv.org/4.8.0/opencv.js",
    "https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.9.0-release.5/dist/opencv.js"
  ];

  const HAAR_CASCADE_URLS = [
    "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml",
    "https://cdn.jsdelivr.net/gh/opencv/opencv@4.x/data/haarcascades/haarcascade_frontalface_default.xml",
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
  ];

  const CASCADE_FILENAME = "haarcascade_frontalface_default.xml";

  const DETECTION_PASSES = [
    { label: "Pass 1 (Standard)", equalize: false, scaleFactor: 1.1, minNeighbors: 5, minRatio: 0.06 },
    { label: "Pass 2 (Equalized)", equalize: true, scaleFactor: 1.08, minNeighbors: 4, minRatio: 0.05 },
    { label: "Pass 3 (Sensitive)", equalize: true, scaleFactor: 1.05, minNeighbors: 3, minRatio: 0.04 },
    { label: "Pass 4 (High-Sensitivity)", equalize: true, scaleFactor: 1.03, minNeighbors: 2, minRatio: 0.03 }
  ];

  const state = {
    cvReady: false,
    cascadeLoaded: false,
    faceCascade: null,
    videoLoaded: false,
    frameCaptured: false,
    videoFaces: [],
    selectedVideoFaceIdx: -1,
    sourcePhotoLoaded: false,
    sourceFaces: [],
    selectedSourceFaceIdx: -1,
    swapCompleted: false,
    isComparing: false,
    videoObjectUrl: null,
    sourceImageObjectUrl: null
  };

  // Offscreen canvases for clean image data without UI boxes
  const capturedFrameCanvas = document.createElement("canvas");
  const sourcePhotoCanvas = document.createElement("canvas");
  const swappedResultCanvas = document.createElement("canvas");

  // DOM Elements
  const el = {
    engineBadge: document.getElementById("engineBadge"),
    engineStatusText: document.getElementById("engineStatusText"),
    retryInitBtn: document.getElementById("retryInitBtn"),
    statusBanner: document.getElementById("statusBanner"),
    statusMessage: document.getElementById("statusMessage"),
    resetAllBtn: document.getElementById("resetAllBtn"),
    stepItems: Array.from(document.querySelectorAll(".step-item")),

    videoInput: document.getElementById("videoInput"),
    videoDropzone: document.getElementById("videoDropzone"),
    videoEmptyState: document.getElementById("videoEmptyState"),
    sourceVideo: document.getElementById("sourceVideo"),
    videoControls: document.getElementById("videoControls"),
    currentTimeLabel: document.getElementById("currentTimeLabel"),
    durationLabel: document.getElementById("durationLabel"),
    videoSeekBar: document.getElementById("videoSeekBar"),
    playPauseBtn: document.getElementById("playPauseBtn"),
    stepBackBtn: document.getElementById("stepBackBtn"),
    stepFwdBtn: document.getElementById("stepFwdBtn"),
    muteBtn: document.getElementById("muteBtn"),
    playbackRateSelect: document.getElementById("playbackRateSelect"),
    pauseDetectBtn: document.getElementById("pauseDetectBtn"),
    videoFacesBar: document.getElementById("videoFacesBar"),
    videoFaceChips: document.getElementById("videoFaceChips"),

    faceInput: document.getElementById("faceInput"),
    faceDropzone: document.getElementById("faceDropzone"),
    faceEmptyState: document.getElementById("faceEmptyState"),
    facePreviewCanvas: document.getElementById("facePreviewCanvas"),
    redetectFaceBtn: document.getElementById("redetectFaceBtn"),
    swapBtn: document.getElementById("swapBtn"),

    featherRange: document.getElementById("featherRange"),
    featherVal: document.getElementById("featherVal"),
    colorMatchRange: document.getElementById("colorMatchRange"),
    colorMatchVal: document.getElementById("colorMatchVal"),
    opacityRange: document.getElementById("opacityRange"),
    opacityVal: document.getElementById("opacityVal"),
    scaleRange: document.getElementById("scaleRange"),
    scaleVal: document.getElementById("scaleVal"),
    offsetXRange: document.getElementById("offsetXRange"),
    offsetXVal: document.getElementById("offsetXVal"),
    offsetYRange: document.getElementById("offsetYRange"),
    offsetYVal: document.getElementById("offsetYVal"),

    canvasEmptyState: document.getElementById("canvasEmptyState"),
    canvasStack: document.getElementById("canvasStack"),
    outputCanvas: document.getElementById("outputCanvas"),
    overlayCanvas: document.getElementById("overlayCanvas"),
    toggleBoxCheckbox: document.getElementById("toggleBoxCheckbox"),
    compareBtn: document.getElementById("compareBtn"),
    downloadBtn: document.getElementById("downloadBtn"),

    frameInfoText: document.getElementById("frameInfoText"),
    videoFaceInfoText: document.getElementById("videoFaceInfoText"),
    sourceFaceInfoText: document.getElementById("sourceFaceInfoText")
  };

  /* -------------------------------------------------------------------------- */
  /* UI & Progress Helpers                                                      */
  /* -------------------------------------------------------------------------- */

  function setStatus(message, type = "info") {
    el.statusBanner.className = `status-banner ${type}`;
    el.statusMessage.textContent = message;
  }

  function setEngineBadge(status, text) {
    el.engineBadge.className = `status-pill status-${status}`;
    el.engineStatusText.textContent = text;
    el.retryInitBtn.classList.toggle("hidden", status !== "error");
  }

  function updateStepper() {
    let activeStep = 1;
    if (state.videoLoaded && !state.frameCaptured) {
      activeStep = 2;
    } else if (state.frameCaptured && (!state.sourcePhotoLoaded || state.sourceFaces.length === 0)) {
      activeStep = 3;
    } else if (state.frameCaptured && state.videoFaces.length > 0 && state.sourceFaces.length > 0) {
      activeStep = 4;
    }

    el.stepItems.forEach((item) => {
      const stepNum = Number(item.dataset.step);
      item.classList.remove("active", "completed");

      if (stepNum === 1 && state.videoLoaded) {
        item.classList.add("completed");
      } else if (stepNum === 2 && state.frameCaptured) {
        item.classList.add("completed");
      } else if (
        stepNum === 3 &&
        state.frameCaptured &&
        state.videoFaces.length > 0 &&
        state.sourceFaces.length > 0
      ) {
        item.classList.add("completed");
      } else if (stepNum === 4 && state.swapCompleted) {
        item.classList.add("completed");
      } else if (stepNum === activeStep) {
        item.classList.add("active");
      }
    });

    const canDetectFrame = state.cvReady && state.cascadeLoaded && state.videoLoaded;
    el.pauseDetectBtn.disabled = !canDetectFrame;

    const canSwap =
      state.cvReady &&
      state.frameCaptured &&
      state.selectedVideoFaceIdx >= 0 &&
      state.sourcePhotoLoaded &&
      state.selectedSourceFaceIdx >= 0;
    el.swapBtn.disabled = !canSwap;
    el.redetectFaceBtn.disabled = !(state.cvReady && state.cascadeLoaded && state.sourcePhotoLoaded);
    el.compareBtn.disabled = !state.swapCompleted;
    el.downloadBtn.disabled = !state.swapCompleted;
    el.resetAllBtn.classList.toggle("hidden", !(state.videoLoaded || state.sourcePhotoLoaded));
  }

  function formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return "00:00.0";
    const mins = Math.floor(seconds / 60);
    const secs = (seconds % 60).toFixed(1).padStart(4, "0");
    return `${String(mins).padStart(2, "0")}:${secs}`;
  }

  function updateTelemetry() {
    if (state.frameCaptured) {
      el.frameInfoText.textContent = `Frame: ${capturedFrameCanvas.width}x${capturedFrameCanvas.height}px`;
    } else {
      el.frameInfoText.textContent = "Frame: —";
    }

    const vFace = state.videoFaces[state.selectedVideoFaceIdx];
    el.videoFaceInfoText.textContent = vFace
      ? `Target Face: (${vFace.x}, ${vFace.y}) ${vFace.width}x${vFace.height}px`
      : "Target Face: —";

    const sFace = state.sourceFaces[state.selectedSourceFaceIdx];
    el.sourceFaceInfoText.textContent = sFace
      ? `Replacement Face: (${sFace.x}, ${sFace.y}) ${sFace.width}x${sFace.height}px`
      : "Replacement Face: —";
  }

  /* -------------------------------------------------------------------------- */
  /* Resilient OpenCV.js & Haar Cascade Initialization                          */
  /* -------------------------------------------------------------------------- */

  function delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function loadOpenCvScript(url, timeoutMs = 20000) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector('script[data-opencv-loader="true"]');
      if (existing) {
        existing.remove();
      }

      let settled = false;
      let pollId = null;

      const finish = (err) => {
        if (settled) return;
        settled = true;
        if (pollId) clearInterval(pollId);
        clearTimeout(timerId);
        if (err) reject(err);
        else resolve();
      };

      const timerId = setTimeout(() => {
        finish(new Error(`Timed out loading OpenCV.js from ${url}`));
      }, timeoutMs);

      window.Module = {
        onRuntimeInitialized() {
          if (window.cv && typeof window.cv.Mat === "function") {
            finish();
          }
        }
      };

      const script = document.createElement("script");
      script.src = url;
      script.async = true;
      script.dataset.opencvLoader = "true";

      script.onerror = () => {
        finish(new Error(`Network error loading OpenCV.js from ${url}`));
      };

      script.onload = () => {
        pollId = setInterval(async () => {
          try {
            if (!window.cv) return;
            if (typeof window.cv.then === "function") {
              const resolved = await window.cv;
              window.cv = resolved;
            }
            if (typeof window.cv.Mat === "function") {
              finish();
            }
          } catch (err) {
            finish(err);
          }
        }, 120);
      };

      document.head.appendChild(script);
    });
  }

  async function initOpenCvWithRetries() {
    for (let i = 0; i < OPENCV_CDN_URLS.length; i += 1) {
      const url = OPENCV_CDN_URLS[i];
      try {
        setEngineBadge("loading", `Loading OpenCV.js (${i + 1}/${OPENCV_CDN_URLS.length})...`);
        await loadOpenCvScript(url);
        if (window.cv && typeof window.cv.Mat === "function") {
          state.cvReady = true;
          return;
        }
      } catch (err) {
        console.warn(`OpenCV load attempt ${i + 1} failed:`, err);
        await delay(500);
      }
    }
    throw new Error("All OpenCV.js CDN endpoints failed to load.");
  }

  async function loadHaarCascadeWithRetries() {
    let lastErr = null;

    for (let i = 0; i < HAAR_CASCADE_URLS.length; i += 1) {
      const url = HAAR_CASCADE_URLS[i];
      for (let attempt = 1; attempt <= 2; attempt += 1) {
        try {
          setEngineBadge("loading", `Loading Haar Cascade XML (${i + 1}/${HAAR_CASCADE_URLS.length})...`);
          const response = await fetch(url, { cache: "force-cache" });
          if (!response.ok) {
            throw new Error(`HTTP ${response.status} fetching Haar Cascade XML`);
          }

          const buffer = await response.arrayBuffer();
          const data = new Uint8Array(buffer);
          if (data.byteLength < 10000) {
            throw new Error("Downloaded Haar Cascade XML appears truncated or invalid.");
          }

          try {
            cv.FS_unlink(`/${CASCADE_FILENAME}`);
          } catch (_) {
            // File did not exist yet in virtual FS
          }

          cv.FS_createDataFile("/", CASCADE_FILENAME, data, true, false, false);

          if (state.faceCascade) {
            try {
              state.faceCascade.delete();
            } catch (_) {}
          }

          const classifier = new cv.CascadeClassifier();
          const loaded = classifier.load(CASCADE_FILENAME);
          if (!loaded) {
            classifier.delete();
            throw new Error("cv.CascadeClassifier.load() returned false.");
          }

          state.faceCascade = classifier;
          state.cascadeLoaded = true;
          return;
        } catch (err) {
          lastErr = err;
          console.warn(`Haar Cascade attempt (${url}, try ${attempt}) failed:`, err);
          await delay(400);
        }
      }
    }

    throw lastErr || new Error("Failed to load Haar Cascade XML into OpenCV virtual FS.");
  }

  async function bootstrapEngine() {
    try {
      setStatus("Initializing OpenCV.js WebAssembly runtime and Haar Cascade detector...", "info");
      if (!state.cvReady) {
        await initOpenCvWithRetries();
      }
      if (!state.cascadeLoaded) {
        await loadHaarCascadeWithRetries();
      }

      setEngineBadge("ready", "OpenCV.js Ready");
      setStatus("Engine ready. Step 1: Upload a video file to begin.", "success");
      updateStepper();
    } catch (err) {
      console.error("Engine bootstrap failed:", err);
      setEngineBadge("error", "Engine Load Failed");
      setStatus(
        `OpenCV initialization error: ${err.message}. Check your connection and click "Retry Engine".`,
        "error"
      );
      updateStepper();
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Resilient Multi-Pass Haar Cascade Face Detection                           */
  /* -------------------------------------------------------------------------- */

  function detectFacesOnCanvas(sourceCanvas) {
    if (!state.cvReady || !state.cascadeLoaded || !state.faceCascade) {
      throw new Error("OpenCV engine or Haar Cascade model is not ready yet.");
    }
    if (!sourceCanvas.width || !sourceCanvas.height) {
      throw new Error("Source canvas has empty dimensions.");
    }

    // Downscale large images for fast, consistent Haar detection, then map coordinates back
    const maxDetectWidth = 720;
    const scale = sourceCanvas.width > maxDetectWidth ? maxDetectWidth / sourceCanvas.width : 1;
    const detectWidth = Math.max(64, Math.round(sourceCanvas.width * scale));
    const detectHeight = Math.max(64, Math.round(sourceCanvas.height * scale));

    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = detectWidth;
    tempCanvas.height = detectHeight;
    const tempCtx = tempCanvas.getContext("2d");
    tempCtx.drawImage(sourceCanvas, 0, 0, detectWidth, detectHeight);

    let srcMat = null;
    let grayMat = null;
    let eqMat = null;
    let faceVec = null;

    try {
      srcMat = cv.imread(tempCanvas);
      grayMat = new cv.Mat();
      eqMat = new cv.Mat();
      cv.cvtColor(srcMat, grayMat, cv.COLOR_RGBA2GRAY);
      cv.equalizeHist(grayMat, eqMat);

      for (const pass of DETECTION_PASSES) {
        faceVec = new cv.RectVector();
        const inputGray = pass.equalize ? eqMat : grayMat;
        const minSide = Math.max(18, Math.round(Math.min(detectWidth, detectHeight) * pass.minRatio));
        const minSize = new cv.Size(minSide, minSide);
        const maxSize = new cv.Size(0, 0);

        state.faceCascade.detectMultiScale(
          inputGray,
          faceVec,
          pass.scaleFactor,
          pass.minNeighbors,
          0,
          minSize,
          maxSize
        );

        const count = faceVec.size();
        if (count > 0) {
          const faces = [];
          for (let i = 0; i < count; i += 1) {
            const rect = faceVec.get(i);
            faces.push({
              x: Math.round(rect.x / scale),
              y: Math.round(rect.y / scale),
              width: Math.round(rect.width / scale),
              height: Math.round(rect.height / scale),
              passLabel: pass.label
            });
          }
          faceVec.delete();
          faceVec = null;

          // Sort largest face first
          faces.sort((a, b) => b.width * b.height - a.width * a.height);
          return faces;
        }

        faceVec.delete();
        faceVec = null;
      }

      return [];
    } finally {
      if (faceVec) faceVec.delete();
      if (eqMat) eqMat.delete();
      if (grayMat) grayMat.delete();
      if (srcMat) srcMat.delete();
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Canvas Rendering & Bounding Box Overlays                                   */
  /* -------------------------------------------------------------------------- */

  function drawOverlayBoxes() {
    if (!state.frameCaptured) return;
    const overlay = el.overlayCanvas;
    overlay.width = capturedFrameCanvas.width;
    overlay.height = capturedFrameCanvas.height;

    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (!el.toggleBoxCheckbox.checked || state.isComparing) return;

    state.videoFaces.forEach((face, idx) => {
      const isSelected = idx === state.selectedVideoFaceIdx;
      const strokeColor = isSelected ? "#22d3ee" : "rgba(148, 163, 184, 0.7)";
      const lineWidth = Math.max(2, Math.round(overlay.width / 320));

      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineWidth;
      ctx.setLineDash(isSelected ? [] : [8, 6]);
      ctx.strokeRect(face.x, face.y, face.width, face.height);

      // Draw corner accents for selected face
      if (isSelected) {
        const corner = Math.max(12, Math.round(Math.min(face.width, face.height) * 0.16));
        ctx.strokeStyle = "#6366f1";
        ctx.lineWidth = lineWidth + 1.5;
        ctx.beginPath();
        // Top-left
        ctx.moveTo(face.x, face.y + corner);
        ctx.lineTo(face.x, face.y);
        ctx.lineTo(face.x + corner, face.y);
        // Top-right
        ctx.moveTo(face.x + face.width - corner, face.y);
        ctx.lineTo(face.x + face.width, face.y);
        ctx.lineTo(face.x + face.width, face.y + corner);
        // Bottom-right
        ctx.moveTo(face.x + face.width, face.y + face.height - corner);
        ctx.lineTo(face.x + face.width, face.y + face.height);
        ctx.lineTo(face.x + face.width - corner, face.y + face.height);
        // Bottom-left
        ctx.moveTo(face.x + corner, face.y + face.height);
        ctx.lineTo(face.x, face.y + face.height);
        ctx.lineTo(face.x, face.y + face.height - corner);
        ctx.stroke();
      }

      // Badge label
      const label = isSelected ? `Target Face #${idx + 1}` : `Face #${idx + 1}`;
      const fontSize = Math.max(13, Math.round(overlay.width / 60));
      ctx.font = `600 ${fontSize}px Inter, sans-serif`;
      const textWidth = ctx.measureText(label).width;
      const padX = 8;
      const boxH = fontSize + 10;
      const labelY = Math.max(0, face.y - boxH - 4);

      ctx.fillStyle = isSelected ? "rgba(15, 23, 42, 0.88)" : "rgba(15, 23, 42, 0.72)";
      ctx.fillRect(face.x, labelY, textWidth + padX * 2, boxH);
      ctx.fillStyle = isSelected ? "#67e8f9" : "#cbd5e1";
      ctx.fillText(label, face.x + padX, labelY + fontSize + 1);
      ctx.restore();
    });
  }

  function renderOutputCanvas(fromCanvas) {
    el.outputCanvas.width = fromCanvas.width;
    el.outputCanvas.height = fromCanvas.height;
    const ctx = el.outputCanvas.getContext("2d");
    ctx.clearRect(0, 0, el.outputCanvas.width, el.outputCanvas.height);
    ctx.drawImage(fromCanvas, 0, 0);

    el.canvasEmptyState.classList.add("hidden");
    el.canvasStack.classList.remove("hidden");
    drawOverlayBoxes();
  }

  function renderSourcePreview() {
    if (!state.sourcePhotoLoaded) return;
    const preview = el.facePreviewCanvas;
    preview.width = sourcePhotoCanvas.width;
    preview.height = sourcePhotoCanvas.height;

    const ctx = preview.getContext("2d");
    ctx.clearRect(0, 0, preview.width, preview.height);
    ctx.drawImage(sourcePhotoCanvas, 0, 0);

    const face = state.sourceFaces[state.selectedSourceFaceIdx];
    if (face) {
      const lw = Math.max(2, Math.round(preview.width / 220));
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = lw;
      ctx.strokeRect(face.x, face.y, face.width, face.height);
    }

    el.faceEmptyState.classList.add("hidden");
    preview.classList.remove("hidden");
  }

  function renderVideoFaceChips() {
    el.videoFaceChips.innerHTML = "";
    if (state.videoFaces.length <= 1) {
      el.videoFacesBar.classList.add("hidden");
      return;
    }

    el.videoFacesBar.classList.remove("hidden");
    state.videoFaces.forEach((face, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `face-chip ${idx === state.selectedVideoFaceIdx ? "active" : ""}`;
      btn.textContent = `Face #${idx + 1} (${face.width}x${face.height})`;
      btn.addEventListener("click", () => {
        state.selectedVideoFaceIdx = idx;
        renderVideoFaceChips();
        drawOverlayBoxes();
        updateTelemetry();
        if (state.swapCompleted) {
          runFaceSwap();
        }
      });
      el.videoFaceChips.appendChild(btn);
    });
  }

  /* -------------------------------------------------------------------------- */
  /* Video Loading & Custom HTML5 Controls                                      */
  /* -------------------------------------------------------------------------- */

  function handleVideoFile(file) {
    if (!file || !file.type.startsWith("video/")) {
      setStatus("Please select a valid video file (MP4, WebM, MOV).", "warning");
      return;
    }

    try {
      if (state.videoObjectUrl) {
        URL.revokeObjectURL(state.videoObjectUrl);
      }

      state.videoObjectUrl = URL.createObjectURL(file);
      el.sourceVideo.src = state.videoObjectUrl;
      el.sourceVideo.load();

      el.videoEmptyState.classList.add("hidden");
      el.sourceVideo.classList.remove("hidden");
      el.videoControls.classList.remove("disabled-controls");

      state.videoLoaded = true;
      state.frameCaptured = false;
      state.videoFaces = [];
      state.selectedVideoFaceIdx = -1;
      state.swapCompleted = false;

      el.canvasEmptyState.classList.remove("hidden");
      el.canvasStack.classList.add("hidden");
      el.videoFacesBar.classList.add("hidden");

      setStatus(
        `Loaded "${file.name}". Step 2: Play or scrub to a clear face frame, then click "Pause & Detect Face".`,
        "info"
      );
      updateStepper();
      updateTelemetry();
    } catch (err) {
      console.error("Error loading video:", err);
      setStatus(`Failed to load video: ${err.message}`, "error");
    }
  }

  function enableVideoControls(enabled) {
    el.videoSeekBar.disabled = !enabled;
    el.playPauseBtn.disabled = !enabled;
    el.stepBackBtn.disabled = !enabled;
    el.stepFwdBtn.disabled = !enabled;
    el.muteBtn.disabled = !enabled;
    el.playbackRateSelect.disabled = !enabled;
  }

  function togglePlayPause() {
    if (!state.videoLoaded) return;
    if (el.sourceVideo.paused || el.sourceVideo.ended) {
      el.sourceVideo.play().catch((err) => {
        setStatus(`Playback error: ${err.message}`, "warning");
      });
    } else {
      el.sourceVideo.pause();
    }
  }

  function captureAndDetectVideoFrame() {
    if (!state.videoLoaded) {
      setStatus("Upload a video first before capturing a frame.", "warning");
      return;
    }
    if (!state.cvReady || !state.cascadeLoaded) {
      setStatus("OpenCV.js is still initializing. Please wait a moment.", "warning");
      return;
    }

    try {
      el.sourceVideo.pause();
      const vw = el.sourceVideo.videoWidth;
      const vh = el.sourceVideo.videoHeight;
      if (!vw || !vh) {
        throw new Error("Video dimensions are not available yet. Wait for metadata to load.");
      }

      capturedFrameCanvas.width = vw;
      capturedFrameCanvas.height = vh;
      const ctx = capturedFrameCanvas.getContext("2d");
      ctx.drawImage(el.sourceVideo, 0, 0, vw, vh);

      state.frameCaptured = true;
      state.swapCompleted = false;
      state.videoFaces = [];
      state.selectedVideoFaceIdx = -1;

      setStatus("Running multi-pass OpenCV Haar Cascade face detection on captured frame...", "info");
      const faces = detectFacesOnCanvas(capturedFrameCanvas);
      state.videoFaces = faces;
      state.selectedVideoFaceIdx = faces.length > 0 ? 0 : -1;

      renderOutputCanvas(capturedFrameCanvas);
      renderVideoFaceChips();
      updateTelemetry();
      updateStepper();

      if (faces.length > 0) {
        setStatus(
          `Detected ${faces.length} face${faces.length > 1 ? "s" : ""} (${faces[0].passLabel}). Step 3: Upload a replacement face photo.`,
          "success"
        );
      } else {
        setStatus(
          "No face detected on this frame after 4 sensitivity passes. Try scrubbing to a clearer frontal face frame and click 'Pause & Detect Face' again.",
          "warning"
        );
      }
    } catch (err) {
      console.error("Frame capture/detection failed:", err);
      setStatus(`Face detection error: ${err.message}`, "error");
      updateStepper();
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Target Replacement Face Photo Upload & Detection                           */
  /* -------------------------------------------------------------------------- */

  function detectFaceInSourcePhoto() {
    if (!state.sourcePhotoLoaded) return;
    if (!state.cvReady || !state.cascadeLoaded) {
      setStatus("Photo loaded. Waiting for OpenCV.js to finish loading before detecting face...", "info");
      return;
    }

    try {
      const faces = detectFacesOnCanvas(sourcePhotoCanvas);
      state.sourceFaces = faces;
      state.selectedSourceFaceIdx = faces.length > 0 ? 0 : -1;

      renderSourcePreview();
      updateTelemetry();
      updateStepper();

      if (faces.length > 0) {
        setStatus(
          `Replacement face detected (${faces[0].passLabel}). ${
            state.selectedVideoFaceIdx >= 0
              ? 'Click "Swap Face onto Frame" to blend!'
              : "Now capture a face from your video."
          }`,
          "success"
        );
      } else {
        setStatus(
          "Could not detect a face in the uploaded photo after 4 passes. Try a clearer, well-lit frontal portrait.",
          "warning"
        );
      }
    } catch (err) {
      console.error("Source photo face detection error:", err);
      setStatus(`Photo detection failed: ${err.message}`, "error");
    }
  }

  function handleFacePhotoFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      setStatus("Please select a valid image file (JPG, PNG, WebP).", "warning");
      return;
    }

    try {
      if (state.sourceImageObjectUrl) {
        URL.revokeObjectURL(state.sourceImageObjectUrl);
      }
      state.sourceImageObjectUrl = URL.createObjectURL(file);

      const img = new Image();
      img.onload = () => {
        try {
          // Cap working source photo size to 1600px max dimension for snappy processing
          const maxDim = 1600;
          const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
          const w = Math.max(1, Math.round(img.naturalWidth * scale));
          const h = Math.max(1, Math.round(img.naturalHeight * scale));

          sourcePhotoCanvas.width = w;
          sourcePhotoCanvas.height = h;
          const ctx = sourcePhotoCanvas.getContext("2d");
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);

          state.sourcePhotoLoaded = true;
          state.sourceFaces = [];
          state.selectedSourceFaceIdx = -1;
          state.swapCompleted = false;

          renderSourcePreview();
          detectFaceInSourcePhoto();
        } catch (err) {
          setStatus(`Error processing uploaded photo: ${err.message}`, "error");
        }
      };
      img.onerror = () => {
        setStatus("Failed to decode the selected image file.", "error");
      };
      img.src = state.sourceImageObjectUrl;
    } catch (err) {
      setStatus(`Failed to load replacement photo: ${err.message}`, "error");
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Client-Side OpenCV.js Face Alignment, Color Transfer & Feather Blending    */
  /* -------------------------------------------------------------------------- */

  function computeChannelStats(labMat, maskMat) {
    const mean = new cv.Mat();
    const stddev = new cv.Mat();
    try {
      cv.meanStdDev(labMat, mean, stddev, maskMat);
      return {
        mean: [mean.doubleAt(0, 0), mean.doubleAt(1, 0), mean.doubleAt(2, 0)],
        std: [
          Math.max(8, stddev.doubleAt(0, 0)),
          Math.max(4, stddev.doubleAt(1, 0)),
          Math.max(4, stddev.doubleAt(2, 0))
        ]
      };
    } finally {
      mean.delete();
      stddev.delete();
    }
  }

  function applyColorMatch(srcRgbaMat, targetRgbaMat, strength) {
    if (strength <= 0.01) return srcRgbaMat.clone();

    let srcRgb = null;
    let tgtRgb = null;
    let srcLab = null;
    let tgtLab = null;
    let skinMask = null;
    let matchedRgb = null;
    let matchedRgba = null;

    try {
      srcRgb = new cv.Mat();
      tgtRgb = new cv.Mat();
      srcLab = new cv.Mat();
      tgtLab = new cv.Mat();

      cv.cvtColor(srcRgbaMat, srcRgb, cv.COLOR_RGBA2RGB);
      cv.cvtColor(targetRgbaMat, tgtRgb, cv.COLOR_RGBA2RGB);
      cv.cvtColor(srcRgb, srcLab, cv.COLOR_RGB2Lab);
      cv.cvtColor(tgtRgb, tgtLab, cv.COLOR_RGB2Lab);

      // Focus color statistics on central face ellipse to ignore hair/background pixels
      skinMask = cv.Mat.zeros(srcLab.rows, srcLab.cols, cv.CV_8UC1);
      const center = new cv.Point(Math.round(srcLab.cols / 2), Math.round(srcLab.rows / 2));
      const axes = new cv.Size(
        Math.max(4, Math.round(srcLab.cols * 0.34)),
        Math.max(4, Math.round(srcLab.rows * 0.4))
      );
      cv.ellipse(skinMask, center, axes, 0, 0, 360, new cv.Scalar(255), -1);

      const srcStats = computeChannelStats(srcLab, skinMask);
      const tgtStats = computeChannelStats(tgtLab, skinMask);

      const data = srcLab.data;
      const total = srcLab.rows * srcLab.cols;
      for (let i = 0; i < total; i += 1) {
        const idx = i * 3;
        for (let c = 0; c < 3; c += 1) {
          const orig = data[idx + c];
          // Dampen extreme contrast ratio scaling for natural skin look
          const ratio = Math.min(1.6, Math.max(0.6, tgtStats.std[c] / srcStats.std[c]));
          const transferred = (orig - srcStats.mean[c]) * ratio + tgtStats.mean[c];
          const blended = orig * (1 - strength) + transferred * strength;
          data[idx + c] = Math.min(255, Math.max(0, Math.round(blended)));
        }
      }

      matchedRgb = new cv.Mat();
      matchedRgba = new cv.Mat();
      cv.cvtColor(srcLab, matchedRgb, cv.COLOR_Lab2RGB);
      cv.cvtColor(matchedRgb, matchedRgba, cv.COLOR_RGB2RGBA);
      return matchedRgba;
    } finally {
      if (srcRgb) srcRgb.delete();
      if (tgtRgb) tgtRgb.delete();
      if (srcLab) srcLab.delete();
      if (tgtLab) tgtLab.delete();
      if (skinMask) skinMask.delete();
      if (matchedRgb) matchedRgb.delete();
    }
  }

  function createFeatheredMask(width, height, featherPx) {
    let mask = null;
    let blurred = null;
    try {
      mask = cv.Mat.zeros(height, width, cv.CV_8UC1);
      const center = new cv.Point(Math.round(width / 2), Math.round(height / 2));
      // Inset ellipse slightly so outer rectangular photo edges feather cleanly to 0
      const insetFactor = Math.max(0.28, 0.45 - featherPx / Math.max(120, Math.min(width, height) * 2.2));
      const axes = new cv.Size(
        Math.max(4, Math.round(width * insetFactor)),
        Math.max(4, Math.round(height * Math.min(0.47, insetFactor + 0.05)))
      );
      cv.ellipse(mask, center, axes, 0, 0, 360, new cv.Scalar(255), -1);

      blurred = new cv.Mat();
      const k = Math.max(3, Math.round(featherPx) * 2 + 1);
      cv.GaussianBlur(mask, blurred, new cv.Size(k, k), 0, 0, cv.BORDER_DEFAULT);
      return blurred;
    } finally {
      if (mask) mask.delete();
    }
  }

  function buildCoverCroppedFaceCanvas(srcFace, dstWidth, dstHeight) {
    // Expand source face box slightly for better forehead/chin continuity
    const padX = srcFace.width * 0.08;
    const padY = srcFace.height * 0.1;

    let sx = Math.max(0, srcFace.x - padX);
    let sy = Math.max(0, srcFace.y - padY);
    let sw = Math.min(sourcePhotoCanvas.width - sx, srcFace.width + padX * 2);
    let sh = Math.min(sourcePhotoCanvas.height - sy, srcFace.height + padY * 2);

    // Aspect-ratio-preserving cover crop so the replacement face is never stretched
    const targetAspect = dstWidth / dstHeight;
    const srcAspect = sw / sh;
    if (srcAspect > targetAspect) {
      const desiredW = sh * targetAspect;
      sx += (sw - desiredW) / 2;
      sw = desiredW;
    } else if (srcAspect < targetAspect) {
      const desiredH = sw / targetAspect;
      sy += (sh - desiredH) / 2;
      sh = desiredH;
    }

    const cropCanvas = document.createElement("canvas");
    cropCanvas.width = Math.max(1, Math.round(sw));
    cropCanvas.height = Math.max(1, Math.round(sh));
    const cropCtx = cropCanvas.getContext("2d");
    cropCtx.drawImage(
      sourcePhotoCanvas,
      sx,
      sy,
      sw,
      sh,
      0,
      0,
      cropCanvas.width,
      cropCanvas.height
    );
    return cropCanvas;
  }

  function executeOpenCvSwap(useColorMatch) {
    const vFace = state.videoFaces[state.selectedVideoFaceIdx];
    const sFace = state.sourceFaces[state.selectedSourceFaceIdx];

    const scaleAdjust = Number(el.scaleRange.value) / 100;
    const offsetX = Number(el.offsetXRange.value);
    const offsetY = Number(el.offsetYRange.value);
    const featherPx = Number(el.featherRange.value);
    const colorStrength = useColorMatch ? Number(el.colorMatchRange.value) / 100 : 0;
    const opacity = Number(el.opacityRange.value) / 100;

    const rawW = Math.round(vFace.width * scaleAdjust);
    const rawH = Math.round(vFace.height * scaleAdjust);
    const rawX = Math.round(vFace.x + (vFace.width - rawW) / 2 + offsetX);
    const rawY = Math.round(vFace.y + (vFace.height - rawH) / 2 + offsetY);

    // Clamp destination ROI inside captured frame boundaries
    const dstX = Math.max(0, rawX);
    const dstY = Math.max(0, rawY);
    const dstRight = Math.min(capturedFrameCanvas.width, rawX + rawW);
    const dstBottom = Math.min(capturedFrameCanvas.height, rawY + rawH);
    const dstW = dstRight - dstX;
    const dstH = dstBottom - dstY;

    if (dstW < 12 || dstH < 12) {
      throw new Error("Target face region is outside the frame bounds.");
    }

    const croppedSourceCanvas = buildCoverCroppedFaceCanvas(sFace, dstW, dstH);

    // Extract target video face ROI
    const roiCanvas = document.createElement("canvas");
    roiCanvas.width = dstW;
    roiCanvas.height = dstH;
    roiCanvas.getContext("2d").drawImage(
      capturedFrameCanvas,
      dstX,
      dstY,
      dstW,
      dstH,
      0,
      0,
      dstW,
      dstH
    );

    let srcCropMat = null;
    let srcResizedMat = null;
    let tgtRoiMat = null;
    let matchedSrcMat = null;
    let maskMat = null;

    try {
      srcCropMat = cv.imread(croppedSourceCanvas);
      srcResizedMat = new cv.Mat();
      cv.resize(srcCropMat, srcResizedMat, new cv.Size(dstW, dstH), 0, 0, cv.INTER_CUBIC);

      tgtRoiMat = cv.imread(roiCanvas);
      matchedSrcMat = applyColorMatch(srcResizedMat, tgtRoiMat, colorStrength);
      maskMat = createFeatheredMask(dstW, dstH, featherPx);

      // Copy clean captured frame onto swappedResultCanvas
      swappedResultCanvas.width = capturedFrameCanvas.width;
      swappedResultCanvas.height = capturedFrameCanvas.height;
      const outCtx = swappedResultCanvas.getContext("2d");
      outCtx.drawImage(capturedFrameCanvas, 0, 0);

      // Alpha-blend matchedSrcMat onto tgtRoiMat using feathered mask + user opacity
      const roiImageData = outCtx.getImageData(dstX, dstY, dstW, dstH);
      const outBytes = roiImageData.data;
      const srcBytes = matchedSrcMat.data;
      const maskBytes = maskMat.data;
      const totalPixels = dstW * dstH;

      for (let i = 0; i < totalPixels; i += 1) {
        const alpha = (maskBytes[i] / 255) * opacity;
        if (alpha <= 0.002) continue;

        const inv = 1 - alpha;
        const p = i * 4;
        outBytes[p] = Math.round(srcBytes[p] * alpha + outBytes[p] * inv);
        outBytes[p + 1] = Math.round(srcBytes[p + 1] * alpha + outBytes[p + 1] * inv);
        outBytes[p + 2] = Math.round(srcBytes[p + 2] * alpha + outBytes[p + 2] * inv);
        outBytes[p + 3] = 255;
      }

      outCtx.putImageData(roiImageData, dstX, dstY);
    } finally {
      if (srcCropMat) srcCropMat.delete();
      if (srcResizedMat) srcResizedMat.delete();
      if (tgtRoiMat) tgtRoiMat.delete();
      if (matchedSrcMat) matchedSrcMat.delete();
      if (maskMat) maskMat.delete();
    }
  }

  function runFaceSwap() {
    if (!state.cvReady || !state.frameCaptured || state.selectedVideoFaceIdx < 0 || state.selectedSourceFaceIdx < 0) {
      setStatus("Ensure both a video frame face and a replacement photo face are detected first.", "warning");
      return;
    }

    try {
      executeOpenCvSwap(true);
      state.swapCompleted = true;
      renderOutputCanvas(swappedResultCanvas);
      updateStepper();
      setStatus(
        'Face swap complete! Adjust sliders to fine-tune blending or click "Download Result (PNG)".',
        "success"
      );
    } catch (primaryErr) {
      console.warn("Primary swap with LAB color transfer failed, retrying fallback blend:", primaryErr);
      try {
        executeOpenCvSwap(false);
        state.swapCompleted = true;
        renderOutputCanvas(swappedResultCanvas);
        updateStepper();
        setStatus(
          "Face swap completed using fallback RGB feathering (color matching skipped).",
          "warning"
        );
      } catch (fallbackErr) {
        console.error("Face swap failed:", fallbackErr);
        setStatus(`Face swap failed: ${fallbackErr.message}`, "error");
      }
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Export & Session Reset                                                     */
  /* -------------------------------------------------------------------------- */

  function downloadResultPng() {
    if (!state.swapCompleted) return;
    try {
      const timestamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      const filename = `face-swap-${timestamp}.png`;

      if (swappedResultCanvas.toBlob) {
        swappedResultCanvas.toBlob(
          (blob) => {
            if (!blob) {
              setStatus("Failed to generate PNG blob for download.", "error");
              return;
            }
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.download = filename;
            document.body.appendChild(link);
            link.click();
            link.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            setStatus(`Exported high-quality PNG: ${filename}`, "success");
          },
          "image/png",
          1.0
        );
      } else {
        const link = document.createElement("a");
        link.href = swappedResultCanvas.toDataURL("image/png");
        link.download = filename;
        link.click();
        setStatus(`Exported high-quality PNG: ${filename}`, "success");
      }
    } catch (err) {
      console.error("Download failed:", err);
      setStatus(`Download failed: ${err.message}`, "error");
    }
  }

  function resetSession() {
    if (state.videoObjectUrl) {
      URL.revokeObjectURL(state.videoObjectUrl);
      state.videoObjectUrl = null;
    }
    if (state.sourceImageObjectUrl) {
      URL.revokeObjectURL(state.sourceImageObjectUrl);
      state.sourceImageObjectUrl = null;
    }

    el.sourceVideo.pause();
    el.sourceVideo.removeAttribute("src");
    el.sourceVideo.load();
    el.sourceVideo.classList.add("hidden");
    el.videoEmptyState.classList.remove("hidden");
    el.videoControls.classList.add("disabled-controls");
    enableVideoControls(false);

    el.facePreviewCanvas.classList.add("hidden");
    el.faceEmptyState.classList.remove("hidden");
    el.canvasStack.classList.add("hidden");
    el.canvasEmptyState.classList.remove("hidden");
    el.videoFacesBar.classList.add("hidden");

    el.videoInput.value = "";
    el.faceInput.value = "";
    el.currentTimeLabel.textContent = "00:00.0";
    el.durationLabel.textContent = "00:00.0";
    el.videoSeekBar.value = "0";
    el.playPauseBtn.textContent = "Play";

    state.videoLoaded = false;
    state.frameCaptured = false;
    state.videoFaces = [];
    state.selectedVideoFaceIdx = -1;
    state.sourcePhotoLoaded = false;
    state.sourceFaces = [];
    state.selectedSourceFaceIdx = -1;
    state.swapCompleted = false;
    state.isComparing = false;

    updateTelemetry();
    updateStepper();
    setStatus("Session reset. Upload a video to begin.", "info");
  }

  /* -------------------------------------------------------------------------- */
  /* Event Listeners                                                            */
  /* -------------------------------------------------------------------------- */

  function bindDragAndDrop(dropEl, onFile) {
    ["dragenter", "dragover"].forEach((evt) => {
      dropEl.addEventListener(evt, (e) => {
        e.preventDefault();
        dropEl.classList.add("drag-over");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropEl.addEventListener(evt, (e) => {
        e.preventDefault();
        dropEl.classList.remove("drag-over");
      });
    });

    dropEl.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) onFile(file);
    });
  }

  function bindSlider(rangeEl, valueEl, formatter) {
    const sync = () => {
      valueEl.textContent = formatter(rangeEl.value);
    };
    sync();
    rangeEl.addEventListener("input", () => {
      sync();
      if (state.swapCompleted) {
        runFaceSwap();
      }
    });
  }

  function bindEvents() {
    el.retryInitBtn.addEventListener("click", () => {
      bootstrapEngine();
    });

    el.resetAllBtn.addEventListener("click", resetSession);

    el.videoInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleVideoFile(file);
    });
    bindDragAndDrop(el.videoDropzone, handleVideoFile);

    el.faceInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleFacePhotoFile(file);
    });
    bindDragAndDrop(el.faceDropzone, handleFacePhotoFile);

    // HTML5 Video custom control bindings
    el.sourceVideo.addEventListener("loadedmetadata", () => {
      const duration = el.sourceVideo.duration || 0;
      el.videoSeekBar.max = String(duration || 100);
      el.videoSeekBar.value = "0";
      el.durationLabel.textContent = formatTime(duration);
      el.currentTimeLabel.textContent = formatTime(0);
      enableVideoControls(true);
      updateStepper();
    });

    el.sourceVideo.addEventListener("timeupdate", () => {
      if (Number.isFinite(el.sourceVideo.currentTime)) {
        el.videoSeekBar.value = String(el.sourceVideo.currentTime);
        el.currentTimeLabel.textContent = formatTime(el.sourceVideo.currentTime);
      }
    });

    el.sourceVideo.addEventListener("play", () => {
      el.playPauseBtn.textContent = "Pause";
    });

    el.sourceVideo.addEventListener("pause", () => {
      el.playPauseBtn.textContent = "Play";
    });

    el.sourceVideo.addEventListener("ended", () => {
      el.playPauseBtn.textContent = "Play";
    });

    el.sourceVideo.addEventListener("error", () => {
      setStatus("This video codec could not be decoded by your browser. Try an H.264 MP4 or WebM file.", "error");
    });

    el.videoSeekBar.addEventListener("input", () => {
      if (!state.videoLoaded) return;
      el.sourceVideo.currentTime = Number(el.videoSeekBar.value);
    });

    el.playPauseBtn.addEventListener("click", togglePlayPause);

    el.stepBackBtn.addEventListener("click", () => {
      if (!state.videoLoaded) return;
      el.sourceVideo.pause();
      el.sourceVideo.currentTime = Math.max(0, el.sourceVideo.currentTime - 1 / 30);
    });

    el.stepFwdBtn.addEventListener("click", () => {
      if (!state.videoLoaded) return;
      el.sourceVideo.pause();
      el.sourceVideo.currentTime = Math.min(
        el.sourceVideo.duration || el.sourceVideo.currentTime,
        el.sourceVideo.currentTime + 1 / 30
      );
    });

    el.muteBtn.addEventListener("click", () => {
      el.sourceVideo.muted = !el.sourceVideo.muted;
      el.muteBtn.textContent = el.sourceVideo.muted ? "Unmute" : "Mute";
    });

    el.playbackRateSelect.addEventListener("change", () => {
      el.sourceVideo.playbackRate = Number(el.playbackRateSelect.value) || 1;
    });

    el.pauseDetectBtn.addEventListener("click", captureAndDetectVideoFrame);
    el.redetectFaceBtn.addEventListener("click", detectFaceInSourcePhoto);
    el.swapBtn.addEventListener("click", runFaceSwap);
    el.downloadBtn.addEventListener("click", downloadResultPng);

    el.toggleBoxCheckbox.addEventListener("change", drawOverlayBoxes);

    // Hold-to-compare original captured frame vs swapped output
    const startCompare = () => {
      if (!state.swapCompleted) return;
      state.isComparing = true;
      renderOutputCanvas(capturedFrameCanvas);
    };
    const endCompare = () => {
      if (!state.isComparing) return;
      state.isComparing = false;
      renderOutputCanvas(swappedResultCanvas);
    };
    el.compareBtn.addEventListener("mousedown", startCompare);
    el.compareBtn.addEventListener("touchstart", startCompare, { passive: true });
    window.addEventListener("mouseup", endCompare);
    window.addEventListener("touchend", endCompare);

    bindSlider(el.featherRange, el.featherVal, (v) => `${v} px`);
    bindSlider(el.colorMatchRange, el.colorMatchVal, (v) => `${v}%`);
    bindSlider(el.opacityRange, el.opacityVal, (v) => `${v}%`);
    bindSlider(el.scaleRange, el.scaleVal, (v) => `${(Number(v) / 100).toFixed(2)}x`);
    bindSlider(el.offsetXRange, el.offsetXVal, (v) => `${v} px`);
    bindSlider(el.offsetYRange, el.offsetYVal, (v) => `${v} px`);
  }

  /* -------------------------------------------------------------------------- */
  /* Boot                                                                       */
  /* -------------------------------------------------------------------------- */

  bindEvents();
  updateTelemetry();
  updateStepper();
  bootstrapEngine();
})();
