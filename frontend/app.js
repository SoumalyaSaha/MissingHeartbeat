/* MissingHeartbeat frontend logic: state machine, API wiring, webcam capture,
   waveform/heatmap rendering, mock mode. Plain vanilla JS. */

(function () {
  "use strict";

  const params = new URLSearchParams(location.search);
  const MOCK_KEY = params.get("mock");           // real | fake | low
  const MOCK = MOCK_KEY && window.MOCK_RESPONSES && window.MOCK_RESPONSES[MOCK_KEY];
  const FORCED_STATE = params.get("state");      // idle | collecting | analyzing | error
  const LOW_CONF_LO = 0.4, LOW_CONF_HI = 0.6;
  const LOW_COHERENCE = 0.08;
  const TOTAL_WINDOWS = 18;
  const COLLECT_FRAMES = 128;

  const $ = (id) => document.getElementById(id);

  const els = {
    mockBadge: $("mockBadge"),
    tabUpload: $("tab-upload"), tabWebcam: $("tab-webcam"),
    panelUpload: $("panel-upload"), panelWebcam: $("panel-webcam"),
    file: $("file"), fileName: $("fileName"), btnAnalyze: $("btnAnalyze"),
    camFrame: $("camFrame"), cam: $("cam"), camStatus: $("camStatus"),
    collectRing: $("collectRing"), ringProgress: $("ringProgress"),
    collectCount: $("collectCount"), collectHint: $("collectHint"),
    btnCam: $("btnCam"), btnCamLabel: $("btnCamLabel"),
    verdictCard: $("verdictCard"), verdictBadge: $("verdictBadge"),
    verdictTitle: $("verdictTitle"), windowsLabel: $("windowsLabel"),
    windowsValue: $("windowsValue"), fakeValue: $("fakeValue"),
    fakeBar: $("fakeBar"), fakeMeter: $("fakeMeter"),
    cohValue: $("cohValue"), cohBar: $("cohBar"), cohMeter: $("cohMeter"),
    waveCanvas: $("waveCanvas"), waveEmpty: $("waveEmpty"),
    mapBox: $("mapBox"), mapImg: $("mapImg"), mapFreq: $("mapFreq"),
    mapNote: $("mapNote"), fixes: $("fixes"), footerAccuracy: $("footerAccuracy"),
  };

  const state = {
    view: "idle",            // idle | collecting | analyzing | real | fake | low | error
    data: null,
    stream: null,
    recorder: null,
    chunks: [],
    collecting: false,
  };

  /* ---------------- tabs ---------------- */
  window.switchTab = function (mode) {
    const isUpload = mode === "upload";
    els.tabUpload.setAttribute("aria-selected", String(isUpload));
    els.tabWebcam.setAttribute("aria-selected", String(!isUpload));
    els.tabUpload.tabIndex = isUpload ? 0 : -1;
    els.tabWebcam.tabIndex = isUpload ? -1 : 0;
    els.panelUpload.hidden = !isUpload;
    els.panelWebcam.hidden = isUpload;
  };

  /* ---------------- verdict rendering ---------------- */
  const TITLES = {
    idle: "AWAITING SIGNAL",
    collecting: "COLLECTING…",
    analyzing: "ANALYZING…",
    real: "REAL",
    fake: "FAKE",
    low: "LOW CONFIDENCE",
    error: "SCAN FAILED",
  };
  const KICKERS = {
    idle: "Diagnostic verdict",
    collecting: "Live acquisition",
    analyzing: "Inference in progress",
    real: "Diagnostic verdict",
    fake: "Diagnostic verdict",
    low: "Diagnostic verdict",
    error: "Signal acquisition error",
  };
  const BADGES = {
    idle: ["Standby", "neutral"],
    collecting: ["Buffering frames", "neutral"],
    analyzing: ["Computing", "neutral"],
    real: ["Likely real", "real"],
    fake: ["Likely synthetic", "fake"],
    low: ["Inconclusive", "warn"],
    error: ["Signal acquisition error", "fake"],
  };

  function pretty(n) {
    return String(n).replace("_", " ");
  }

  function setVerdict(view, d) {
    state.view = view;
    state.data = d || null;
    els.verdictCard.className = "verdict-card" +
      (view === "real" ? " state-real" : view === "fake" ? " state-fake" :
       view === "low" ? " state-low" : view === "error" ? " state-error" : "");
    els.verdictTitle.textContent = TITLES[view];
    els.verdictTitle.className = "verdict-title" +
      (view === "real" ? " state-real" : view === "fake" ? " state-fake" :
       view === "low" ? " state-low" : "");
    const [btext, bkind] = BADGES[view];
    els.verdictBadge.textContent = d && d.verdict_basis === "webcam-abstain"
      ? "Webcam · pulse only" : d && d.verdict_basis === "no-face" ? "No face detected" : btext;
    els.verdictBadge.className = "verdict-badge " + bkind;

    // kicker (inserted before title if missing)
    let kicker = els.verdictTitle.parentElement.querySelector(".verdict-kicker");
    if (!kicker) {
      kicker = document.createElement("span");
      kicker.className = "verdict-kicker";
      els.verdictTitle.parentElement.insertBefore(kicker, els.verdictTitle);
    }
    kicker.textContent = d && d.verdict_basis === "xclip-moonvit" ? "X-CLIP + MoonViT" : KICKERS[view];
    kicker.className = "verdict-kicker" +
      (view === "collecting" || view === "analyzing" ? " live" : "");

    // windows / metrics
    const n = d && typeof d.n_windows === "number" ? d.n_windows : 0;
    if (view === "real" || view === "fake" || view === "low") {
      els.windowsLabel.textContent = "Windows analyzed";
      els.windowsValue.textContent = n + " / " + n;
      els.windowsValue.className = "windows-value" + (view === "low" ? " warn" : "");
    } else if (view === "collecting") {
      els.windowsLabel.textContent = "Windows buffered";
      els.windowsValue.textContent = (d && d.buffered ? d.buffered : 0) + " / " + TOTAL_WINDOWS;
      els.windowsValue.className = "windows-value";
    } else if (view === "analyzing") {
      els.windowsLabel.textContent = "Windows analyzed";
      els.windowsValue.textContent = (d && d.done ? d.done : 0) + " / " + (d && d.total ? d.total : TOTAL_WINDOWS);
      els.windowsValue.className = "windows-value";
    } else {
      els.windowsLabel.textContent = "Windows analyzed";
      els.windowsValue.textContent = "0 / " + TOTAL_WINDOWS;
      els.windowsValue.className = "windows-value muted";
    }

    const has = d && typeof d.prob_fake === "number";
    const p = has ? d.prob_fake : null;
    const coh = d && typeof d.coherence === "number" ? d.coherence : null;
    const cls = view === "real" ? "real" : view === "fake" ? "fake" : view === "low" ? "warn" : "";

    els.fakeValue.textContent = has ? (p * 100).toFixed(1) + "%" : "— %";
    els.fakeValue.className = "metric-value " + cls;
    els.fakeBar.style.width = has ? Math.round(p * 100) + "%" : "0%";
    els.fakeBar.className = cls;
    els.fakeMeter.setAttribute("aria-valuenow", has ? Math.round(p * 100) : 0);

    els.cohValue.textContent = coh !== null ? coh.toFixed(2) : "—";
    els.cohValue.className = "metric-value " + cls;
    els.cohBar.style.width = coh !== null ? Math.round(Math.max(0, Math.min(1, coh)) * 100) + "%" : "0%";
    els.cohBar.className = cls;
    els.cohMeter.setAttribute("aria-valuenow", coh !== null ? coh.toFixed(2) : 0);

    if (d && d.waveforms) {
      els.waveEmpty.hidden = true;
      drawWave(d.waveforms);
    } else {
      els.waveEmpty.hidden = false;
      clearWave();
    }
    if (d && d.ppg_map_png_base64) {
      els.mapBox.classList.add("has-img");
      els.mapImg.src = "data:image/png;base64," + d.ppg_map_png_base64;
    } else {
      els.mapBox.classList.remove("has-img");
      els.mapImg.removeAttribute("src");
    }
    els.fixes.hidden = view !== "error";
  }

  /* ---------------- waveform ---------------- */
  function clearWave() {
    const c = els.waveCanvas, ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
  }

  function drawWave(wf) {
    const c = els.waveCanvas, ctx = c.getContext("2d");
    const W = c.width, H = c.height, pad = 8;
    ctx.clearRect(0, 0, W, H);
    const series = [
      [wf.forehead || [], "#43bea1"],
      [wf.left_cheek || [], "#60a5fa"],
      [wf.right_cheek || [], "#ff8889"],
    ];
    const all = series.flatMap((s) => s[0]);
    if (!all.length) return;
    const lo = Math.min(...all), hi = Math.max(...all);
    const mid = (lo + hi) / 2, half = (hi - lo) / 2 || 1;
    const rowH = (H - 2 * pad) / 3;
    series.forEach(([data, color], k) => {
      const y0 = pad + k * rowH + rowH / 2;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      data.forEach((val, i) => {
        const x = pad + (i * (W - 2 * pad)) / Math.max(1, data.length - 1);
        const y = y0 - ((val - mid) / half) * (rowH / 2 - 3);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
    });
  }

  /* ---------------- classification helpers ---------------- */
  function classify(resp) {
    // the backend's calibrated verdict is primary when provided
    if (resp.label === "LOW CONFIDENCE") return { view: "low", data: resp };
    if (resp.label === "FAKE") return { view: "fake", data: resp };
    if (resp.label === "REAL") return { view: "real", data: resp };
    const p = resp.prob_fake;
    const coh = resp.coherence;
    if ((p >= LOW_CONF_LO && p <= LOW_CONF_HI) || coh < LOW_COHERENCE) {
      return { view: "low", data: resp };
    }
    return p >= 0.5 ? { view: "fake", data: resp } : { view: "real", data: resp };
  }

  /* ---------------- upload ---------------- */
  els.file.addEventListener("change", () => {
    const f = els.file.files[0];
    els.fileName.textContent = f ? f.name : "";
    els.btnAnalyze.disabled = !f;
  });

  window.analyzeFile = async function () {
    const f = els.file.files[0];
    if (!f) return;
    if (MOCK) {
      setVerdict("analyzing", { done: 4, total: 16 });
      await sleep(500);
      setVerdict(classify(MOCK).view, MOCK);
      return;
    }
    setVerdict("analyzing", { done: 0, total: TOTAL_WINDOWS });
    els.btnAnalyze.disabled = true;
    try {
      const fd = new FormData();
      fd.append("file", f);
      const r = await fetch("/analyze", { method: "POST", body: fd });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const j = await r.json();
      setVerdict(classify(j).view, j);
    } catch (e) {
      showError("backend");
    } finally {
      els.btnAnalyze.disabled = false;
    }
  };

  /* ---------------- webcam ---------------- */
  window.startScan = async function () {
    if (state.collecting) { stopScan(); return; }
    if (MOCK) {
      runMockCollect();
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
        audio: false,
      });
    } catch (e) {
      showError("cam");
      return;
    }
    els.cam.srcObject = state.stream;
    els.camFrame.classList.add("on", "active");
    els.camStatus.textContent = "Camera live";
    els.btnCamLabel.textContent = "Stop scan";
    collectWindow();
  };

  function stopScan() {
    state.collecting = false;
    if (state.recorder && state.recorder.state !== "inactive") state.recorder.stop();
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    els.camFrame.classList.remove("on", "active");
    els.camStatus.textContent = "Camera standby";
    els.collectRing.hidden = true;
    els.btnCamLabel.textContent = "Start scan";
  }

  async function collectWindow() {
    state.collecting = true;
    setVerdict("collecting", { buffered: 0 });
    els.collectRing.hidden = false;
    els.collectHint.textContent = "Hold still · bright front light";

    state.chunks = [];
    const mime = ["video/webm;codecs=vp8", "video/webm", "video/mp4"]
      .find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
    try {
      state.recorder = new MediaRecorder(state.stream,
        mime ? { mimeType: mime } : undefined);
      state.recorder.ondataavailable = (e) => { if (e.data.size) state.chunks.push(e.data); };
      state.recorder.start();
    } catch (e) {
      state.recorder = null;
    }

    let frames = 0;
    const tick = () => {
      if (!state.collecting) return;
      frames = Math.min(COLLECT_FRAMES, frames + 1);
      els.collectCount.textContent = frames + " / " + COLLECT_FRAMES + " frames";
      const frac = frames / COLLECT_FRAMES;
      els.ringProgress.style.strokeDashoffset = String(113.1 * (1 - frac));
      if (frames >= COLLECT_FRAMES) {
        finishWindow();
      } else {
        requestAnimationFrame(tick);
      }
    };
    requestAnimationFrame(tick);
  }

  function finishWindow() {
    state.collecting = false;
    els.collectHint.textContent = "Window captured";
    if (state.recorder && state.recorder.state !== "inactive") state.recorder.stop();
    const blobPromise = new Promise((resolve) => {
      if (!state.recorder) { resolve(new Blob(state.chunks, { type: "video/webm" })); return; }
      state.recorder.onstop = () => resolve(new Blob(state.chunks, { type: state.recorder.mimeType || "video/webm" }));
    });
    blobPromise.then(async (blob) => {
      setVerdict("analyzing", { done: 0, total: 1 });
      try {
        const fd = new FormData();
        fd.append("file", blob, "webcam.webm");
        fd.append("source", "webcam");
        const r = await fetch("/analyze", { method: "POST", body: fd });
        if (!r.ok) throw new Error("HTTP " + r.status);
        const j = await r.json();
        setVerdict(classify(j).view, j);
      } catch (e) {
        showError("backend");
        stopScan();
      }
      // continue collecting the next window while the camera is live
      if (state.stream) setTimeout(collectWindow, 600);
    });
  }

  async function runMockCollect() {
    els.camFrame.classList.add("active");
    els.camStatus.textContent = "Camera live (mock)";
    els.collectRing.hidden = false;
    els.btnCamLabel.textContent = "Stop scan";
    state.collecting = true;
    setVerdict("collecting", { buffered: 0 });
    for (let f = 1; f <= COLLECT_FRAMES; f++) {
      if (!state.collecting) break;
      els.collectCount.textContent = f + " / " + COLLECT_FRAMES + " frames";
      els.ringProgress.style.strokeDashoffset = String(113.1 * (1 - f / COLLECT_FRAMES));
      await sleep(12);
    }
    els.collectHint.textContent = "Window captured";
    await sleep(250);
    setVerdict("analyzing", { done: 0, total: 1 });
    await sleep(600);
    els.collectRing.hidden = true;
    state.collecting = false;
    els.btnCamLabel.textContent = "Start scan";
    els.camStatus.textContent = "Camera standby (mock)";
    els.camFrame.classList.remove("active");
    setVerdict(classify(MOCK).view, MOCK);
  }

  /* ---------------- errors ---------------- */
  function showError(kind) {
    setVerdict("error", {});
    ["fixNoFace", "fixShort", "fixCam", "fixBackend"].forEach((id) => {
      $(id).classList.remove("active");
    });
    if (kind === "cam") $("fixCam").classList.add("active");
    else if (kind === "backend") $("fixBackend").classList.add("active");
    else if (kind === "face") $("fixNoFace").classList.add("active");
    else if (kind === "short") $("fixShort").classList.add("active");
  }

  /* ---------------- footer metrics ---------------- */
  async function loadMetrics() {
    try {
      const r = await fetch("metrics.json", { cache: "no-store" });
      if (!r.ok) throw new Error("no metrics");
      const m = await r.json();
      const parts = [];
      if (typeof m.accuracy === "number") parts.push("Accuracy: " + (m.accuracy * 100).toFixed(1) + "%");
      if (typeof m.auc === "number") parts.push("AUC " + m.auc.toFixed(3));
      els.footerAccuracy.textContent = parts.length ? parts.join(" · ") : "Accuracy: metrics pending";
    } catch (e) {
      els.footerAccuracy.textContent = "Accuracy: metrics pending";
    }
  }

  /* ---------------- map placeholder tiles ---------------- */
  (function fillTiles() {
    for (let i = 0; i < 32; i++) {
      const d = document.createElement("div");
      d.className = "tile";
      els.mapBox.appendChild(d);
    }
  })();

  function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

  /* ---------------- boot ---------------- */
  if (MOCK) {
    els.mockBadge.hidden = false;
    els.mockBadge.textContent = "MOCK · " + MOCK_KEY.toUpperCase();
  }
  loadMetrics();
  setVerdict("idle", null);

  if (FORCED_STATE === "collecting") {
    switchTab("webcam");
    els.camFrame.classList.add("active");
    els.camStatus.textContent = "Camera live (mock)";
    setVerdict("collecting", { buffered: 9 });
    els.collectRing.hidden = false;
    els.collectCount.textContent = "57 / 128 frames";
    els.ringProgress.style.strokeDashoffset = String(113.1 * (1 - 57 / 128));
  } else if (FORCED_STATE === "analyzing") {
    setVerdict("analyzing", { done: 12, total: 16 });
  } else if (FORCED_STATE === "error") {
    showError("face");
  } else if (MOCK && FORCED_STATE !== "idle") {
    setVerdict(classify(MOCK).view, MOCK);
  }
})();
