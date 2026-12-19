/* MissingHeartbeat frontend logic: state machine, API wiring, upload,
   waveform/heatmap rendering. Plain vanilla JS. */

(function () {
  "use strict";

  const LOW_CONF_LO = 0.4, LOW_CONF_HI = 0.6;
  const LOW_COHERENCE = 0.08;
  const TOTAL_WINDOWS = 18;
  const COLLECT_FRAMES = 128;

  const $ = (id) => document.getElementById(id);

  const els = {
    file: $("file"), fileName: $("fileName"), btnAnalyze: $("btnAnalyze"),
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
    collecting: false,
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
    els.verdictBadge.textContent = d && d.verdict_basis === "no-face" ? "No face detected" : btext;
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
    if (current) current.abort();
    current = null;
    showPulse({});
    const f = els.file.files[0];
    els.fileName.textContent = f ? f.name : "";
    els.btnAnalyze.disabled = !f;
  });

  let current;
  function showPulse(row) {
    const c = $("pulsePlot"), ctx = c.getContext("2d");
    ctx.clearRect(0,0,c.width,c.height);
    $("pulseRate").textContent = row.bpm ? row.bpm + " BPM estimate" : "Pulse not measurable";
    $("pulseQuality").textContent = row.seconds ? row.seconds.toFixed(1)+" s · Coherence "+
      (row.coherence == null ? "—" : row.coherence.toFixed(2))+
      (row.snr == null ? "" : " · SNR "+row.snr.toFixed(1)+" dB") : "";
    (row.waves || []).forEach((line,k) => {
      ctx.strokeStyle = ["#16b598","#508ff5","#d69326"][k];
      ctx.lineWidth = 2;
      ctx.beginPath();
      line.forEach((v,i) => ctx.lineTo(i*c.width/(line.length-1),30+60*k-9*v));
      ctx.stroke();
    });
  }

  async function pulse(fd) {
    if (current) current.abort();
    const job = current = new AbortController();
    showPulse({});
    $("pulseRate").textContent = "Measuring pulse…";
    try {
      const r = await fetch("/pulse",{method:"POST",body:fd,signal:job.signal});
      if (!r.ok) throw Error();
      const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
      let rest = "", count = 0;
      while (true) {
        const {done,value} = await reader.read();
        if (job !== current) return;
        if (done) break;
        const lines = (rest+value).split("\n");
        rest = lines.pop();
        for (const line of lines) {
          showPulse(JSON.parse(line));
          count++;
        }
      }
      if (!count) showPulse({});
    } catch {
      if (job === current) showPulse({});
    }
  }

  window.analyzeFile = async function () {
    const f = els.file.files[0];
    if (!f) return;
    setVerdict("analyzing", { done: 0, total: TOTAL_WINDOWS });
    els.btnAnalyze.disabled = true;
    try {
      const fd = new FormData();
      fd.append("file", f);
      pulse(fd);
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

  /* ---------------- errors ---------------- */
  function showError(kind) {
    setVerdict("error", {});
    ["fixNoFace", "fixShort", "fixBackend"].forEach((id) => {
      $(id).classList.remove("active");
    });
    if (kind === "backend") $("fixBackend").classList.add("active");
    else if (kind === "face") $("fixNoFace").classList.add("active");
    else if (kind === "short") $("fixShort").classList.add("active");
  }

  /* ---------------- footer metrics ---------------- */
  function loadMetrics() {
    els.footerAccuracy.textContent = "DFDC model | Validation AUC 0.895";
  }

  /* ---------------- map placeholder tiles ---------------- */
  (function fillTiles() {
    for (let i = 0; i < 32; i++) {
      const d = document.createElement("div");
      d.className = "tile";
      els.mapBox.appendChild(d);
    }
  })();

  loadMetrics();
  setVerdict("idle", null);
})();
