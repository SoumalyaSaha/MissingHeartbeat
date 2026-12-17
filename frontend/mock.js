/* Canned responses for UI demos and screenshots.
   Enabled with ?mock=real|fake|low (optionally &state=idle|collecting|analyzing|error).
   In mock mode app.js never touches the network. */

(function () {
  function wave(base, amp, phase, noise) {
    const out = [];
    for (let i = 0; i < 128; i++) {
      const t = i / 30;
      out.push(
        base +
          amp * Math.sin(2 * Math.PI * 1.15 * t + phase) +
          amp * 0.35 * Math.sin(2 * Math.PI * 2.3 * t + phase * 1.7) +
          noise * (Math.sin(i * 12.9898 + phase) * 43758.5453 % 1)
      );
    }
    return out;
  }

  window.MOCK_RESPONSES = {
    real: {
      label: "REAL",
      prob_fake: 0.042,
      coherence: 0.91,
      n_windows: 18,
      waveforms: {
        forehead: wave(0, 1.0, 0.0, 0.12),
        left_cheek: wave(0, 0.95, 0.12, 0.14),
        right_cheek: wave(0, 1.02, 0.08, 0.13),
      },
      ppg_map_png_base64: "",
      frame_png_base64: "",
    },
    fake: {
      label: "FAKE",
      prob_fake: 0.948,
      coherence: 0.18,
      n_windows: 16,
      waveforms: {
        forehead: wave(0, 1.0, 0.0, 0.6),
        left_cheek: wave(0, 0.5, 2.1, 0.7),
        right_cheek: wave(0, 0.3, 4.3, 0.8),
      },
      ppg_map_png_base64: "",
      frame_png_base64: "",
    },
    low: {
      label: "LOW CONFIDENCE",
      prob_fake: 0.485,
      coherence: 0.05,
      n_windows: 7,
      waveforms: {
        forehead: wave(0, 0.5, 0.0, 0.5),
        left_cheek: wave(0, 0.4, 1.4, 0.6),
        right_cheek: wave(0, 0.45, 3.0, 0.55),
      },
      ppg_map_png_base64: "",
      frame_png_base64: "",
    },
  };
})();
