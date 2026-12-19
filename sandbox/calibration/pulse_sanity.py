"""Self-test for the pulse estimator in pulse.py (synthetic signals only).

Injects a known pulse into RGB traces in the CHROM direction plus independent
noise, and checks that pulse.py recovers the frequency and SNR; pure noise
must be rejected.  No video file is read and no real clip is evaluated.

Run from the worktree root:
    python sandbox/calibration/pulse_sanity.py
"""

import sys

import numpy as np

sys.path.insert(0, "D:/heartbeat_calibration/sandbox/calibration")
import pulse  # noqa: E402


def synth(fps, seconds, hz, pulse_amp, noise_amp, seed=0):
    rng = np.random.default_rng(seed)
    n = int(fps * seconds)
    t = np.arange(n) / fps
    wave = np.sin(2 * np.pi * hz * t)
    rgb = np.empty((3, n, 3))
    for k in range(3):
        s = pulse_amp * wave + noise_amp * rng.normal(0, 1.0, n)
        for c, amp in enumerate((0.3, 1.0, 0.5)):
            rgb[k, :, c] = 1.0 + 0.02 * (
                amp * s + noise_amp * rng.normal(0, 0.3, n))
    valid = [{"ok": True}] * 3
    sigs = pulse.chrom_signals(rgb, fps, valid)
    spec = pulse.spectrum(sigs, fps)
    coh = float(np.mean([np.corrcoef(sigs[0], sigs[k])[0, 1] for k in (1, 2)]))
    return coh, spec


def main():
    fps = 30.0
    coh, spec = synth(fps, 16.0, 1.2, 1.0, 1.0)
    print(f"pulse 72 BPM: coherence {coh:.3f}, SNR {spec['snr_db']:.2f} dB, "
          f"BPM {spec['bpm']:.1f}")
    assert coh >= 0.30 and spec["snr_db"] >= 0.0
    assert abs(spec["bpm"] - 72.0) < 3.0

    coh, spec = synth(fps, 8.0, 1.3, 1.0, 0.7, seed=1)
    print(f"pulse 78 BPM (8 s): coherence {coh:.3f}, SNR {spec['snr_db']:.2f} dB, "
          f"BPM {spec['bpm']:.1f}")
    assert coh >= 0.30 and spec["snr_db"] >= 0.0
    assert abs(spec["bpm"] - 78.0) < 5.0

    coh, spec = synth(fps, 16.0, 1.2, 0.0, 1.0, seed=2)
    print(f"pure noise: coherence {coh:.3f}, SNR {spec['snr_db']:.2f} dB, "
          f"BPM {spec['bpm']:.1f}")
    assert coh < 0.30 and spec["snr_db"] < 0.0
    print("pulse estimator self-test passed")


if __name__ == "__main__":
    main()
