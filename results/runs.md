# Results

## Gate 1 (PPG smoke test, 20 videos: 10 real / 10 fake)

- Face tracking: MediaPipe Tasks FaceLandmarker (VIDEO mode), 478 landmarks.
- ROIs from FaceMesh geometry: forehead, left/right cheek.
- Signals: POS (plane-orthogonal-to-skin) on mean RGB over skin pixels.
- Mean waveform coherence: real 0.264, fake 0.202 (10 videos each).
  Modest but consistent gap; POS separates better than CHROM
  (CHROM: real 0.221 / fake 0.216).
- Plot: `results/gate1_waveforms.png`.

## Runs

- (training runs appended by train.py)
