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
- run epochs=5 mode=cpu lr=0.001 batch=32 patience=2 val_auc=0.5372881355932204 val_acc=0.40404040404040403
- run epochs=20 mode=cpu lr=0.001 batch=32 patience=5 val_auc=0.5817479191438764 val_acc=0.6666666666666666
- run epochs=20 mode=cpu lr=0.001 batch=32 patience=5 wd=0.0001 augment=True train_auc=0.5976250000000001 val_auc=0.648138832997988 val_acc=0.48031496062992124 gap=0.11020045271629786
