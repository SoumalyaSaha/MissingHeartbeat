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
- run epochs=40 mode=cpu lr=0.001 batch=32 patience=6 wd=0.0001 augment=True train_auc=0.5872503489745518 val_auc=0.46706931262582685 val_acc=0.5 gap=0.13089429490495158
- run epochs=40 mode=cpu lr=0.0003 batch=32 patience=8 wd=0.0001 augment=False train_auc=0.5987967089015355 val_auc=0.4626833477135462 val_acc=0.4406779661016949 gap=0.15006216763032465
- run epochs=40 mode=cpu lr=0.001 batch=32 patience=8 wd=0.0001 augment=True train_auc=0.5852303232041233 val_auc=0.5047454702329595 val_acc=0.4661016949152542 gap=0.10780725734274849
- run epochs=40 mode=cpu lr=0.001 batch=32 patience=8 wd=0.0001 augment=True train_auc=0.5860020938473103 val_auc=0.4859792924935289 val_acc=0.5127118644067796 gap=0.10692530351081325
- run epochs=40 mode=cpu lr=0.001 batch=32 patience=8 wd=0.0001 augment=True train_auc=0.5853108557929776 val_auc=0.49798677020419907 val_acc=0.5338983050847458 gap=0.117882037846472

## Final (locked test, evaluated once)

- Manifest frozen: 1600 videos, train 1104 / val 244 / test 252 (by group_id, seed 42).
- Cache: chrom256-v1 (Astra extraction), 1576/1600 videos cached.
- Validation: CNN AUC 0.531, feature head 0.525, ensemble 0.535.
- Test (n=247): CNN acc 52.6% / AUC 0.532 / F1 0.690;
  head acc 55.9% / AUC 0.596 / F1 0.520;
  ensemble acc 53.4% / AUC 0.592 / F1 0.659 (threshold 0.535, w_cnn 0.95).
- Cause: no separable cardiac signal in the maps (mean maps real vs fake
  visually identical; coherence real 0.19 vs fake 0.21). Reported honestly,
  target 90% not reached.

## CAN (raw + difference frames, attention) - auxiliary experiment

- Frames: 16 per video at 64x64, 1600/1600 cached.
- Smoke (partial cache): best val AUC 0.642 at epoch 4, gap 0.18 -> overfitting.
- Full cache (1104 train / 244 val): val AUC 0.474 best, stopped on gap 0.256.
- Conclusion: no better than the PPG-map CNN; not used in the deployed model.
