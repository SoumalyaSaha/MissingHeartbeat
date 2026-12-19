# Training augmentation experiment

Rejected. Combined validation lost 0.0171 AUC and confident errors increased.
No deployment. Base commit 9b01bcd.

| Evaluation | Submitted AUC | Augmented AUC |
|---|---:|---:|
| FF++ / RTFS (244) | .895003 | .868602 |
| Celeb-DF (178) | .931574 | .936498 |
| Combined validation (422) | .894751 | .877622 |
| DFDC sample (400) | .770898 | .775562 |

The ten clips went from 6 correct, 1 confident error and 3 abstentions
to 6 correct, 2 confident errors and 2 abstentions. The false alarm on
real_1 became an abstention. Two previously uncertain original fakes
(2 and 4) were called real. The generated talking head separately
scored 0.184% then 0.606% fake, both incorrect REAL by appearance.
These are head scores without a pulse gate. See augment_results.json
for paired scores in submitted, augmented order. Both use the same
GPU embeddings, so rounding and precision can differ from CPU uploads.

Run sandbox/augment.py from the repo root with FFMPEG pointing to
FFmpeg with libx264, then sandbox/augment_eval.py with the generated
clip path as its argument. Use the original local sandbox caches and
a fresh aug_v1 directory for a clean run. Both encoders stayed frozen.
Only training rows (1,578 legacy and 171 DFDC) received one seeded
variant each alongside their original. We used 250 brighter and 250
darker gamma/offset changes, 498 elliptical backlight simulations,
250 center crops and 249 in-memory 80 kbps H.264 round trips on sampled
face frames. Full-frame downscaling before face detection produced
90 at 720p and 162 at 480p. Backlight includes fallback for sources
already too small or missing a usable resized face. No test scoring.

Fit standardized logistic regression and a 64-unit MLP on 3,498 rows.
Keep the submitted equal blend, cutoff 0.49963460053677866 and ±0.1
abstention band. Require no AUC loss over .01 on any reported set and
fewer confident errors on the ten clips. The combined loss alone
exceeds the tolerance.
