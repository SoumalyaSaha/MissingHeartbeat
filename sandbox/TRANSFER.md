# Transfer and shortcut audit

All AUCs are video-level ROC AUC, with fake coded as 1. A single validation
set serves for selection and reporting. No locked benchmark split was
evaluated. The ten user-designated files form a separate demonstration
check and were already known from earlier experiments.

## Historical heads

The same frozen X-CLIP descriptors and mean-pooled MoonViT embeddings from
[the first experiment](RESULTS.md) were used. Each row refits the scaler,
logistic head (C = 0.1) and MLP (64 ReLU units, alpha = 1, seed 42) on the
indicated training source only. All rows use the original 55/45 weight.
That recipe was originally selected on pooled validation, so the cross
rows measure transfer with fixed settings and are not blind benchmarks.

| Train | Validation | X-CLIP | MoonViT | Blend |
|---|---|---:|---:|---:|
| FF++ | FF++ | 0.9071 | 0.8868 | 0.9283 |
| FF++ | RTFS | 0.8942 | 0.8246 | 0.8801 |
| RTFS | FF++ | 0.7512 | 0.6553 | 0.7518 |
| RTFS | RTFS | 0.9898 | 0.9666 | 0.9895 |
| Both | FF++ | 0.9080 | 0.8647 | 0.9134 |
| Both | RTFS | 0.9800 | 0.9483 | 0.9976 |
| Both | Both | 0.9547 | 0.9147 | 0.9652 |

The frozen blend trained on both original sources scored 0.7553 on the
178 Celeb-DF validation files before adaptation (X-CLIP 0.7335, MoonViT
0.7065). Removing overlapping donor photos from train gave 0.7459 on
Celeb-DF and 0.9638 on pooled FF++/RTFS, versus 0.9652 before removal.
The small change weakens the hypothesis that donor reuse drove the high
score. Cross-source transfer shows real discrimination, with substantial
dependence on the training distribution.

## Shortcut evidence

The historical train and validation partitions share zero declared groups,
FF++ participant IDs, paths, or byte-identical face-crop stacks. All 1,348
labels agree with the source directories. RTFS groups track source videos.
Fourteen donor-photo identifiers recur across splits. The adapted run
drops all 14 affected training rows. These checks cannot establish
biometric identity separation for anonymous people across datasets.

All 288/57 RTFS train/validation reals use H.264 and all 274/72 fakes
use HEVC. FF++ uses H.264 throughout. To measure predictability without
the encoders, each probe fits 200 extremely randomized trees with minimum
leaf size four on train and reports validation AUC. Format includes size
in pixels, frame rate, frame count and codec. Bits per pixel per frame
uses total file bytes, a proxy that includes container and audio overhead.

| Metadata available | FF++ | RTFS | Pooled |
|---|---:|---:|---:|
| Dataset name | 0.5000 | 0.5000 | 0.5356 |
| Resolution | 0.5766 | 0.4393 | 0.5195 |
| Format | 0.5607 | 1.0000 | 0.9253 |
| Bits per pixel per frame | 0.6684 | 0.8788 | 0.8226 |
| Format and bits per pixel per frame | 0.5997 | 1.0000 | 0.9275 |

Metadata never enters either encoder. The formats show that compression
could serve as a proxy for the label. A separate crop-only probe uses
gray-level contrast, Laplacian and horizontal differences, block boundaries
and JPEG size. We process all crops identically by resizing to 160 square
pixels, JPEG encoding at quality 85, decoding, then resizing to 224.
This reduces some of the low-level signal but cannot undo original codec
history. The after column still shows residual RTFS predictability.
No normalized crop stacks crossed the split.

| Crop-only probe | Before | After |
|---|---:|---:|
| FF++ | 0.5245 | 0.4946 |
| RTFS | 0.7161 | 0.6318 |
| Celeb-DF | 0.5752 | 0.5193 |

## Adaptation protocol

* The local Celeb-DF archive's official test list was used only for exclusion.
  File size and CRC identified the five demonstration fakes in the ZIP
  directory. Both identities in each filename were excluded from both
  partitions, nine distinct identities in total. Labels use the real and
  synthesis directories. No YouTube-real distractors were used.
* Of 50 eligible identities, 15 were assigned to validation and 35 to
  train before pairing (seed 42). Each source clip has one corresponding
  synthetic clip from the same partition. Both source and donor must be in
  the partition. Retained pairs span 33 training and 12 validation identities.
  Only 12 identities contribute to the new validation estimate, so a small
  number of people could materially change it.
* Train contains 542 FF++, 548 RTFS and 488 Celeb-DF videos. Validation
  contains 115 FF++, 129 RTFS and 178 Celeb-DF videos. Each video supplied
  three windows of eight face crops using the original detection procedure.
* Each frozen encoder was evaluated with balanced logistic regression
  (lr001 for C = 0.001, lr1 for C = 0.1) and a 64-unit MLP. Standardization
  and head fitting use the 1,578 training videos only. All nine head pairs
  and 21 blend weights per pair compete on pooled validation AUC. The
  cutoff maximizes Youden's J on the same 422 validation videos, with the
  midpoint between adjacent scores used for the winning interval.
  No per-source cutoffs or camera calibration were used.
* The two original check scripts mixed X-CLIP with a CNN on pulse maps.
  Their outcomes do not measure the old X-CLIP/MoonViT blend. The new
  ten-file check applies the selected appearance rule once and records
  scores in numeric order within each class.

## Reproduction

Use the environment in [RESULTS.md](RESULTS.md), with the original
train/validation crop and embedding caches, a local archive and the
designated demonstration files available. Run from the project root.
Use a clean experiment cache for changed data or preprocessing.

```sh
python sandbox/transfer.py
python sandbox/celeb.py
python sandbox/artifacts.py
python sandbox/controls.py
python sandbox/normalized.py
python sandbox/rescue_fit.py
```

The separate one-shot command `python sandbox/rescue_check.py` refuses
to run when the results file exists. Keep the recorded check intact.
The result files contain aggregate metrics and the ten requested scores.
The archive, local manifest, embeddings, images and fitted heads stay local.

The validation SHA-256 in `rescue_check.json` covers the exact Windows file
read before scoring. To verify it against Git's LF-normalized blob, convert
LF to CRLF first. The LF blob's SHA-256 is
`bc2350ef110ec9da715d30582f4efddf721b5a727dd1a9e6210d570f2d99b5da`.
