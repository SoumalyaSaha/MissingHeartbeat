# Frozen appearance models on validation

**Both branches cleared 0.60.** A mixture of 55% X-CLIP and 45% MoonViT
gave **0.9652** ROC AUC over 244 validation videos. The reference rPPG
ensemble was 0.535. Each appearance-plus-FeatureHead search selected
zero weight for FeatureHead. These results support an auxiliary appearance
experiment only. They provide no evidence of improved rPPG extraction.

| Selected model | All 244 | Mixed groups, 154 |
|---|---:|---:|
| X-CLIP, all descriptors, logistic C = 0.1 | 0.9547 | 0.9315 |
| MoonViT, mean-pooled frames, MLP | 0.9147 | 0.8918 |
| Two-encoder blend | 0.9652 | 0.9468 |

The two-encoder blend was selected on validation, as were the individual
heads. The mixed-group scores use the same fitted weights. See
[audit.json](audit.json) for the full blend grid and split checks.

## All head trials

| Encoder and head | All | Paired | FF++ | RTFS |
|---|---:|---:|---:|---:|
| FeatureHead | 0.5220 | 0.5246 | 0.5348 | 0.5227 |
| X-CLIP video LR C=0.001 | 0.8087 | 0.8007 | 0.7763 | 0.8623 |
| X-CLIP video LR C=0.1 | 0.8431 | 0.8352 | 0.8157 | 0.8821 |
| X-CLIP video MLP | 0.8748 | 0.8683 | 0.8344 | 0.9069 |
| X-CLIP temporal LR C=0.001 | 0.8769 | 0.8716 | 0.8114 | 0.9306 |
| X-CLIP temporal LR C=0.1 | 0.8496 | 0.8412 | 0.7945 | 0.8884 |
| X-CLIP temporal MLP | 0.8701 | 0.8631 | 0.8148 | 0.9147 |
| X-CLIP texture LR C=0.001 | 0.8376 | 0.8465 | 0.8281 | 0.8889 |
| X-CLIP texture LR C=0.1 | 0.8990 | 0.9100 | 0.9143 | 0.9094 |
| X-CLIP texture MLP | 0.8811 | 0.8959 | 0.9038 | 0.9013 |
| X-CLIP all LR C=0.001 | 0.9499 | 0.9472 | 0.8889 | 0.9849 |
| X-CLIP all LR C=0.1 | 0.9547 | 0.9525 | 0.9080 | 0.9800 |
| X-CLIP all MLP | 0.9430 | 0.9408 | 0.9016 | 0.9739 |
| X-CLIP with FeatureHead | 0.9547 | 0.9525 | 0.9080 | 0.9800 |
| MoonViT video LR C=0.001 | 0.8629 | 0.8648 | 0.7694 | 0.9388 |
| MoonViT video LR C=0.1 | 0.8963 | 0.8949 | 0.8096 | 0.9535 |
| MoonViT video MLP | 0.9147 | 0.9176 | 0.8647 | 0.9483 |
| MoonViT with FeatureHead | 0.9147 | 0.9176 | 0.8647 | 0.9483 |

## Scope and limitations

This is a sandbox-only auxiliary appearance model. rPPG remains the core
claim. No product integration or camera evaluation was attempted. A high
appearance AUC can reflect manipulation, compression or dataset artifacts.
It does not establish pulse detection or generalization to camera videos.

The gate was validation ROC AUC >= 0.60. Validation determined the selected
head and mixture weights, so these are selection scores. No test videos,
test features, or camera clips entered extraction, training or scoring.

## Protocol

* Source was `data/manifest.csv` (Git blob `713954516caa1d7f1f960d9827999bbc910b0589`).
  The baseline code is pinned to `fca9d61`. Only FF++ and RTFS train and val rows were
  admitted. Training had 566 real and 538 fake videos. Validation had
  116 real and 128 fake videos. No shared group IDs, paths, FF++ source or
  donor IDs, or byte-identical stacks of cropped frames crossed the split.
* YuNet detected the largest face in each sampled frame. Square crops
  used 1.28 times the larger face dimension, clamped to the image.
  Three windows around 20%, 50% and 80% of each video provided eight
  224 x 224 RGB crops each at stride four. Within each window, at least
  four detections were required and successful detections were resampled
  to eight. All 1,348 videos yielded three windows.
* X-CLIP ran frozen in FP16. The video descriptor averages L2-normalized
  multiframe outputs. Temporal adds within-window standard deviations
  of projected frame embeddings. Texture averages per-frame spatial
  standard deviations of patch tokens at layers 3, 6 and 9. All combines
  these with patch means from the same layers.
* MoonViT ran frozen in BF16. The same crops were normalized to [-1, 1].
  The 256 patch vectors were averaged per frame, then the 24 frame vectors
  were averaged per video. The first batched frame had cosine similarity
  0.9999998 to a single-frame pass with the original attention implementation.
* Standardization and model fitting used train only. Logistic regression
  used balanced classes at C = 0.001 and 0.1. The MLP had 64 ReLU units,
  alpha 1, seed 42 and up to 300 iterations. One score per video, fake = 1.
* The existing FeatureHead was fit on 1,092 train videos using the
  repository's chrom256-v1 cache and evaluation loader. Eight validation
  videos lacked pulse features. FeatureHead alone assigns 0.5 to them and
  each encoder blend falls back to its encoder. Paired AUC uses the 236
  videos with both signals. All mixtures used probabilities and a validation
  grid from 0 to 1 by 0.05. JSON files include the endpoints and full grid.
* Of 107 validation groups, only 17 contained both labels. The mixed-group
  check uses all 128 fakes and 26 real videos in those groups, without
  refitting. This sensitivity check reuses validation videos.

## Reproduction

Use Python 3.11 with CUDA, PyTorch 2.14.1, NumPy 2.4.6, OpenCV 5.1.0,
Transformers 4.57.6, safetensors 0.8.0, SciPy 1.17.1 and scikit-learn 1.9.1.
Run from the repository root with the existing rPPG cache. Set VIDEO_ROOT
if the dataset root differs from D:/datasets. Start with an empty
`sandbox/cache` for a new manifest or preprocessing configuration.
Review the pinned MoonViT Python modules downloaded by fetch.py before
running moon.py. See [model cards and licenses](ATTRIBUTION.md).

```sh
python sandbox/fetch.py
python sandbox/crops.py
python sandbox/embed.py
python sandbox/score.py xclip
python sandbox/moon.py
python sandbox/score.py moon
python sandbox/audit.py
```

Only code, attribution and aggregate results are versioned. The ignored
cache holds the local inputs and derived arrays, including numeric weights
and standardization parameters for accepted heads. Scoring checks that the
exported parameters reproduce the selected head's validation predictions.
