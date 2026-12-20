# MissingHeartbeat

## Public edition preview

This local branch runs a separate model trained on RTFS and NFI. Its
locked RTFS test produced 294 correct decisions out of 298 on 400 clips
(98.66% decided accuracy, 74.50% coverage). The public heads are **unreleased**.
The download source must be supplied privately until distribution is approved.
With Python 3.11 and the two approved files served on loopback port 8791, run

```sh
python public_demo.py
```

For an alternate authorized source, append `--heads-url URL` pointing to
a directory with both public NPZ files. The command checks their hashes,
installs dependencies in a local environment, downloads the encoders and
landmarker, and serves the UI at http://127.0.0.1:8015. Allow at least 8 GB
free for installation. See the [public evaluation and provenance](sandbox/PUBLIC_FINAL.md).
The runtime uses 80% X-CLIP and 20% MoonViT. It abstains from 0.10 through
0.75, above a 0.45 encoder gap or when pulse coherence is missing.

## Original research edition

The following screenshot, architecture, setup and results describe the
research model on master. They are retained for comparison.

**PS-12, Tier 3 - Multimodal Misinformation & Deepfake Detection (video module)**
DOOMSNIGHT, GDG on Campus NSEC.

> AI can fake a face. It cannot fake a heartbeat.

![Full-length glass/sage UI after analyzing source_fake_5](docs/ui-glass-sage.png)

Uploaded videos are classified by two frozen appearance encoders with
locally trained heads. The app also estimates pulse through remote
photoplethysmography (rPPG). The demo accepts uploaded files only.

---

## Architecture

![MissingHeartbeat system architecture showing rPPG, X-CLIP and MoonViT](docs/MissingHeartbeat%20architecture%20final.jpg)

*The diagram shows the original 55/45 validation experiment. The upload
demo uses equal weights with heads adapted on DFDC and NFI portraits.
MediaPipe tracks pulse regions and YuNet supplies the appearance crops.
Source groups were separate, but the audit below found reused donor photos.*

[![MissingHeartbeat repository structure](docs/gitdiagram.png)](https://gitdiagram.com/SoumalyaSaha/MissingHeartbeat)

*Click the diagram for the interactive version (zoom/pan).*

### Detailed 3D modelling

<img src="docs/architecture-3d.webp" alt="Detailed 3D model of the MissingHeartbeat architecture" width="100%">

Uploads use the mean of the X-CLIP logistic and MoonViT MLP scores.
The API returns this raw score in `verdict_score` and `prob_fake`.
The combined gate returns **REAL below 0.20**, **FAKE above 0.50** and
**LOW CONFIDENCE** in between, including both endpoints. It also abstains
when the encoder gap exceeds 0.55, no usable face is found or pulse
coherence is unavailable. The pulse CNN has zero weight in the score.

## Results (all measured)

### Current combined gate

The model classified **268 of 306 decided videos correctly (87.58%)**.
It made 38 errors and abstained on 116 of the 422 validation videos.

| Metric | Calculation | Result |
|---|---:|---:|
| Accuracy on decided videos | 268 / 306 | **87.58%** |
| Overall accuracy, counting abstentions as incorrect | 268 / 422 | **63.51%** |
| Coverage | 306 / 422 | **72.51%** |
| ROC-AUC on all validation scores, including abstentions | 422 videos | **0.892818** |

#### Validation confusion matrix

| Actual class | REAL | FAKE | LOW CONFIDENCE | Total |
|---|---:|---:|---:|---:|
| Real | 129 | 17 | 59 | 205 |
| Fake | 21 | 139 | 57 | 217 |
| **Total** | **150** | **156** | **116** | **422** |

This evaluation used cached appearance embeddings and the unchanged 50/50
blend. Scores below 0.20 yielded REAL and scores above 0.50 yielded FAKE.
The model abstained on scores from 0.20 through 0.50 or when the encoder
scores differed by more than 0.55. Live uploads can also trigger abstention
when pulse coherence is unavailable. The cached evaluation excludes that check.

On the separate DFDC sample, ROC-AUC was 0.775. The ten-clip upload check
yielded five correct calls, one confident error and four abstentions.
See the [combined gate report](sandbox/COMBINED.md) for individual results.

### Earlier models and submitted version

| Experiment | Result |
|---|---|
| rPPG ensemble, validation AUC | 0.535 (CNN 0.531, feature head 0.525) |
| rPPG ensemble, previously recorded locked test | AUC 0.592, accuracy 53.4%, F1 0.659 |
| Original FF++/RTFS validation, 244 videos | X-CLIP 0.9547, MoonViT 0.9147, 55/45 blend **0.9652** |
| FF++ training to RTFS validation | X-CLIP 0.8942, MoonViT 0.8246, blend **0.8801** |
| RTFS training to FF++ validation | X-CLIP 0.7512, MoonViT 0.6553, blend **0.7518** |
| Original blend on Celeb-DF v2 before adaptation | 0.7553 AUC |
| Earlier X-CLIP + rPPG CNN, screen replay | 1/5 fakes flagged, 5/5 reals correct |
| Earlier X-CLIP + rPPG CNN, original files | 0/5 fakes flagged, 5/5 reals correct |
| Retrained appearance model, binary rule before abstention | **4/5 fakes flagged, 4/5 reals correct** |
| Docker with abstention, same ten uploads | **3/5 fakes flagged, 3/5 reals correct**, 3 abstentions, 1 false positive |

The CPU Docker check used the Chrome upload form once per file. Fake
files 1, 3 and 5 were flagged. Files 2 and 4 received LOW CONFIDENCE.
Real files 2, 3 and 4 were classified REAL. Real 5 received LOW CONFIDENCE.
Real 1 remained a confident false positive (0.8905). A simulated Chrome
webcam returned LOW CONFIDENCE with no appearance score. The health check
reported both status OK and appearance assets ready. These are small
demonstration checks. CPU scores can vary slightly from the earlier GPU
run. See [Docker scores](sandbox/demo_check.json).

**Audit verdict.** The 0.9652 AUC reflects in-distribution discrimination
with a substantial risk of dataset shortcuts. We found no shared source
groups, FF++ participant IDs, duplicate crop stacks or label mismatches.
Removing 14 overlapping RTFS donor-photo IDs from training reduced pooled
AUC only to 0.9638. Every RTFS real used H.264 and every fake used HEVC.
Format metadata alone scored 1.0000 on RTFS and 0.9253 on pooled validation.
The encoders only receive pixels, so these probes show a confound without
proving how much the models used it. Cross-source transfer was asymmetric.

### Earlier appearance model before DFDC

We excluded the official Celeb-DF test list and all nine identities in
the five reserved fakes from adaptation. We matched each synthetic video
to its real source, separated both donor and source identities, removed
the 14 overlapping RTFS training examples and gave every crop the same
resize and JPEG treatment. A low-level RTFS crop probe fell from 0.7161
to 0.6318 AUC. Some compression cues remain.

Frozen encoders supplied features for heads trained on 1,578 videos,
including 244 matched Celeb-DF pairs. The 422 validation videos selected
equal weights for X-CLIP logistic regression and the MoonViT MLP. The
decision threshold of 0.420839 maximized validation balanced accuracy.

| Validation source | Videos | ROC AUC | Fakes flagged | Reals correct |
|---|---:|---:|---:|---:|
| FF++ c23 | 115 | 0.8496 | 39/56 | 50/59 |
| RTFS-10k | 129 | 0.9508 | 57/72 | 51/57 |
| FF++ and RTFS pooled | 244 | **0.9079** | 96/128 | 101/116 |
| Celeb-DF v2 | 178 | **0.9419** | 86/89 | 66/89 |
| All three pooled | 422 | **0.9060** | 182/217 | 167/205 |

The one-shot check missed original fake 4 (0.4162) and flagged real 1
(0.8926). The cutoff was fixed before scoring. The ten files were known
from earlier demonstrations. No benchmark test data were used for this
audit or adaptation. Validation selected the model, so its AUC is a
selection result. The 89-90% accuracy target remains unverified.

[Audit and reproduction](sandbox/TRANSFER.md) | [Head and blend scores](sandbox/rescue.json) | [Ten-file scores](sandbox/rescue_check.json)

![Mean spectral PPG maps REAL vs FAKE](results/gate_mean_maps.png)

*Averaged spectral PPG maps (787 real / 788 fake videos) and their
difference: the classes share the same 1/f-shaped spectrum with no cardiac
ridge separating them - the root cause of the rPPG results.*

### DFDC transfer and adaptation

**The DFDC heads are live.** The separate official Kaggle training sample
has 77 real and 323 fake videos. Neither model trained on those files.
The new model improved sample AUC by 0.0511 but missed the earlier 0.80
target. Its combined validation AUC dropped by 0.0113.

| Evaluation | Earlier heads | Submitted DFDC heads |
|---|---:|---:|
| Kaggle sample AUC, 400 videos | 0.7198 | **0.7709** |
| Chunk 01 held-out AUC, 22 original groups | 0.7314 | **0.9814** |
| Celeb-DF validation AUC | 0.9419 | 0.9316 |
| FF++ and RTFS validation AUC | 0.9079 | 0.8950 |
| Combined validation AUC, 422 videos | 0.9060 | 0.8948 |
| Ten clips, binary decisions (fakes / reals correct) | 4/5 and 4/5 | **3/5 and 4/5** |
| Ten clips, with abstention (fakes / reals correct) | 3/5 and 3/5 | 3/5 and 3/5 |

Chunk 01 contained only 108 real originals and 1,591 fakes. We paired
each original with one randomly selected fake (seed 42). The split kept
both members of each pair together. Of 86 training pairs, one fake lacked
usable face crops. The new heads used 171 additional videos and 1,578
from the prior training set. All 22 held-out pairs had usable crops.
The sample and chunk had no shared filenames, original groups, exact
video hashes or normalized crop stacks.

We scored the earlier heads first, then refit the same logistic and MLP
heads on frozen embeddings. The original 422 validation videos selected
equal weights and a Youden threshold of 0.499635. We reused the same
held-out vectors for one before/after comparison. This small, single-chunk
holdout informed the deployment decision. It cannot establish performance
on the full DFDC benchmark.

The DFDC model passed the DFDC improvement and Celeb-DF 0.90 requirements.
It failed the four-per-class demo requirement even before abstention.
Its one offline check used saved normalized embeddings for the ten files.
With the 0.20-wide uncertainty band, three clips received LOW CONFIDENCE
and real 1 remained a false positive. No model was retuned on these files.
See [offline scores and validation grid](sandbox/dfdc_results.json).

### Live Docker upload check

Chrome submitted only five original synthetic files and five real phone
files through the upload form. No screen recordings were used. The
strongest correct examples were **source_fake_5** (0.9933 fake score)
and **real_2** (0.0018 fake score). These examples were selected after
scoring. They illustrate the UI and do not estimate general accuracy.

| File number | Original fake score | Verdict | Real phone score | Verdict |
|---|---:|---|---:|---|
| 1 | 0.8902 | FAKE | 0.8863 | FAKE (incorrect) |
| 2 | 0.4367 | LOW CONFIDENCE | 0.0018 | REAL |
| 3 | 0.6182 | FAKE | 0.0156 | REAL |
| 4 | 0.4044 | LOW CONFIDENCE | 0.0305 | REAL |
| 5 | 0.9933 | FAKE | 0.4312 | LOW CONFIDENCE |

[Docker measurements](sandbox/dfdc_uploads.json) include supporting pulse scores.

## Limitations

- Video only; image/text modules are roadmap items.
- The appearance model samples up to three face windows. Short clips may
  need resampling for supporting rPPG analysis.
- rPPG is fragile under video-call compression and motion.
- Only 12 identities contribute to Celeb-DF validation. The retrained
  model can misclassify genuine files. No replay accuracy is claimed.
- The upload demo has no live capture mode or screen-replay accuracy claim.

## Setup

This repository distributes **code only**. Dataset videos and trained
checkpoints are not included: the appearance heads and the rPPG CNN were
fitted on FaceForensics++, Celeb-DF v2, RTFS-10k and DFDC material, whose
terms restrict use to non-commercial research and prohibit distributing
derived data. See [NOTICE](NOTICE) and the [Data contract](#data-contract)
for dataset details.

### Public model assets (MIT)

Run from the repository root:

```sh
python sandbox/fetch.py
```

It checks the MIT model cards and downloads X-CLIP, MoonViT and YuNet into
`sandbox/cache` (about 1.62 GB), verifying pinned SHA-256 hashes and reusing
existing files. The Docker build also downloads the MediaPipe landmarker.

### Bring your own dataset and checkpoints

1. Obtain FF++/RTFS-10k/Celeb-DF/DFDC under your own agreements and place
   the videos where your manifest points. RTFS-10k is CC BY-SA 4.0; the
   other datasets are non-commercial research only.
2. Build a manifest and the caches:
   - PPG maps: `python tools/extract_all.py --manifests data/manifest_ffpp.csv data/manifest_rtfs.csv --data-root <datasets> --workers 4`
   - CAN frame clips: `python tools/extract_frames.py --workers 4`
3. Train the pulse models (checkpoints are written locally and ignored by Git):
   - `python train.py --manifest data/manifest.csv --cache cache --out model/best.pt --epochs 40 --batch 32 --lr 1e-3`
   - `python train_can.py --manifest data/manifest.csv --frames cache/frames --out model/can_best.pt --epochs 40`
4. Fit the appearance heads with [rescue_fit.py](sandbox/rescue_fit.py),
   [dfdc_compare.py](sandbox/dfdc_compare.py) and [nfi_fit.py](sandbox/nfi_fit.py),
   then place `xclip.npz`, `moon.npz` and `recipe.json` in
   `sandbox/cache/combined/` (or assemble them with
   `python sandbox/prepare_demo.py --dfdc <your-bundle>`).
5. Run the API/UI:

```sh
uvicorn backend.main:app --host 127.0.0.1 --port 8013
```

`/health` reports `appearance_ready`. Without appearance heads, uploads
return HTTP 503 with `{"detail":"Appearance assets missing"}`. Without the
rPPG checkpoint, pulse evidence is unavailable and the response is
`LOW CONFIDENCE` with a message, rather than a fabricated score. Compose is
optional: `docker compose up -d --build` after placing your heads under the
read-only model mount.

## Data contract

`data/manifest.csv`: `video_id,path,label,manipulation,group_id,split,fps,n_frames`
- label 0 real / 1 fake; split 70/15/15 by `group_id`, seed 42, assigned once.

`cache/ppg/<version>/<video_id>.npz`: `maps` float16 `[n,1,128,64]`,
`waveforms` float32 `[3,T]`, `coherence`, plus per-ROI coherence and
(version `chrom256-v2`) raw amplitude statistics.

Datasets: FaceForensics++ c23, RTFS-10k (CC BY-SA 4.0), Celeb-DF v2
(identity-separated adaptation). The new experiments keep dataset files,
caches, encoder weights, fitted heads, trained checkpoints and gated links
out of Git.

## Team Gradient Zero

- Soumalya Saha - GitHub [@SoumalyaSaha](https://github.com/SoumalyaSaha)
- Syed Wahidhul Haque - GitHub [@ayandevofficial](https://github.com/ayandevofficial)
- Aditya Kumar Ghosh - GitHub [@nonchalant-akg](https://github.com/nonchalant-akg)

## Acknowledgements

- **Microsoft** for X-CLIP ([microsoft/xclip-base-patch32](https://huggingface.co/microsoft/xclip-base-patch32), MIT) - the video-encoder half of our appearance ensemble, and a generous open release of a strong video-language backbone.
- **Moonshot AI** for MoonViT-SO-400M (MIT) - a compact, surprisingly capable vision encoder ([technical report](https://arxiv.org/pdf/2504.07491)) that gave us a second, independent view of the same faces.
- **Meta** for the DFDC dataset - the diverse, adversarially generated fakes that taught us how quickly a detector can be fooled and how much honesty a benchmark demands.
- **The FakeCatcher authors** (Ciftci, Demir and Yin, [arXiv 1901.02212](https://arxiv.org/abs/1901.02212)) for the rPPG idea - the beautiful, stubborn premise that a heartbeat is harder to fake than a face.
- **The FaceForensics++, Celeb-DF v2 and RTFS-10k creators** - for carefully built, licensed benchmarks that let small teams like ours measure something real instead of guessing.

## Citation

```bibtex
@software{missingheartbeat2026,
  author = {Saha, Soumalya and Haque, Syed Wahidhul and Ghosh, Aditya Kumar},
  title = {MissingHeartbeat: Deepfake Detection via rPPG Heartbeat
           Signals and a Frozen Vision-Encoder Ensemble},
  year = {2026},
  url = {https://github.com/SoumalyaSaha/MissingHeartbeat},
  note = {DOOMSNIGHT, GDG on Campus NSEC, PS-12}
}
```

## Licence

MIT (see [LICENSE](LICENSE)). Third-party attribution:
[NOTICE](NOTICE) and [sandbox/ATTRIBUTION.md](sandbox/ATTRIBUTION.md).
