# MissingHeartbeat

**PS-12, Tier 3 - Multimodal Misinformation & Deepfake Detection (video module)**
DOOMSNIGHT, GDG on Campus NSEC.

> AI can fake a face. It cannot fake a heartbeat.

![MissingHeartbeat UI](frontend/screenshots/docker_ui.png)

Uploaded videos are classified by two frozen appearance encoders with
locally trained heads. The app also estimates pulse through remote
photoplethysmography (rPPG). Webcam mode shows supporting pulse evidence
when available and always reports **LOW CONFIDENCE**.

---

## Architecture

![MissingHeartbeat system architecture showing rPPG, X-CLIP and MoonViT](docs/MissingHeartbeat%20architecture%20final.jpg)

*The diagram shows the original 55/45 validation experiment. The upload
demo uses the retrained 50/50 appearance model.
MediaPipe tracks pulse regions and YuNet supplies the appearance crops.
Source groups were separate, but the audit below found reused donor photos.*

```
data/       manifest builders, subset selection, download scripts
ppg/        landmarks.py  face tracking (MediaPipe Tasks FaceLandmarker)
            extract.py    ROIs, CHROM/POS, 0.7-3 Hz bandpass, 256-frame
                          window -> 128x64 spectral map, versioned npz cache
model/      cnn.py        small CNN on PPG maps (286k-618k params)
            features.py   rPPG features + logistic head
            can.py        CAN-style raw+difference attention net (ours)
train.py    Adam + weight decay, BCEWithLogits, early stop on val AUC,
            overfit-gap stop, best-val checkpoint only
evaluate.py video-level acc/AUC/F1/confusion, threshold + ensemble weight
            from validation only
backend/    FastAPI: POST /analyze, GET /live, GET /health; serves frontend
frontend/   plain HTML/JS, no build step: upload + webcam, all states
sandbox/    frozen encoders, preprocessing, experiments and deployment setup
Dockerfile  python:3.11-slim, CPU-only inference
```

Uploads use the mean of the X-CLIP logistic and MoonViT MLP scores.
The API returns this raw score in `verdict_score` and `prob_fake`.
The validation Youden cutoff is 0.420839. Centering the original
0.20-wide uncertainty band on that cutoff gives **REAL below 0.320839**,
**FAKE above 0.520839** and **LOW CONFIDENCE** in between or without
a usable face. Scores are model outputs, not calibrated probabilities.
The rPPG CNN score, coherence, pulse traces and maps are supporting
evidence only. Webcam requests use `source=webcam` and skip both encoders.

## Results (all measured)

**Demo scope.** The upload model was approved for demonstration despite
one confident false positive in an earlier ten-file check. The same
validation cutoff was independently reproduced on 422 videos. No
threshold or weights were fitted to the ten demonstration files.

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

### Retrained appearance model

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

**The deployed 50/50 upload model stays in place.** Its ROC AUC on
the separate [official Kaggle sample results](sandbox/dfdc_interim.json)
was **0.7198** (77 real, 323 fake). The sample was used only to measure
transfer. The full training archive came from a manual download of
chunk 01 after the competition CLI returned 404 for the chunk ZIPs.

| Evaluation | Deployed heads | DFDC candidate |
|---|---:|---:|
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

We scored the deployed heads first, then refit the same logistic and MLP
heads on frozen embeddings. The original 422 validation videos selected
equal weights and a Youden threshold of 0.499635. We reused the same
held-out vectors for one before/after comparison. This small, single-chunk
holdout informed the deployment decision. It cannot establish performance
on the full DFDC benchmark.

The candidate passed the DFDC improvement and Celeb-DF 0.90 requirements.
It failed the four-per-class demo requirement even before abstention.
Its one offline check used saved normalized embeddings for the ten files.
With the 0.20-wide uncertainty band, three clips received LOW CONFIDENCE
and real 1 remained a false positive. No model was retuned on these files.
See [candidate scores and validation grid](sandbox/dfdc_results.json).

## Limitations

- Video only; image/text modules are roadmap items.
- The appearance model samples up to three face windows. Short clips may
  need resampling for supporting rPPG analysis.
- rPPG is fragile under video-call compression and motion.
- Only 12 identities contribute to Celeb-DF validation. The retrained
  model can misclassify genuine files. No replay accuracy is claimed.
- Webcam verdicts stay LOW CONFIDENCE; live screen-replay accuracy is not
  claimed.

## Setup

Use Python 3.11 at the repository root. The prepared submission machine
already has the local assets. Start it with `docker compose up -d --build`
and open http://localhost:8000. Check that `/health` reports
`appearance_ready: true`. CPU inference loads both encoders on first
upload. A cold upload can take tens of seconds.

### First run on a new machine

1. Follow the Python environment in [sandbox/RESULTS.md](sandbox/RESULTS.md).
   Run `python sandbox/fetch.py` with network access. It checks MIT model
   cards and downloads X-CLIP, MoonViT and YuNet into `sandbox/cache`
   (about 1.62 GB). It verifies pinned weight and code hashes and reuses
   existing files. The Docker build downloads the MediaPipe landmarker.
2. Supply the two private fitted heads `xclip_lr1.npz` and `moon_mlp.npz`
   in `sandbox/cache/rescue/`. They are not included in Git or downloaded
   by fetch.py. To regenerate them, follow the [training and audit
   protocol](sandbox/TRANSFER.md) with authorized local data and CUDA.
3. Run `python sandbox/prepare_demo.py` to assemble the isolated runtime
   files in `models/appearance`. Add `--check-validation` when the local
   validation embeddings are present. The script hard-links encoder
   weights where possible, otherwise copies them. Compose mounts this
   directory read-only. Crops and training data are excluded from the image.
4. Run `docker compose up -d --build`. Runtime uses local assets only.
   If the heads are absent, uploads report HTTP 503. The existing rPPG
   checkpoint is used for supporting evidence.

## Data contract

`data/manifest.csv`: `video_id,path,label,manipulation,group_id,split,fps,n_frames`
- label 0 real / 1 fake; split 70/15/15 by `group_id`, seed 42, assigned once.

`cache/ppg/<version>/<video_id>.npz`: `maps` float16 `[n,1,128,64]`,
`waveforms` float32 `[3,T]`, `coherence`, plus per-ROI coherence and
(version `chrom256-v2`) raw amplitude statistics.

Datasets: FaceForensics++ c23, RTFS-10k (CC BY-SA 4.0), Celeb-DF v2
(identity-separated adaptation). The new experiments keep dataset files,
caches, encoder weights, fitted heads and gated links out of Git.

## Team

- Soumalya Saha - GitHub [@SoumalyaSaha](https://github.com/SoumalyaSaha)
- Teammate 2 - contact to be confirmed
- Teammate 3 - contact to be confirmed

## Licence

MIT (see [LICENSE](LICENSE)). Third-party attribution:
[NOTICE](NOTICE) and [sandbox/ATTRIBUTION.md](sandbox/ATTRIBUTION.md).
