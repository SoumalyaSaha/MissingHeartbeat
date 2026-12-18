# MissingHeartbeat

**PS-12, Tier 3 - Multimodal Misinformation & Deepfake Detection (video module)**
DOOMSNIGHT, GDG on Campus NSEC.

> AI can fake a face. It cannot fake a heartbeat.

![MissingHeartbeat UI](frontend/screenshots/docker_ui.png)

rPPG (remote photoplethysmography) deepfake detection: track the face,
measure the subtle colour changes caused by blood flow, and classify the
resulting spectral PPG maps as REAL or FAKE. An appearance branch
(frozen X-CLIP + MoonViT) is evaluated alongside it.

---

## Architecture

![MissingHeartbeat system architecture showing rPPG, X-CLIP and MoonViT](docs/MissingHeartbeat%20architecture%20final.jpg)

*The diagram shows the original 55/45 validation experiment. The demo
uses the rPPG CNN. The later 50/50 appearance model remains offline.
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
sandbox/    appearance experiment (frozen X-CLIP / MoonViT), not shipped
Dockerfile  python:3.11-slim, CPU-only inference
```

The demo estimates pulse from facial colour changes, filters the signal
to 0.7-3 Hz and scores spectral maps with a CNN. It reports LOW CONFIDENCE
for probabilities from 0.4 through 0.6 or coherence below 0.08.

## Results (all measured)

**Deployment decision: keep the current demo.** The retrained appearance
model cleared the Celeb-DF validation requirement and flagged four of five
original fakes. It falsely flagged one of five real videos. Deployment
required all five reals to stay REAL.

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
| Retrained X-CLIP + MoonViT, original files | **4/5 fakes flagged, 4/5 reals correct** |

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

## Limitations

- Video only; image/text modules are roadmap items.
- First verdict after ~243 frames; short clips are resampled to 30 fps.
- rPPG is fragile under video-call compression and motion.
- Only 12 identities contribute to Celeb-DF validation. The retrained
  appearance model failed the real-file gate and has no replay claim.
- Webcam verdicts stay LOW CONFIDENCE; live screen-replay accuracy is not
  claimed.

## Setup

Docker (one command):

```bash
docker compose up
# or
docker build -t missingheartbeat . && docker run -p 8000:8000 missingheartbeat
```

Open http://localhost:8000.

Local:

```bash
pip install -r requirements.txt
# after obtaining dataset access:
python data/build_ffpp_manifest.py
python data/build_manifest.py --dataset-dir dataset
python data/combine_manifest.py
python tools/extract_all.py --workers 6
python train.py --augment
python evaluate.py --split val
```

The face-landmarker model is downloaded into `models/` automatically by the
Dockerfile.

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
