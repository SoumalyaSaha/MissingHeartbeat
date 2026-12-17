# MissingHeartbeat

**Problem (PS-12, Tier 3, DOOMSNIGHT):** multimodal misinformation and
deepfake detection. This repo implements the **video module**.

**Idea (FakeCatcher, Ciftci/Demir/Yin, arXiv:1901.02212):** AI can fake a
face, but it cannot fake a consistent heartbeat. We track the face, extract
remote photoplethysmography (rPPG) from subtle skin-colour changes and
classify the resulting spectral PPG maps as REAL or FAKE.

## Architecture

```
data/       manifest builders, subset selection, download scripts
ppg/        landmarks.py  face tracking (MediaPipe Tasks FaceLandmarker)
            extract.py    ROIs, CHROM chrominance, 0.7-3 Hz bandpass,
                          256-frame centred window -> 128x64 spectral map,
                          versioned npz cache (chrom256-v1)
model/      cnn.py        small CNN on PPG maps
            features.py   hand-crafted rPPG features + logistic head
            can.py        CAN-style raw+difference attention net (ours)
train.py    Adam + weight decay, BCEWithLogits, class weighting,
            early stop on val AUC, overfit-gap stop, best-val checkpoint
evaluate.py video-level acc/AUC/F1/confusion, threshold on validation only,
            ensemble weight on validation only
backend/    FastAPI: POST /analyze, GET /live, GET /health; serves frontend
frontend/   plain HTML/JS (no build step): upload + webcam tabs, all states
Dockerfile  python:3.11-slim, CPU-only inference
```

## Data contract

`data/manifest.csv` (one row per video):
`video_id,path,label,manipulation,group_id,split,fps,n_frames`
- label: 0 real, 1 fake
- split 70/15/15 by `group_id`, seed 42, assigned once; no group crosses
  splits. FF++ groups are connected identity components of the swap pairs.
- Frozen after quarantine: 1600 videos, train 1104 / val 244 / test 252.

PPG cache `cache/ppg/chrom256-v1/<video_id>.npz`:
- `maps`: float16 `[1, 1, 128, 64]`
- `waveforms`: float32 `[3, 256]` (forehead / left cheek / right cheek)
- `coherence`, `roi_coherence`, `valid_frames`, `fps`, `method`

## Dataset

- **FaceForensics++ c23** (primary): 400 real originals + 400 fakes
  (Deepfakes, Face2Face, FaceSwap, NeuralTextures). c23 only: heavier
  compression destroys the PPG signal. Access is form-gated; links are
  not in this repo.
- **RTFS-10k** (kontur-ai/rtfs-10k, CC BY-SA 4.0): 400 real + 400 fake
  (inswapper/uniface), with four exposed source groups quarantined.
- **Celeb-DF v2**: cross-dataset subset prepared (`tools/prep_celebdf.py`),
  never mixed into training identities.

Dataset videos and caches are never committed.

## Setup

```bash
pip install -r requirements.txt
# after obtaining dataset access:
python data/build_ffpp_manifest.py
python data/build_manifest.py --dataset-dir dataset
python data/combine_manifest.py
python tools/extract_all.py --workers 6
python train.py --augment
python evaluate.py --split val
python evaluate.py --split test     # once, at freeze
```

Docker demo:

```bash
docker compose up
# or
docker build -t missingheartbeat . && docker run -p 8000:8000 missingheartbeat
```

Open http://localhost:8000.

## Results (measured)

Locked test split, evaluated once (n = 247 cached videos; threshold and
ensemble weight chosen on validation only):

| model | accuracy | AUC | F1 |
|---|---|---|---|
| CNN on PPG maps | 52.6% | 0.532 | 0.690 |
| rPPG feature head (logistic) | 55.9% | 0.596 | 0.520 |
| ensemble (CNN + head) | 53.4% | 0.592 | 0.659 |

Validation: CNN AUC 0.531, feature head 0.525, ensemble 0.535.

**These numbers are far below the 89-90% target.** We report them as
measured. The CNN's confusion matrix is dominated by FAKE predictions
(0 true negatives), so its accuracy tracks the fake prevalence; the
feature head is better balanced but still near chance. The spectral maps of
real and manipulated clips are visually indistinguishable (mean-map figure
in `results/gate_mean_maps.png`): the extracted rPPG signal is dominated by
motion/illumination, not cardiac pulsation, and waveform coherence does not
separate the classes (real 0.19 vs fake 0.21 on the cached subset).
Coherence baseline AUC was 0.566 in Gate 1.

Everything is logged in `results/loop_log.json` and `results/runs.md`.

## Limitations

- Video only; the image/text modules of PS-12 are roadmap items.
- rPPG is weak under the video-call-style compression and motion of these
  datasets; single 256-frame windows give one map per video.
- Backdrop datasets contain two face-swap generators; generalisation to
  other generators is unproven.
- Live screen-replay accuracy is unmeasured; the camera check needs
  recorded clips (see `tools/camera_eval.py`).
- Low-confidence output is shown when coherence is very low or the fake
  probability is near 0.5.

## Team

- MissingHeartbeat team (contacts to be added) · PS-12.

## Licence

MIT (see `LICENSE`); third-party attribution in `NOTICE`.
