# MissingHeartbeat

**Problem (PS-12, Tier 3, DOOMSNIGHT):** multimodal misinformation and
deepfake detection. This repo implements the **video module**.

**Idea (FakeCatcher, Ciftci/Demir/Yin, arXiv:1901.02212):** AI can fake a
face, but it cannot fake a consistent heartbeat. We track the face, extract
remote photoplethysmography (rPPG) from subtle skin-colour changes and
classify the resulting spectral PPG maps as REAL or FAKE.

![MissingHeartbeat UI served by the Docker demo](frontend/screenshots/docker_ui.png)

*The demo UI as served by the Docker container (idle state, no mock badge).*

![LOW CONFIDENCE state](frontend/screenshots/desktop_low.png)

*The LOW CONFIDENCE state, rendered in mock mode with the documented
`?mock=low` response - it shows the UI behaviour, not a measured
classification.*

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

![Mean spectral PPG maps, REAL vs FAKE](results/gate_mean_maps.png)

*Averaged spectral PPG maps over the cached dataset (787 real / 788 fake
videos) and their difference: the two classes share the same 1/f-shaped
spectrum, with no cardiac ridge separating them.*

**Camera check:** 5 real + 5 fake clips (friends' WhatsApp-compressed clips
included), coherence real mean 0.318 vs fake 0.357 - no separation - and
CNN `p_fake` ~0.54 for every clip. Both the coherence calibration and the
head fine-tune on 3 real + 3 fake clips failed their held-out checks and
were discarded. The demo therefore abstains with LOW CONFIDENCE rather
than claiming a verdict.

**Raw amplitude features:** the extraction normalizes away amplitude
(DC removal at `ppg/extract.py` and a per-ROI z-score), and the original
cache held none of it. Raw per-ROI std/range/pulse-band power were added to
the `chrom256-v2` cache and to the feature head: validation AUC 0.508 with
them vs 0.494 without (same cache). The +0.014 does not clearly beat 0.535,
so they were not accepted.

**Appearance sandbox** (merged branch `sandbox/frozen-appearance`,
`sandbox/ATTRIBUTION.md`): frozen X-CLIP + MoonViT embeddings with linear
heads reached dataset validation AUC **0.9652** (X-CLIP 0.955, MoonViT 0.915,
55/45 ensemble with the rPPG head). On the 10 camera clips the same X-CLIP
head scored AUC 0.84 (55/45 ensemble 0.76), labelling 5/5 real correctly but
only 1/5 fakes. Because the camera results are not sane, the 55/45 ensemble
was **not** wired as the primary verdict; the demo keeps the rPPG verdict
with the LOW CONFIDENCE band. The sandbox weights are not shipped in the
Docker image.


Everything is logged in `results/loop_log.json` and `results/runs.md`.

### Camera check (10 clips: 5 real, 5 screen-replay fake)

Coherence and CNN probability per clip (same extraction as the backend):

| clip | label | p_fake | coherence |
|---|---|---|---|
| real_1 / real_2 | REAL | 0.55 / 0.55 | 0.228 / 0.088 |
| real_3 / real_4 (WhatsApp) | REAL | 0.54 / 0.55 | 0.374 / 0.659 |
| real_5 (held out) | REAL | 0.54 | 0.243 |
| fake_1 / fake_2 | FAKE | 0.55 / 0.54 | 0.542 / 0.252 |
| fake_3 / fake_4 | FAKE | 0.54 / 0.55 | 0.158 / 0.492 |
| fake_5 (held out) | FAKE | 0.55 | 0.339 |

The CNN probability is ~0.54 for every clip and coherence does not
separate real from fake (real mean 0.318, fake mean 0.357). A logistic
blend calibrated on 8 clips (real_1-4, fake_1-4) gives dev AUC 0.75
in-sample, but leave-one-out accuracy is 37.5% and the held-out pair
(real_5, fake_5) is classified 0/2 with AUC 0.0 - i.e. the calibration
does not generalise. WhatsApp clips (real_3/4) are heavily compressed and
were both left at LOW CONFIDENCE (no false FAKE). Reported as measured;
the camera path is not reliable yet.

**Rollback:** because the calibration failed its held-out check, it is no
longer the primary verdict. The demo verdict is the model probability with
a LOW CONFIDENCE band (0.4-0.6, or coherence < 0.08); the calibrated score
is returned only as an informational `camera_calibration_score` field.

**Head-only fine-tune experiment:** the CNN backbone was frozen and the
head trained on real_1-3 + fake_1-3 only, with LR chosen by
leave-one-clip-out (both 1e-4 and 3e-5 reached LOCO accuracy 0.50 at
epochs 8 and 11). On the untouched held-out clips it scored 2/4
(real_4 and real_5 judged FAKE, fake_4/5 correct) with dataset validation
AUC 0.528 (baseline 0.531, drop 0.003). The held-out criterion (>= 3/4)
failed, so the fine-tuned head was discarded and the baseline model kept.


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

- Soumalya Saha - GitHub [@SoumalyaSaha](https://github.com/SoumalyaSaha)
- Teammate 2 - contact to be confirmed
- Teammate 3 - contact to be confirmed

· PS-12, DOOMSNIGHT (GDG on Campus NSEC).

## Licence

MIT (see `LICENSE`); third-party attribution in `NOTICE`.
