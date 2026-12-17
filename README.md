# MissingHeartbeat

**Problem (PS-12, Tier 3, DOOMSNIGHT):** multimodal misinformation and
deepfake detection. This repo implements the **video module**.

**Idea (FakeCatcher, Ciftci/Demir/Yin, arXiv:1901.02212):** AI can fake a
face, but it cannot fake a consistent heartbeat. We track the face,
extract remote photoplethysmography (rPPG) from subtle skin-colour changes
and classify the resulting spectral PPG maps as REAL or FAKE.

## Architecture

```
data/       manifest builders, subset selection, download scripts
ppg/        landmarks.py  face tracking (MediaPipe Tasks FaceLandmarker)
            extract.py    ROIs, POS chrominance, 0.7-4 Hz bandpass,
                          128-frame segments -> 128x64 spectral maps, npz cache
model/      cnn.py        small CNN + coherence baseline
train.py    Adam, BCEWithLogits, batch 32, <=40 epochs, early stop on val AUC
evaluate.py video-level acc/AUC/F1/confusion, threshold on validation only
backend/    FastAPI: POST /analyze, GET /live, GET /health; serves frontend
frontend/   plain HTML/JS (no build step): upload + webcam tabs
Dockerfile  python:3.11-slim, CPU-only inference
```

## Data contract

`data/manifest.csv` (one row per video):
`video_id,path,label,manipulation,group_id,split,fps,n_frames`
- label: 0 real, 1 fake
- split 70/15/15 by `group_id`, seed 42, assigned once; no group crosses splits.

PPG cache `cache/ppg/<video_id>.npz`:
- `maps`: float16 `[n_segments, 1, 128, 64]`
- `waveforms`: float32 `[3, 128]` (forehead / left cheek / right cheek, best segment)
- `coherence`: float, mean pairwise waveform correlation

## Dataset

- **FaceForensics++ c23** (primary): 400 real originals + 400 fakes
  (Deepfakes, Face2Face, FaceSwap, NeuralTextures). c23 compression only:
  heavier compression destroys the PPG signal. Access is form-gated;
  download links are not in this repo.
- **RTFS-10k** (kontur-ai/rtfs-10k, CC BY-SA 4.0, Hugging Face): extra
  real/fake clips (inswapper, uniface).
- **Celeb-DF v2** (cross-dataset test only): official test list subset,
  never mixed into training identities.

Dataset videos and caches are never committed.

## Setup

```bash
pip install -r requirements.txt
# download datasets (needs your own access), then:
python data/build_ffpp_manifest.py
python data/build_manifest.py --dataset-dir dataset
python data/combine_manifest.py
python tools/extract_all.py --workers 4
python train.py
python evaluate.py --split test
```

Docker demo:

```bash
docker compose up
# or
docker build -t missingheartbeat . && docker run -p 8000:8000 missingheartbeat
```

Open http://localhost:8000.

## Results

Measured numbers (filled after the final locked test run) are in
[`results/runs.md`](results/runs.md) and `results/metrics.json`.
Gate 1 (PPG smoke test): mean waveform coherence real 0.264 vs fake 0.202
on 20 videos.

## Limitations

- Video only; the image/text modules of PS-12 are roadmap items.
- First verdict after ~128 frames (~4.3 s at 30 fps).
- Backdrop datasets contain two face-swap generators; generalisation to
  other generators is unproven.
- Live screen-replay accuracy is lower until measured.
- rPPG is sensitive to lighting and motion; low-confidence output is shown
  when signal quality is poor.

## Team

- SubQ / MissingHeartbeat team (contacts to be added).
