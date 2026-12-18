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

Data flow: video -> face landmarks -> skin-masked ROI RGB -> CHROM ->
bandpass 0.7-3 Hz -> 128-frame spectral map -> CNN -> fake probability,
blended with a coherence-feature head.

## Results (all measured)

| Experiment | Result |
|---|---|
| Appearance ensemble, dataset validation AUC | **0.9652** |
| X-CLIP alone | 0.9547 |
| MoonViT alone | 0.9147 |
| rPPG ensemble, validation AUC | 0.535 (CNN 0.531, head 0.525) |
| rPPG ensemble, locked test (once) | AUC 0.592, acc 53.4%, F1 0.659 |
| Camera screen-replay (5 real + 5 fake) | 6/10; **fakes 1/5**, reals 5/5 |
| Camera originals (5 Celeb-DF fakes + 5 real files) | **fakes 0/5 flagged**, reals 5/5 |

The appearance numbers are in-distribution validation on FaceForensics++/RTFS.
The camera numbers are out-of-distribution: screen-replay clips are
whitewashed by phone auto-exposure and compressed, and the original
Celeb-DF files come from a generator the appearance model never saw
(per-clip probabilities 0.03-0.60 for the five fakes). The rPPG branch is
near chance throughout (p_fake ~0.54 for every camera clip, coherence real
0.318 vs fake 0.357), so the demo abstains with LOW CONFIDENCE when the
probability is in 0.4-0.6 or coherence is very low.

Honest summary: the pipeline runs end to end and the UI reports the states,
but the 89-90% accuracy target is **not** reached; the best measured
rPPG test AUC is 0.592. The 0.9652 appearance AUC does not transfer to
camera or Celeb-DF inputs, so it is **not** wired as the demo verdict.

![Mean spectral PPG maps REAL vs FAKE](results/gate_mean_maps.png)

*Averaged spectral PPG maps (787 real / 788 fake videos) and their
difference: the classes share the same 1/f-shaped spectrum with no cardiac
ridge separating them - the root cause of the rPPG results.*

## Limitations

- Video only; image/text modules are roadmap items.
- First verdict after ~243 frames; short clips are resampled to 30 fps.
- rPPG is fragile under video-call compression and motion.
- The appearance model was validated in-distribution only and did not
  transfer to camera captures or Celeb-DF originals.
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
(cross-test). Videos, caches, weights and gated links are never committed.

## Team

- Soumalya Saha - GitHub [@SoumalyaSaha](https://github.com/SoumalyaSaha)
- Teammate 2 - contact to be confirmed
- Teammate 3 - contact to be confirmed

## Licence

MIT (see [LICENSE](LICENSE)). Third-party attribution:
[NOTICE](NOTICE) and [sandbox/ATTRIBUTION.md](sandbox/ATTRIBUTION.md).
