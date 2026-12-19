# Calibration study — validation only

**Branch:** `experiment/calibration` (base `master` @ `9b01bcd`)
**Scope:** no changes to `master`, the deployed model, the backend, or the
locked FF++/RTFS test split. All selection uses the FF++/RTFS validation
split, the Celeb-DF validation identities, and the public DFDC 400-file
sample. The camera and demo clips (20 files across two held-out checks)
are never used for selection; they only check a finished operating point.

**Definitions.** For a score `p`, threshold `t` and abstain half-band `b`,
a clip is *confident* when `|p - t| > b`; otherwise it abstains (LOW
CONFIDENCE). *Confident errors* are wrong labels among confident clips.
Because the DFDC sample is 323 fake / 77 real, the selection metric is the
class-balanced error rate

```
BER = 0.5 * (confident FN / all fakes + confident FP / all reals)
```

with raw error counts and per-class counts reported alongside it.

---

## TL;DR

| Item | Measured |
|---|---|
| Deployed heads, FF++/RTFS val AUC | **0.9130** (FF++ 0.864, RTFS 0.953) |
| Deployed heads, Celeb-DF val AUC | **0.9316** |
| Deployed heads, DFDC sample-400 AUC | **0.7709** |
| Shipped operating point (w 0.50, t 0.4996, band ±0.10) | 202 confident errors, coverage 82.2%, BER 0.1997 |
| Best at 80% coverage (w 0.45, t 0.20, band ±0.15) | **125 confident errors (−38%)**, BER **0.1649** |
| Stress test (12 clips × recompress / downscale / crop) | AUC 0.917 → 0.778 / 0.806 / 0.944; coverage 0.92 → 0.67–0.75; rec80 errors 2/12 → 2 / 2 / 1 |
| NFI text-to-video corpus | **not accessible**; no local copy or verified endpoint |
| Proxy retrain with the available generative domain (Celeb-DF) | 422-video AUC 0.8531 → **0.8980**; 822-video AUC 0.7546 → **0.7924** |
| Follow-up held-out check, 10 clips excl. `real_1` (§6.1) | shipped 6/1/3; conservative 6/1/3; rec80 8/2/0 (extra confident FP `real_5`); `real_1` is a confident FP at all three |
| Follow-up pulse measurement (§6.2) | **0/10 measurable**; extraction succeeded on all 10 |
| Owner-recorded clips (§7) | pulse **0/2 measurable** (SNR −4.16 / −4.93 dB); conservative verdict **REAL / REAL** (p 0.021 / 0.002) |
| Second owner-recorded check, 1080p pair (§8) | pulse **0/2 measurable** (coherence 0.182 / 0.230, SNR −6.58 / −4.42 dB); conservative verdicts **FAKE / LOW CONFIDENCE**; lower pair means than the 4K pair |
| Live-camera BPM test script (§9) | fixed 20 s raw webcam capture in memory (no recording/encoding); same CHROM gate; live retry tracked 301/301 samples at 100% ROI coverage, coherence 0.247, SNR −6.69 dB → BPM **not measurable** |
| Disagreement gate on 822 validation videos (§10) | 0.25 gate: confident errors **164 → 129** (−35, −21.3%), coverage **0.815 → 0.639**; sweep 0.35 / 0.45 / 0.55 all below the 0.75 coverage floor (0.706 / 0.725 / 0.736), lowest FP 19 at 0.35 → no eligible recommendation; no owner-clip tuning |

The deployed heads are good rankers (AUC 0.91 / 0.93 / 0.77) but the shipped
threshold is badly placed: it calls 52 FF++/RTFS fakes and 131 DFDC fakes
confident REAL. Lowering the threshold to 0.20 and widening the abstain band
removes most of those errors at the same 80% coverage. The cost is more
confident false positives on Celeb-DF reals (32/89 at the 80% point).

---

## 1. Per-dataset AUC and confident errors

### 1.1 Deployed heads (`models/appearance`, w = 0.50, t = 0.4996, band ±0.10)

| Dataset | n | AUC | Coverage | Confident | Errors | Errors/100 | Fake missed | Real flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FF++/RTFS val | 244 | 0.9130 | 0.81 | 198 | 53 | 21.72 | 52 | 1 |
| — FF++ | 115 | 0.8641 | | | | | | |
| — RTFS | 129 | 0.9530 | | | | | | |
| Celeb-DF v2 val | 178 | 0.9316 | 0.82 | 146 | 13 | 7.30 | 4 | 9 |
| DFDC sample-400 | 400 | 0.7709 | 0.83 | 332 | 136 | 34.00 | 131 | 5 |

### 1.2 Frozen FF++/RTFS-only heads (`sandbox/cache/*_head.npz`, w = 0.55, t = 0.50, band ±0.10)

| Dataset | n | AUC | Coverage | Confident | Errors | Errors/100 | Fake missed | Real flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FF++/RTFS val | 244 | **0.9652** | 0.86 | 211 | 14 | 5.74 | 11 | 3 |
| — FF++ | 115 | 0.9134 | | | | | | |
| — RTFS | 129 | 0.9976 | | | | | | |
| Celeb-DF v2 val | 178 | 0.7114 | 0.70 | 124 | 47 | 26.40 | 4 | 43 |
| DFDC sample-400 | 400 | 0.6913 | 0.72 | 290 | 123 | 30.75 | 118 | 5 |

The 0.9652 headline is real but **in-distribution**: the same heads fall to
0.711 on Celeb-DF and 0.691 on DFDC. The DFDC-adapted deployed heads trade a
little FF++/RTFS AUC (0.9652 → 0.9130) for a large Celeb-DF gain (0.711 →
0.932) and a DFDC gain (0.691 → 0.771).

---

## 2. Operating-point search (weight, threshold, abstain band)

Grid: X-CLIP weight `w ∈ {0, 0.05, …, 1}`, threshold `t ∈ {0.05, …, 0.95}`,
band `b ∈ {0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30}`.
Pooled selection set: 822 videos (244 FF++/RTFS + 178 Celeb-DF + 400 DFDC).
Objective: minimise pooled BER subject to coverage ≥ target; raw errors and
per-dataset BER break ties. Camera/demo clips are **not** in the grid.

### 2.1 Selected points (deployed heads)

| Coverage target | w | t | band | Coverage | Confident | Errors | BER | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 0.45 | 0.20 | 0.15 | 0.800 | 658 | **125** | **0.1649** | 67 | 58 |
| 0.85 | 0.35 | 0.16 | 0.10 | 0.850 | 699 | 139 | 0.1846 | 73 | 66 |
| 0.90 | 0.50 | 0.28 | 0.10 | 0.903 | 742 | 177 | 0.2071 | 126 | 51 |
| 0.95 | 0.20 | 0.20 | 0.02 | 0.953 | 783 | 191 | 0.2302 | 128 | 63 |

Per-dataset breakdown at the 0.80 point:

| Dataset | Coverage | Errors | BER | FN | FP |
|---|---:|---:|---:|---:|---:|
| FF++/RTFS val | 0.803 | 22 | 0.0900 | 12 | 10 |
| Celeb-DF v2 val | 0.860 | 33 | 0.1854 | 1 | 32 |
| DFDC sample-400 | 0.772 | 70 | 0.1875 | 54 | 16 |

### 2.2 Shipped point vs candidates

| Setting | w | t | band | Coverage | Errors | BER | Demo coverage | Demo errors | Demo FN | Demo FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped | 0.50 | 0.4996 | 0.10 | 0.822 | 202 | 0.1997 | 0.80 | 1 | 0 | 1 |
| **rec80** | **0.45** | **0.20** | **0.15** | **0.800** | **125** | **0.1649** | 0.90 | 2 | 0 | 2 |
| rec85 | 0.35 | 0.16 | 0.10 | 0.850 | 139 | 0.1846 | 1.00 | 2 | 0 | 2 |
| mid | 0.50 | 0.35 | 0.15 | 0.815 | 164 | 0.1781 | 0.70 | 1 | 0 | 1 |
| conservative | 0.50 | 0.35 | 0.20 | 0.734 | 140 | 0.1474 | 0.70 | 1 | 0 | 1 |

“Demo” is the ten held-out files in `sandbox/demo_check.json` (five
Celeb-DF originals + five real phone recordings) scored by the deployed
model. At `rec80` all five originals are confidently FAKE, two of five real
clips are confidently FAKE (`real_1` at 0.890, `real_5` at 0.371), and one
abstains. The shipped point flags one real clip and abstains on two fakes.
(`demo_check.json` is an earlier scoring artifact; its per-clip scores differ
from the newer `camera_appearance.json` used in §2.4, so the two checks are
reported separately and neither is mixed into validation.)

### 2.3 Leave-one-dataset-out stability (coverage target 0.80)

| Held out | Selected on the other two | Held coverage | Held errors | Held BER | FN | FP |
|---|---|---|---:|---:|---:|---:|---:|
| FF++/RTFS | w 0.55, t 0.41, band 0.15 | 0.791 | 44 | 0.1727 | 42 | 2 |
| Celeb-DF | w 0.70, t 0.06, band 0.05 | 0.854 | 50 | **0.2809** | 0 | 50 |
| DFDC | w 0.65, t 0.21, band 0.15 | 0.757 | 76 | 0.1819 | 63 | 13 |

The selected threshold is **not** stable across domains: holding out
Celeb-DF produces a threshold that flags 50/89 reals. A single global
threshold is a compromise; the wide band is what keeps it usable.

### 2.4 Held-out camera / replay check (never used for selection)

`D:/heartbeat/results/camera_appearance.json` holds appearance scores for ten
phone recordings: five real (`real_1..5`) and five recaptured screen fakes
(`fake_1..5`). `original_vs_replay.json` holds the five original fake clips
those recordings were made from. **Provenance note (added with §6):** these
two artifacts were written by `sandbox/camera_score.py` using the frozen
FF++/RTFS `xclip_head.npz` plus the 55/45 appearance+rPPG blend — **not** the
deployed appearance heads. The fresh deployed-head scores for the exact
follow-up files are in §6.1 and supersede this section for operating-point
decisions. Here the stored `p_appearance` is treated as the score at
w = 0.50; candidate thresholds/bands are applied to it directly and the
other candidate weights (≤ 0.05 away) are approximated. Only clips within
0.05 of a boundary could flip (notably `fake_2` at 0.259, 0.001 below the
`rec85` boundary of 0.26); no conclusion below depends on such a clip.

| Setting | Recordings coverage | Recordings errors | Recordings TP / FN / FP | Originals errors | Originals TP / FN | Originals abstained |
|---|---:|---:|---:|---:|---:|---:|
| shipped | 10/10 | 4 | 1 / 4 / 0 | 3 | 1 / 3 | 1 |
| **rec80** | 9/10 | 3 | 1 / 3 / 0 | 1 | 2 / 1 | 2 |
| rec85 | 9/10 | 3 | 1 / 3 / 0 | 1 | 3 / 1 | 1 |
| mid | 9/10 | 3 | 1 / 3 / 0 | 1 | 1 / 1 | 3 |

Under this older artifact, no real phone recording is confidently FAKE at
any candidate (all five score ≤ 0.022). The failure is on the fake side: the
recaptured screen videos score 0.794, 0.259, 0.002, 0.032, 0.015, so at
`rec80` only `fake_1` is flagged, `fake_2` abstains, and `fake_3..5` are
confidently cleared. Their originals score 0.250, 0.029, 0.324, 0.600,
0.489. Re-encoding through a phone screen destroys the synthesis trace the
appearance head relies on; this is not fixable by moving the threshold (it
would take t < 0.03, which would flag the real clips). The rPPG branch does
not rescue these clips either: its probability is ~0.54 for every real and
fake recording. **For the deployed appearance heads on the exact follow-up
files (real_1..5, source_fake_1..5), see §6.1 — the scores there are very
different and are the ones to use.**

---

## 3. Stress test: recompression, downscale, centre crop

Protocol: 12 held-out validation videos (3 each of FF++ real, FF++ fake,
RTFS real, RTFS fake) × three transforms, plus the original cached
embeddings. Transforms use `imageio-ffmpeg`:

| Variant | Operation |
|---|---|
| `recompress` | H.264, CRF 35, `-preset veryfast`, audio dropped |
| `downscale` | half width/height (`scale=trunc(iw/4)*2:…`), H.264 CRF 23 |
| `crop` | centre 70% of width and height, H.264 CRF 23 |

Metrics use the deployed heads; `rec80` = w 0.45, t 0.20, band 0.15.

{{STRESS_TABLE}}

{{STRESS_NOTES}}

---

## 4. Generative / text-to-video (NFI)

**NFI corpus:** not accessible from this machine. There is no local NFI
directory, no NFI entry in the HuggingFace dataset cache, and no verified
public endpoint was available. No synthetic NFI numbers are claimed.

**Local generative clips.** Only one local clip has an asserted synthetic
origin: the clip supplied in the brief whose filename is a literal
text-to-video prompt. Two further files from
`C:/Users/soumalyasaha/Downloads` were scored for traceability, but their
provenance is unverified (no generator metadata, no manifest, no tool or
model tag; one filename is merely the file's SHA-256). They are marked
**unverified (excluded)** in the table, are not counted as synthetic clips,
and support no claim. See `results/calibration/PROVENANCE.md` for exact
paths, sizes, durations, resolutions, codecs, hashes and the evidence
assessment.

{{GEN_TABLE}}

The asserted-synthetic clip lands deep in the REAL region: **p@rec80 =
0.00002** at `rec80` (X-CLIP 4.39e-5, MoonViT 1.52e-6; FF++/RTFS blend
0.0042), so it is confidently REAL at every operating point considered. No
threshold that keeps the phone recordings in §2.4 real can catch it — that
would require `t < 0.03`, which flags every real clip there (all ≤ 0.022).
This is a model/domain failure, not a calibration failure: the heads were
trained on face-swap/re-enactment fakes, not video generators. The two
unverified files happen to score 0.283 (abstain) and 0.001 (REAL); those
scores are recorded for traceability only and are **excluded from all
claims**.

`p@rec80` is the recommended blend (w = 0.45, threshold 0.20); X-CLIP and
MoonViT are the deployed-head probabilities behind it. `p_ff_rtfs` is the
frozen FF++/RTFS-only blend (w = 0.55). Short clips (<243 frames) cannot
produce an rPPG window, so `p_rPPG` is empty for them. Exact provenance
fields and per-file evidence are in `PROVENANCE.md` / `provenance.json`.

**Proxy retrain.** The closest available generative domain is Celeb-DF v2
synthesis (paired identities, train/val disjoint). Fixed recipes on the same
selection set (422 FF++/RTFS + Celeb-DF; 822 with the DFDC sample):

| Training data | FF++/RTFS AUC | Celeb-DF AUC | DFDC AUC | 422 AUC | 822 AUC |
|---|---:|---:|---:|---:|---:|
| FF++/RTFS only | 0.9652 | 0.7114 | 0.6913 | 0.8531 | 0.7546 |
| FF++/RTFS + Celeb-DF train | 0.9331 | **0.9419** | 0.7198 | **0.8980** | 0.7924 |
| FF++/RTFS + DFDC part01 train (deployed) | 0.9130 | 0.9316 | **0.7709** | 0.8809 | **0.8309** |

Adding a generative domain raises combined validation AUC by +0.04 (422) to
+0.08 (822), but the gain is domain-specific: Celeb-DF adaptation is best on
Celeb-DF and slightly worse on DFDC than DFDC adaptation, and every adapted
recipe gives up 0.03–0.05 FF++/RTFS AUC. This is evidence that generative
data helps; it is **not** evidence about Sora/Runway/Kling, which were not
available.

---

## 5. Recommendation

**For the stated objective (minimum confident errors at 80% coverage):**

```
w = 0.45, threshold = 0.20, band = ±0.15
```

Measured: coverage 80.0%, 125 confident errors (vs 202 shipped, −38%),
BER 0.1649 (vs 0.1997), FF++/RTFS BER 0.090, Celeb-DF BER 0.185,
DFDC BER 0.188. On the ten held-out demo files: 5/5 fakes confidently
flagged, 2/5 reals confidently flagged, 1 abstain. On the ten held-out phone
recordings from the older artifact: 5/5 reals cleared, 1/5 recaptured fakes
flagged, 3/5 confident misses, 1 abstain; on the five originals only 2/5
flagged (see §2.4; the fresh deployed-head check is §6.1).

**If real-person false positives matter more than fake recall:**

```
w = 0.50, threshold = 0.35, band = ±0.15
```

Measured: coverage 81.5%, 164 errors, BER 0.1781; held-out demo 3/5 fakes
flagged, 1/5 reals flagged, 3 abstain. This is a strict improvement over the
shipped point on validation BER without changing the demo false-positive
count.

**Follow-up held-out check (§6.1, fresh deployed-head scores):** on the 10
follow-up clips excluding `real_1`, the shipped point and the conservative
point both give **6 correct / 1 confident-wrong / 3 abstain**; rec80 gives
**8 / 2 / 0** and turns phone real `real_5` from abstain into a confident
false positive. The low-light laptop clip `real_1` is a **confident false
positive at all three points** (p = 0.886 at w 0.50, 0.898 at w 0.45; X-CLIP
0.774 and MoonViT 0.999 both call it fake). Conservative is therefore still
the safer point for an unseen real phone clip, but it does not fix
`real_1` — that score is wrong before any threshold is applied.

**Generative clips are a model/domain failure, not a calibration failure.**
With the deployed pipeline the single asserted-synthetic local clip scores
**0.0018 at w 0.50 / 0.0017 at w 0.45** (§6.1), effectively tied with real
phone clip `real_2` (0.0018 / 0.0019) and far below `real_3` (0.016), so any
threshold low enough to flag it would flag real phone clips too — it is not
separable from `real_2`. (The
0.00002/0.004 numbers in §4 came from the stress worker path, which skipped
`normalized.normalize`; both are far inside REAL.) **Do not** lower the
threshold for it. Two other local Downloads files were scored (0.283 abstain
and 0.001 REAL) but their provenance is unverified, so they are excluded from
all claims — see `PROVENANCE.md`. The honest fix is training on the target
generator; the proxy retrain in §4 shows that adding a synthetic domain
raises combined validation AUC (0.853 → 0.898 on the 422 set), but NFI
itself was unavailable so no claim is made about Sora/Runway/Kling.

---

## 6. Follow-up: held-out conservative point and pulse measurement

Added after the initial report. Only the exact files named in the follow-up
brief were opened; no folder was scanned for new clips. These clips are
held-out checks and were not used to tune any threshold.

### 6.1 Conservative operating point check

Three fixed points, no tuning on these clips:

| Point | w | threshold | band | FAKE if | REAL if |
|---|---:|---:|---:|---|---|
| shipped | 0.50 | 0.499635 | ±0.10 | p > 0.599635 | p < 0.399635 |
| conservative | 0.50 | 0.35 | ±0.15 | p > 0.50 | p < 0.20 |
| rec80 | 0.45 | 0.20 | ±0.15 | p > 0.35 | p < 0.05 |

Scores are recomputed fresh with the deployed appearance pipeline
(`crops.face_crops` → `normalized.normalize` → `backend.appearance.vectors` →
deployed `xclip.npz`/`moon.npz`). Shipped and conservative use p at
w = 0.50; rec80 uses p at w = 0.45.
`D:/generate a video of a indian man 257661 aki.mp4` is the single
asserted-synthetic clip from §4. `real_1` (`real_1.mp4`, 1280×720, 15 fps,
10.4 s, low-light laptop) is reported separately from the phone reals.

{{FOLLOWUP_CONSERVATIVE}}

{{FOLLOWUP_CONSERVATIVE_NOTES}}

### 6.2 Pulse measurement (not classification)

Measurement only: the rPPG CNN probability is not computed or used as a
verdict. All frames are decoded (scaled to width ≤ 640 px), the face is
tracked with the repository MediaPipe tracker (detect every 2nd frame,
smoothed ROI rectangles), and mean skin-masked RGB (YCrCb gate) is sampled
per frame in the forehead and left/right cheek ROIs. Each ROI trace is
normalised, band-passed at 0.7–3.5 Hz (3rd-order zero-phase Butterworth),
and projected with CHROM; the projection is
`X − αY`, `X = 3R − 2G`, `Y = 1.5R + G − 1.5B`,
`α = std(X)/std(Y)`. **Coherence** is the mean Pearson r of the forehead
CHROM waveform against the two cheeks; **pulse-band SNR** is
10·log10(peak-band power / rest-of-band power) on the ROI-averaged
periodogram (`nfft` 32768), with peak band `f_peak ± max(0.10 Hz, 2/T)`.
Pre-declared measurability gate: coherence ≥ 0.30 **and** SNR ≥ 0 dB
(`good`: coherence ≥ 0.50 and SNR ≥ 6 dB). A BPM estimate is reported only
for clips that pass the gate; otherwise BPM is **not measurable** and no
number is given. Estimator self-test (`sandbox/calibration/pulse_sanity.py`,
synthetic RGB only): an injected 72 BPM pulse is recovered at 72.3 BPM
(coherence 0.659, SNR 4.02 dB); 78 BPM in an 8 s window is recovered at
78.2 BPM (coherence 0.824, SNR 9.55 dB); pure noise is rejected (coherence
0.082, SNR −6.74 dB). The gate is therefore not vacuous.

{{FOLLOWUP_PULSE}}

{{FOLLOWUP_PULSE_NOTES}}

---

## 7. Owner-recorded final BPM check

Two owner-recorded real clips, labelled only by filename; no lighting
attribution is inferred. Only these paths were opened:

- `D:/VID20261219070208.mp4`
- `D:/VID20261219070501.mp4`

Pulse measurement uses exactly the pre-declared gate from §6.2 (CHROM,
forehead + left/right cheek, 0.7–3.5 Hz, coherence ≥ 0.30 and SNR ≥ 0 dB);
no gate or threshold was changed. Appearance scoring recomputes embeddings
fresh with the deployed pipeline (`crops.face_crops` → `normalized.normalize`
→ `backend.appearance.vectors` → deployed `xclip.npz`/`moon.npz`) and reports
the conservative point (w = 0.50, t = 0.35, band ±0.15: FAKE > 0.50,
REAL < 0.20, else LOW CONFIDENCE).

{{OWNER_CLIPS}}

{{OWNER_CLIPS_NOTES}}

---

## 8. Second owner-recorded pair (1080p) and 4-clip comparison

Two further owner-recorded real clips (label 0), labelled only by filename; no
lighting or device attribution beyond the recorded source resolution is
inferred. Only these paths were opened:

- `D:/VID20261219071336.mp4`
- `D:/VID20261219071420.mp4`

Pulse measurement uses the identical pre-declared gate from §6.2 (CHROM,
forehead + left/right cheek, 0.7–3.5 Hz, coherence ≥ 0.30 and SNR ≥ 0 dB); no
gate or threshold was changed or tuned. Appearance scoring uses the deployed
pipeline at the conservative point (w = 0.50, t = 0.35, band ±0.15:
FAKE > 0.50, REAL < 0.20, else LOW CONFIDENCE).

{{OWNER_1080_CLIPS}}

{{OWNER_1080_NOTES}}

### 8.1 Four-clip comparison: 4K pair (§7) vs 1080p pair

{{OWNER_COMPARISON}}

{{OWNER_COMPARISON_NOTES}}

---

## 9. Live-camera BPM test script

`sandbox/calibration/live_camera_bpm.py` measures BPM from **raw webcam
frames** without recording or encoding to disk. It captures a fixed 20 s
window into memory, downscales frames only in memory to ≤640 px width (same
640-wide preprocessing cap as §6.2), tracks the face with the repository
MediaPipe tracker, samples forehead + left/right cheek skin-masked RGB, and
applies the identical pre-declared CHROM gate: 0.7–3.5 Hz band, coherence
≥ 0.30 and pulse-band SNR ≥ 0 dB. It prints coherence, pulse-band SNR and a
BPM estimate only if the gate passes; otherwise it prints
`bpm: not measurable` (and `coherence: not measurable` / `snr_db: not
measurable` if ROI extraction fails). No frames or videos are written, no
encoder is called, and the rPPG CNN is not used.

Exact command (run from any directory; the pinned venv has the required
packages):

```powershell
D:\venv_calibration\Scripts\python.exe D:\heartbeat_calibration\sandbox\calibration\live_camera_bpm.py
```

Optional flags: append `--camera 1` for a non-default webcam index, and
`--preview 10` (default) shows a live framing countdown window before the
fixed 20 s capture; preview frames are discarded and never enter the measured
window. The script was syntax-checked and its measurement gate was exercised
on synthetic RGB in memory (recovering 72.1 BPM at coherence 0.625 and SNR
4.45 dB). No threshold or gate was changed, and the 20 s window is fixed.

**Live capture runs (owner in front of laptop camera, 2026-12-19; default
camera index 0):**

1. **First run (no preview countdown):** 601 frames over 19.95 s at 30.07
   effective fps, 640×480. Only 219/301 tracking samples succeeded (MediaPipe
   215, Haar fallback 4, missing 82), leaving ROI coverage at 72.7% / 74.9% /
   75.7% (forehead / left cheek / right cheek) — all below the 85% validity
   gate. No ROI was valid, so coherence, SNR and BPM were **not measurable**.
2. **Retry with 10 s preview countdown:** 602 frames over 19.98 s at 30.08
   effective fps, 640×480; frames held in memory only, no recording or
   encoding written. Tracking succeeded on **301/301 samples** (MediaPipe 300,
   Haar fallback 1), and ROI coverage was **100% / 100% / 100%** (forehead /
   left cheek / right cheek), all passing the 85% and 0.4 s-gap validity gate.
   **Gate coherence: 0.2474** (threshold ≥ 0.30; pairwise forehead–left cheek
   0.2145, forehead–right cheek 0.2803, left–right 0.3746). **Pulse-band SNR:
   −6.69 dB** (threshold ≥ 0 dB). **BPM: not measurable**; waveform quality:
   not measurable. Both pre-declared gates failed (coherence 0.247 < 0.30 and
   SNR −6.69 dB < 0 dB), so no BPM estimate is reported. This is a valid
   tracking capture whose pulse waveform did not pass the gate, not evidence
   of absent pulse.

---

## 10. Disagreement gate on cached validation embeddings

Validation-only check on the pooled **822** validation videos (FF++/RTFS val
244, Celeb-DF v2 val 178, DFDC sample-400) using the deployed heads and the
conservative operating point (w = 0.50, threshold = 0.35, band ±0.15). The
pre-specified gate forces LOW CONFIDENCE when
`|p_XCLIP − p_MoonViT| > 0.25`; predictions and thresholds are otherwise
unchanged. No owner clips (§7–§8) were used to select or evaluate this gate,
and 0.25 was not tuned.

{{DISAGREEMENT_TABLE}}

{{DISAGREEMENT_NOTES}}

### Disagreement-threshold sweep (0.35 / 0.45 / 0.55)

Follow-up validation-only sweep on the same pooled **822** validation videos
with the same deployed heads and conservative point (w = 0.50, t = 0.35,
band ±0.15), forcing LOW CONFIDENCE when
`|p_XCLIP − p_MoonViT| > threshold` for threshold 0.35, 0.45 and 0.55. The
stated selection rule is coverage ≥ 0.75 followed by lowest FP. No owner
clips were read, scored, or used to choose or evaluate these thresholds.

{{DISAGREEMENT_SWEEP_TABLE}}

{{DISAGREEMENT_SWEEP_NOTES}}

---

## Reproduce

```bash
# from the worktree root
python sandbox/calibration/per_dataset.py      # Task 1
python sandbox/calibration/search.py           # Task 2
python sandbox/calibration/candidates.py       # candidate comparison
python sandbox/calibration/camera_eval.py      # held-out camera check
python sandbox/calibration/retrain_proxy.py    # Task 4 proxy
python sandbox/calibration/prepare_stress.py   # Task 3 prepare
# 3 workers (CPU; MoonViT needs transformers 4.57.6, as pinned in Docker)
D:/venv_calibration/Scripts/python.exe sandbox/calibration/worker.py 0 3
D:/venv_calibration/Scripts/python.exe sandbox/calibration/worker.py 1 3
D:/venv_calibration/Scripts/python.exe sandbox/calibration/worker.py 2 3
python sandbox/calibration/stress_report.py    # Task 3 + generative JSON
# follow-up (section 6): CPU only; MoonViT needs the pinned transformers venv
D:/venv_calibration/Scripts/python.exe sandbox/calibration/conservative_check.py
python sandbox/calibration/pulse.py            # pulse measurement only
python sandbox/calibration/pulse_sanity.py     # estimator self-test (synthetic)
D:/venv_calibration/Scripts/python.exe sandbox/calibration/owner_check.py  # §7 clips
D:/venv_calibration/Scripts/python.exe sandbox/calibration/owner_check.py --batch 1080p  # §8 clips
python sandbox/calibration/live_camera_bpm.py  # §9 live webcam (owner-run; writes nothing)
python sandbox/calibration/disagreement_gate.py  # §10 validation disagreement gate
python sandbox/calibration/fill_report.py      # render REPORT.md
```

`results/calibration/*.json` hold the raw numbers; `artifacts/` (videos,
embeddings, rPPG caches) is gitignored. The locked test split was not read.
