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

| Variant | n | AUC | mean p REAL | mean p FAKE | rec80 cov | rec80 errors | rec80 BER | rec80 FN / FP | shipped cov | shipped errors | shipped BER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original` | 12 | 0.9167 | 0.071 | 0.415 | 0.917 | 2 | 0.1667 | 1 / 1 | 0.750 | 2 | 0.1667 |
| `recompress` | 12 | 0.7778 | 0.136 | 0.343 | 0.667 | 2 | 0.1667 | 1 / 1 | 0.667 | 3 | 0.2500 |
| `downscale` | 12 | 0.8056 | 0.167 | 0.400 | 0.750 | 2 | 0.1667 | 0 / 2 | 0.667 | 3 | 0.2500 |
| `crop` | 12 | 0.9444 | 0.096 | 0.514 | 0.750 | 1 | 0.0833 | 0 / 1 | 0.667 | 2 | 0.1667 |

- **H.264 CRF 35 recompression**: AUC 0.9167 → 0.7778 (-0.1389); rec80 errors 2 → 2 (+0); coverage 0.917 → 0.667.
- **half-resolution downscale**: AUC 0.9167 → 0.8056 (-0.1111); rec80 errors 2 → 2 (+0); coverage 0.917 → 0.750.
- **centre 70% crop**: AUC 0.9167 → 0.9444 (+0.0278); rec80 errors 2 → 1 (-1); coverage 0.917 → 0.750.

rPPG head on the same clips: `original` n=12 AUC=0.9444; `recompress` n=12 AUC=0.6944; `downscale` n=12 AUC=0.8611; `crop` n=11 AUC=0.7333. Its probabilities only move between ~0.542 and ~0.545 (class means 0.542 vs 0.545 on the originals); the apparent AUC is rank noise near the model's floor, with no usable absolute threshold. The appearance head carries the stress result.

What actually moves: **coverage falls** (0.917 → 0.667 recompressed, 0.750 downscaled/cropped) because the transforms push clips into the abstain band. Recompression and downscale cost 0.14 and 0.11 AUC. On downscale a second real clip crosses the FAKE line (`ff_orig_198` 0.019 → 0.384), while `rtfs_uniface` (the only original false negative) is lifted from 0.405 to 0.435 and becomes a hit; net errors at `rec80` stay 2/12. Recompression keeps 2/12 by swapping which clips fail (uniface 0.405 → 0.025 becomes the miss; neuraltextures 0.239 → 0.454 becomes a hit). Centre crop resolves the uniface miss and gives 1/12. Under the shipped threshold the same transforms add a third error (2 → 3 on recompress and downscale).

Caveat: 12 videos (6 real, 6 fake) is a small sample; one clip moves the error rate by 16.7 points and the AUC by up to 0.08. The direction (coverage loss, slight AUC loss) is more reliable than the exact magnitude, and crop's apparent gain is within sampling noise.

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

| Clip | Label | Face crops | p@rec80 | X-CLIP | MoonViT | p_ff_rtfs | p_rPPG | Verdict @rec80 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `gen_prompt_indian_man` | synthetic (asserted) | 3 | 0.000 | 0.000 | 0.000 | 0.004 | — | REAL |
| `gen_avatar` | **unverified (excluded)** | 3 | 0.283 | 0.000 | 0.515 | 0.443 | — | LOW CONFIDENCE |
| `gen_unknown_hash` | **unverified (excluded)** | 3 | 0.001 | 0.000 | 0.002 | 0.097 | — | REAL |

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

| Clip | Role | p (w 0.50) | p (w 0.45) | Shipped | Conservative | rec80 |
|---|---|---:|---:|---|---|---|
| `real_1` | real - laptop 720p low-light | 0.8863 | 0.8975 | FAKE | FAKE | FAKE |
| `real_2` | real - phone | 0.0018 | 0.0019 | REAL | REAL | REAL |
| `real_3` | real - phone | 0.0156 | 0.0168 | REAL | REAL | REAL |
| `real_4` | real - phone | 0.0305 | 0.0336 | REAL | REAL | REAL |
| `real_5` | real - phone | 0.4312 | 0.4235 | LOW CONFIDENCE | LOW CONFIDENCE | FAKE |
| `source_fake_1` | fake - source original | 0.8902 | 0.8825 | FAKE | FAKE | FAKE |
| `source_fake_2` | fake - source original | 0.4367 | 0.4803 | LOW CONFIDENCE | LOW CONFIDENCE | FAKE |
| `source_fake_3` | fake - source original | 0.6182 | 0.6564 | FAKE | FAKE | FAKE |
| `source_fake_4` | fake - source original | 0.4044 | 0.3703 | LOW CONFIDENCE | LOW CONFIDENCE | FAKE |
| `source_fake_5` | fake - source original | 0.9933 | 0.9937 | FAKE | FAKE | FAKE |
| `gen_prompt_indian_man` | fake - generative (asserted) | 0.0018 | 0.0017 | REAL | REAL | REAL |

| Scope | Point | Correct | Confident-wrong (FN / FP) | Abstain | False positives (confident, listed) |
|---|---|---:|---|---:|---|
| main10 | shipped | 6 | 1 (1 / 0) | 3 | none |
| main10 | conservative | 6 | 1 (1 / 0) | 3 | none |
| main10 | rec80 | 8 | 2 (1 / 1) | 0 | `real_5` |
| laptop_real_1 | shipped | 0 | 1 (0 / 1) | 0 | `real_1` |
| laptop_real_1 | conservative | 0 | 1 (0 / 1) | 0 | `real_1` |
| laptop_real_1 | rec80 | 0 | 1 (0 / 1) | 0 | `real_1` |
| phone_real | shipped | 3 | 0 (0 / 0) | 1 | none |
| phone_real | conservative | 3 | 0 (0 / 0) | 1 | none |
| phone_real | rec80 | 3 | 1 (0 / 1) | 0 | `real_5` |
| source_fakes | shipped | 3 | 0 (0 / 0) | 2 | none |
| source_fakes | conservative | 3 | 0 (0 / 0) | 2 | none |
| source_fakes | rec80 | 5 | 0 (0 / 0) | 0 | none |
| generative | shipped | 0 | 1 (1 / 0) | 0 | none |
| generative | conservative | 0 | 1 (1 / 0) | 0 | none |
| generative | rec80 | 0 | 1 (1 / 0) | 0 | none |
| all11 | shipped | 6 | 2 (1 / 1) | 3 | `real_1` |
| all11 | conservative | 6 | 2 (1 / 1) | 3 | `real_1` |
| all11 | rec80 | 8 | 3 (1 / 2) | 0 | `real_1`, `real_5` |

- **shipped** on the 10 clips excluding `real_1`: 6 correct, 1 confident-wrong, 3 abstain (confident FN 1: `gen_prompt_indian_man`; confident FP 0: none).
- **conservative** on the 10 clips excluding `real_1`: 6 correct, 1 confident-wrong, 3 abstain (confident FN 1: `gen_prompt_indian_man`; confident FP 0: none).
- **rec80** on the 10 clips excluding `real_1`: 8 correct, 2 confident-wrong, 0 abstain (confident FN 1: `gen_prompt_indian_man`; confident FP 1: `real_5`).
- **`real_1` (reported separately; low-light 720p laptop real):** p = 0.8863 at w 0.50 (X-CLIP 0.7737, MoonViT 0.9988), p = 0.8975 at w 0.45 — a confident **false positive at all three points**. Both heads score it fake, MoonViT almost maximally.
- **Conservative → rec80 on these 10 clips:** `real_5` (real) LOW CONFIDENCE → FAKE (confident-wrong); `source_fake_2` (fake) LOW CONFIDENCE → FAKE (correct); `source_fake_4` (fake) LOW CONFIDENCE → FAKE (correct). rec80 removes abstentions and recalls two more source fakes, but turns `real_5` (abstain at shipped/conservative) into a confident false positive; the generative clip is missed at every point.
- **Why these scores differ from §2.4:** the stored `camera_appearance.json` / `original_vs_replay.json` scores came from the frozen FF++/RTFS `xclip_head.npz` + rPPG 55/45 blend (`sandbox/camera_score.py`), not the deployed appearance heads. Fresh deployed-head scores move by >0.05 on: `real_1` 0.0222 → 0.8863; `real_5` 0.0146 → 0.4312; `source_fake_1` 0.2502 → 0.8902; `source_fake_2` 0.0292 → 0.4367; `source_fake_3` 0.3243 → 0.6182; `source_fake_4` 0.5999 → 0.4044; `source_fake_5` 0.4887 → 0.9933. Use the table above.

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

| Clip | Group | Frames / duration (s) | ROI coverage F/L/R | Coherence (forehead-cheeks) | Pulse-band SNR (dB) | BPM | Waveform quality | Gate failed |
|---|---|---:|---|---:|---:|---|---|---|
| `real_2` | phone real | 250 / 16.625 | 100/100/100% | 0.077 | -6.72 | not measurable | not measurable | coherence 0.077 < 0.3; SNR -6.72 dB < 0.0 dB |
| `real_3` | phone real | 429 / 17.225 | 100/100/100% | 0.389 | -1.28 | not measurable | not measurable | SNR -1.28 dB < 0.0 dB |
| `real_4` | phone real | 505 / 16.833 | 100/100/100% | 0.620 | -2.56 | not measurable | not measurable | SNR -2.56 dB < 0.0 dB |
| `real_5` | phone real | 492 / 16.451 | 100/100/100% | 0.247 | -7.54 | not measurable | not measurable | coherence 0.247 < 0.3; SNR -7.54 dB < 0.0 dB |
| `source_fake_1` | source fake (original) | 472 / 15.892 | 100/97/100% | 0.108 | -6.67 | not measurable | not measurable | coherence 0.108 < 0.3; SNR -6.67 dB < 0.0 dB |
| `source_fake_2` | source fake (original) | 458 / 15.267 | 100/100/100% | 0.038 | -6.95 | not measurable | not measurable | coherence 0.038 < 0.3; SNR -6.95 dB < 0.0 dB |
| `source_fake_3` | source fake (original) | 516 / 17.2 | 100/100/100% | 0.191 | -5.26 | not measurable | not measurable | coherence 0.191 < 0.3; SNR -5.26 dB < 0.0 dB |
| `source_fake_4` | source fake (original) | 477 / 15.9 | 100/100/100% | 0.000 | -3.39 | not measurable | not measurable | coherence 0.000 < 0.3; SNR -3.39 dB < 0.0 dB |
| `source_fake_5` | source fake (original) | 475 / 15.833 | 100/100/100% | 0.091 | -6.42 | not measurable | not measurable | coherence 0.091 < 0.3; SNR -6.42 dB < 0.0 dB |
| `gen_prompt_indian_man` | generative (asserted) | 192 / 8.0 | 100/100/100% | 0.090 | -0.56 | not measurable | not measurable | coherence 0.090 < 0.3; SNR -0.56 dB < 0.0 dB |

- **Extraction failed on no clip.** All 10/10 clips were decoded and tracked end-to-end. ROI validity was 100% for every ROI except `source_fake_1` left cheek (96.6%); all are above the 85% coverage and 0.4 s max-gap gates. MediaPipe supplied every tracked detection except 3/258 detections on `source_fake_3`, which used the Haar fallback (all interpolated/smoothed by the repository tracker).
- **Measurable pulse: 0/10 clips.** No clip passed the pre-declared gate, so BPM is **not measurable** for every clip.
- **Phone reals (real_2..5):** `real_4` coherence 0.620, SNR -2.56 dB; `real_3` coherence 0.389, SNR -1.28 dB; `real_5` coherence 0.247, SNR -7.54 dB; `real_2` coherence 0.077, SNR -6.72 dB. The strongest is `real_4` by coherence (0.620) but its pulse-band SNR is -2.56 dB, i.e. the peak band carries less power than the rest of the 0.7–3.5 Hz band; this is a weak/borderline signal, not a measurable pulse.
- **Source fakes (source_fake_1..5):** coherence 0.000–0.191, SNR -3.39 to -6.95 dB. No clip shows a coherent forehead–cheek pulse; none is measurable.
- **Generative clip (`gen_prompt_indian_man`):** coherence 0.090, SNR -0.56 dB over its 8.0 s window (192 frames at 24 fps; frequency resolution 0.125 Hz, peak half-width 0.250 Hz). It fails the coherence gate; no pulse is measurable.
- **Caveats:** one window per clip (15.3–17.2 s; 8.0 s for the generative clip), hand-held compressed phone/source videos, and a single skin-mask gate. `not measurable` means the signal did not pass the pre-declared quality gate in this recording; it is not proof that the person has no pulse. The rPPG CNN probability (≈ 0.542–0.545 for every clip) is neither used nor diagnostic.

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

**Clip metadata**

| Clip | Path | Duration (s) | Source resolution | fps | Frames | Analysis resolution |
|---|---|---:|---|---:|---:|---|
| `VID20261219070208` | `D:\VID20261219070208.mp4` | 24.462 | 2160×3840 | 30.005 | 734 | 640×1138 |
| `VID20261219070501` | `D:\VID20261219070501.mp4` | 21.229 | 2160×3840 | 30.006 | 637 | 640×1138 |

**Pulse measurement (same pre-declared gate as §6.2)**

| Clip | Face tracking | ROI coverage F/L/R | Gate coherence (F–L, F–R mean) | Coherence per ROI: F / L / R | Pairwise correlations F–L / F–R / L–R | Pulse-band SNR (dB) | BPM | Waveform quality |
|---|---|---|---:|---|---|---:|---|---|
| `VID20261219070208` | mediapipe 367 | 100%/100%/100% | 0.307 | 0.307 / 0.173 / 0.294 | 0.186 / 0.428 / 0.160 | -4.16 | not measurable | not measurable |
| `VID20261219070501` | mediapipe 319 | 100%/100%/100% | 0.545 | 0.545 / 0.497 / 0.451 | 0.592 / 0.498 / 0.403 | -4.93 | not measurable | not measurable |

`*` marks an ROI below the 85% coverage / 0.4 s gap validity gate; the gate coherence is the mean over usable forehead–cheek CHROM correlations (forehead–left and forehead–right when both cheeks pass the ROI gate), while the per-ROI column is each ROI's mean correlation with the other valid ROIs. Source videos are portrait 2160×3840; pulse tracking and ROI sampling ran on the 640-wide analysis frames (same 640-wide preprocessing as §6.2).

**Appearance score, conservative point (w = 0.50, t = 0.35, band ±0.15)**

| Clip | Face crops | X-CLIP | MoonViT | p (w 0.50) | Conservative verdict |
|---|---:|---:|---:|---:|---|
| `VID20261219070208` | 3 | 0.012 | 0.030 | 0.021 | REAL |
| `VID20261219070501` | 3 | 0.001 | 0.003 | 0.002 | REAL |

- **`VID20261219070208`:** face tracking 367/367 samples (expected 367 at every 2nd frame; mediapipe 367), ROI validity forehead 100.0% (gap 0.00 s), skin 100.0%; left_cheek 100.0% (gap 0.00 s), skin 99.9%; right_cheek 100.0% (gap 0.00 s), skin 100.0%. Pulse: **not measurable** — SNR -4.16 dB < 0.0 dB; no BPM is reported. Appearance p = 0.021 (X-CLIP 0.012, MoonViT 0.030), conservative verdict **REAL**.
- **`VID20261219070501`:** face tracking 319/319 samples (expected 319 at every 2nd frame; mediapipe 319), ROI validity forehead 100.0% (gap 0.00 s), skin 100.0%; left_cheek 100.0% (gap 0.00 s), skin 99.9%; right_cheek 100.0% (gap 0.00 s), skin 100.0%. Pulse: **not measurable** — SNR -4.93 dB < 0.0 dB; no BPM is reported. Appearance p = 0.002 (X-CLIP 0.001, MoonViT 0.003), conservative verdict **REAL**.
- Labels are filenames only; no artificial/natural-light attribution is inferred. The pulse gate, SNR definition and CHROM/band settings are unchanged from §6.2, and no threshold was tuned on these clips.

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

**Clip metadata**

| Clip | Path | Duration (s) | Source resolution | fps | Frames | Analysis resolution |
|---|---|---:|---|---:|---:|---|
| `VID20261219071336` | `D:\VID20261219071336.mp4` | 25.729 | 1080×1920 | 30.006 | 772 | 640×1138 |
| `VID20261219071420` | `D:\VID20261219071420.mp4` | 27.928 | 1080×1920 | 29.934 | 836 | 640×1138 |

**Pulse measurement (same pre-declared gate as §6.2)**

| Clip | Face tracking | ROI coverage F/L/R | Gate coherence (F–L, F–R mean) | Coherence per ROI: F / L / R | Pairwise correlations F–L / F–R / L–R | Pulse-band SNR (dB) | BPM | Waveform quality |
|---|---|---|---:|---|---|---:|---|---|
| `VID20261219071336` | mediapipe 386 | 100%/100%/100% | 0.182 | 0.182 / 0.114 / 0.085 | 0.211 / 0.153 / 0.017 | -6.58 | not measurable | not measurable |
| `VID20261219071420` | mediapipe 413, missing 5 | 100%/97%*/100% | 0.230 | 0.230 / excluded / 0.230 | excluded / 0.230 / excluded | -4.42 | not measurable | not measurable |

`*` marks an ROI below the 85% coverage / 0.4 s gap validity gate; the gate coherence is the mean over usable forehead–cheek CHROM correlations (forehead–left and forehead–right when both cheeks pass the ROI gate), while the per-ROI column is each ROI's mean correlation with the other valid ROIs. Source videos are portrait 1080×1920; pulse tracking and ROI sampling ran on the 640-wide analysis frames (same 640-wide preprocessing as §6.2).

**Appearance score, conservative point (w = 0.50, t = 0.35, band ±0.15)**

| Clip | Face crops | X-CLIP | MoonViT | p (w 0.50) | Conservative verdict |
|---|---:|---:|---:|---:|---|
| `VID20261219071336` | 3 | 0.993 | 0.222 | 0.607 | FAKE |
| `VID20261219071420` | 3 | 0.501 | 0.248 | 0.374 | LOW CONFIDENCE |

- **`VID20261219071336`:** face tracking 386/386 samples (expected 386 at every 2nd frame; mediapipe 386), ROI validity forehead 100.0% (gap 0.00 s), skin 100.0%; left_cheek 100.0% (gap 0.00 s), skin 99.8%; right_cheek 100.0% (gap 0.00 s), skin 100.0%. Pulse: **not measurable** — coherence 0.182 < 0.3; SNR -6.58 dB < 0.0 dB; no BPM is reported. Appearance p = 0.607 (X-CLIP 0.993, MoonViT 0.222), conservative verdict **FAKE**.
- **`VID20261219071420`:** face tracking 413/418 samples (expected 418 at every 2nd frame; mediapipe 413, missing 5), ROI validity forehead 99.5% (gap 0.13 s), skin 99.4%; left_cheek 97.1% (gap 0.77 s), skin 97.1%; right_cheek 99.8% (gap 0.03 s), skin 99.5%. Pulse: **not measurable** — coherence 0.230 < 0.3; SNR -4.42 dB < 0.0 dB; no BPM is reported. Appearance p = 0.374 (X-CLIP 0.501, MoonViT 0.248), conservative verdict **LOW CONFIDENCE**.
- **`VID20261219071420` ROI gate:** excluded `left_cheek` (coverage 97.1%, max gap 0.77 s > 0.4 s), so the gate coherence is computed only over the remaining valid forehead–cheek pair(s); excluded ROI coherence is not defined.
- **Verdict vs owner label (all real):** confident false positive (FAKE): `VID20261219071336` p = 0.607; abstain (LOW CONFIDENCE): `VID20261219071420` p = 0.374.
- Labels are filenames only; no artificial/natural-light attribution is inferred. The pulse gate, SNR definition and CHROM/band settings are unchanged from §6.2, and no threshold was tuned on these clips.

### 8.1 Four-clip comparison: 4K pair (§7) vs 1080p pair

| Clip | Pair | Source resolution | Duration (s) | Gate coherence | Per-ROI coherence F / L / R | SNR (dB) | Measurable / BPM | Conservative p / verdict |
|---|---|---|---:|---:|---|---:|---|---|
| `VID20261219070208` | 4K | 2160×3840 | 24.462 | 0.307 | 0.307 / 0.173 / 0.294 | -4.16 | no / not measurable | 0.0212 / **REAL** |
| `VID20261219070501` | 4K | 2160×3840 | 21.229 | 0.545 | 0.545 / 0.497 / 0.451 | -4.93 | no / not measurable | 0.0017 / **REAL** |
| `VID20261219071336` | 1080p | 1080×1920 | 25.729 | 0.182 | 0.182 / 0.114 / 0.085 | -6.58 | no / not measurable | 0.6075 / **FAKE** |
| `VID20261219071420` | 1080p | 1080×1920 | 27.928 | 0.230 | 0.230 / excluded / 0.230 | -4.42 | no / not measurable | 0.3743 / **LOW CONFIDENCE** |

- **Values (4K vs 1080p):** gate coherence 0.307–0.545 vs 0.182–0.230 (mean 0.426 vs 0.206); pulse-band SNR -4.93 to -4.16 dB vs -6.58 to -4.42 dB (mean -4.55 vs -5.50 dB).
- **Does 1080p improve the signal?** On this pair the 1080p clips have **lower mean coherence and lower mean SNR** than the 4K pair. Measurable clips: 4K 0/2, 1080p 0/2.
- **Scope:** these are four separate recordings, two per resolution, not a same-scene resolution-only manipulation; both are downscaled to the same 640×1138 analysis frames. The comparison is descriptive and does not isolate a resolution effect from clip content. The gate is the same pre-declared coherence ≥ 0.30 and SNR ≥ 0 dB used in §6.2–§8, with no tuning.
- **ROI coverage caveat:** `VID20261219071420` (1080p) excluded left_cheek from coherence under the pre-declared ROI gate. For those clips gate coherence uses only the remaining valid pair(s), not all three ROIs.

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

| Validation set | n | Base conf | Base errors (FN / FP) | Base coverage | Gate conf | Gate errors (FN / FP) | Gate coverage | Δ errors | Δ coverage (pp) |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| POOLED (822 validation videos) | 822 | 670 | 164 (133 / 31) | 0.8151 | 525 | 129 (118 / 11) | 0.6387 | -35 | -17.64 |
| FF++/RTFS val | 244 | 200 | 41 (36 / 5) | 0.8197 | 156 | 27 (27 / 0) | 0.6393 | -14 | -18.03 |
| Celeb-DF v2 val | 178 | 148 | 19 (2 / 17) | 0.8315 | 112 | 8 (2 / 6) | 0.6292 | -11 | -20.22 |
| DFDC sample-400 | 400 | 322 | 104 (95 / 9) | 0.8050 | 257 | 94 (89 / 5) | 0.6425 | -10 | -16.25 |

- **Base confirms the reference:** conservative alone (w = 0.50, t = 0.35, band ±0.15) marks 670/822 videos confident: coverage **0.8151**, **164** confident errors (133 FN / 31 FP; BER 0.1781).
- **Adding the disagreement gate (`|p_XCLIP − p_MoonViT| > 0.25` → LOW CONFIDENCE):** 525/822 confident: coverage **0.6387**, **129** confident errors (118 FN / 11 FP; BER 0.1288). That is **35 fewer confident errors (21.3%)** at **17.64 percentage points lower coverage**.
- **Who becomes an abstention:** the gate removes 145 of the 670 base-confident videos (21.6%): 35 errors (15 FN / 20 FP) and 110 correct calls. Across all 822 videos, 272 (33.1%) exceed the 0.25 disagreement threshold, but 127 of those were already abstaining at the conservative point.
- **Error rate among retained confident clips:** 24.6% vs 24.5% base — essentially unchanged. The drop in absolute confident errors is therefore mostly the coverage cost of abstaining on 145 base-confident clips, with both FN and FP counts lower.
- **Per dataset:** errors fall from 41 to 27 (FF++/RTFS val), 19 to 8 (Celeb-DF v2 val), and 104 to 94 (DFDC sample-400); all three datasets lose coverage (table above).
- **Scope:** validation-only check on the fixed 822 cached validation embeddings from `common.datasets()`. The owner clips (§7–§8) were not used to choose or evaluate this gate, and the 0.25 threshold is pre-specified, not tuned.

### Disagreement-threshold sweep (0.35 / 0.45 / 0.55)

Follow-up validation-only sweep on the same pooled **822** validation videos
with the same deployed heads and conservative point (w = 0.50, t = 0.35,
band ±0.15), forcing LOW CONFIDENCE when
`|p_XCLIP − p_MoonViT| > threshold` for threshold 0.35, 0.45 and 0.55. The
stated selection rule is coverage ≥ 0.75 followed by lowest FP. No owner
clips were read, scored, or used to choose or evaluate these thresholds.

| Disagreement threshold | Confident | Coverage | Coverage ≥ 0.75 floor | Errors | FN | FP | Δ errors vs base |
|---|---:|---:|---|---:|---:|---:|---:|
| Conservative alone (no gate) | 670 | 0.8151 | yes | 164 | 133 | 31 | — |
| 0.35 | 580 | 0.7056 | no | 150 | 131 | 19 | -14 |
| 0.45 | 596 | 0.7251 | no | 154 | 133 | 21 | -10 |
| 0.55 | 605 | 0.7360 | no | 155 | 133 | 22 | -9 |

- **Sweep setup:** same pooled 822 validation videos, deployed heads, conservative point (w = 0.50, t = 0.35, band ±0.15); thresholds 0.35 / 0.45 / 0.55. Selection rule: coverage ≥ 0.75, then lowest FP. Validation-only; no owner clips were read or used.
- **Sweep result:** t = 0.35: errors 150 (131 FN / 19 FP), coverage 0.7056; t = 0.45: errors 154 (133 FN / 21 FP), coverage 0.7251; t = 0.55: errors 155 (133 FN / 22 FP), coverage 0.7360.
- **Recommendation: none of 0.35 / 0.45 / 0.55 qualifies.** Every swept point is below coverage 0.75; the highest is 0.55 at 0.7360 (1.40 pp short). The lowest-FP swept point is 0.35 with FP 19 (131 FN, 150 errors), but coverage is only 0.7056 (4.44 pp below the floor). Reaching coverage ≥ 0.75 would require a disagreement threshold above 0.55, which was not in this sweep and is not recommended here.
- **Versus conservative alone:** all three thresholds reduce FP (31 → 19, 21, 22), FN (133 → 131, 133, 133), errors (164 → 150, 154, 155) and coverage (0.8151 → 0.7056, 0.7251, 0.7360). If the floor were relaxed to 0.70, 0.35 would be the lowest-FP swept choice; under the stated 0.75 floor no swept point is eligible.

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
