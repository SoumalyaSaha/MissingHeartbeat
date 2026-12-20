# Public edition feasibility • FAIL

Local experiment from 27c0c56. No release, checkpoint, installer or threshold search.
The research benchmark is a target on different data. Its 422-video validation
used appearance-only gates. Here the test also requires measured coherence.

## Provenance and separation

* [Kontur.AI RTFS-10k](https://huggingface.co/datasets/kontur-ai/rtfs-10k/tree/83063ae33220e8da968587d4365bd986c7005835)
  and [Netherlands Forensic Institute synthetic portraits](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos/tree/53f07ed31127fa21c2bd7db4e043dd1770f9a921)
  both declare [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  No independent rights clearance inferred for source material.
* public_audit.py matched all retained RTFS rows to videos.csv and the swap CSVs.
  Preserve manifest source groups and prioritize test then validation on donor
  collisions. Excluded 23 training and 3 validation fakes. Zero cross-split
  collisions among 364 source IDs and 357 donor photo IDs. These identifiers
  cannot prove uniqueness of people appearing under unrelated IDs.
* Only normalized RTFS pairs from sandbox/cache/rescue (539 train and 126
  validation, keyed by manifest ID) and 127 NFI pairs from sandbox/cache/nfi
  (numeric indices matching index.json, nfi_embed.py) were reused for public
  evaluation. Both use frozen local encoders via normalized.py, embed.py and
  moon.py. No research heads or other dataset features used in fitting or
  selection. No identical paired embedding hashes across splits.
* public_data.py streamed 109 missing RTFS test files and the 127 NFI files
  individually for test embeddings or pulse availability. RTFS test coherence
  came from the version-checked chrom256-v2 cache. No CNN checkpoint used.
  GPU for extraction and full OpenCV for remaining pulse checks. No temporary
  video retained. Reconstructed RTFS video plus embeddings peak 20,000,300
  bytes from publisher sizes and completed pairs in processing order. Final
  public cache 3,375,329 bytes. No continuous whole-drive peak measurement.
* The prior RTFS raw format audit achieved 1.000 validation AUC (TRANSFER.md).
  All sources undergo 160-square JPEG quality 85 then 224-square RGB decoding
  with three eight-frame windows. Only normalized images enter the encoders.
  Format is constant, window-count AUC 0.500 on RTFS test. Residual pixel
  artifacts may persist. This does not establish codec invariance.

## Fixed protocol

Run public_audit.py, public_data.py and public_gate.py from the repository
root with the local caches. Owner checks additionally use prior locked demo
embeddings and the pulse field of the local upload log. No owner tuning.

| Primary split | RTFS real | RTFS fake | NFI fake | Total |
|---|---:|---:|---:|---:|
| Train |288|251|87|626|
| Validation |57|69|20 Pika|146|
| Test |55|54|20 Runway|129|

The primary fit supplies RTFS and owner predictions. Validation AUC 0.958210.
Separately rotate six NFI folds, always excluding the entire scored generator,
training on the same RTFS training rows and the other five generators.
No held-out RTFS rows enter these rotations. Oversample minority to parity
with seed 42 within each fit (338 per class for primary). Standardized
logistic C=0.1 and 64-unit MLP alpha=1. Equal blend, REAL below .20, FAKE
above .50. Abstain inside the band, above .55 absolute disagreement or
without finite coherence.

## Gate results

RTFS test confusion matrix

| Truth | REAL | FAKE | LOW |
|---|---:|---:|---:|
| Real |47|2|6|
| Fake |11|22|21|

69/82 decided correct (84.15%, fails by 3.43 points), 69/109 overall
(63.30%), 82/109 coverage (75.23%, passes), 27 abstentions, AUC 0.897980.
Balanced accuracy 81.29% decided, 63.10% overall. 16 gap and 20 band
abstentions overlap on 9. No missing pulse. Most likely bottleneck is
weak sensitivity to held-out swaps. Fake recall among decisions was 22/33
versus 47/49 for real. Only 82 decisions, so precision is limited.

| Held-out generator | FAKE | LOW | REAL |
|---|---:|---:|---:|
| KlingAI |11|8|1|
| Luma |11|10|0|
| Pika |6|11|3|
| PixVerse |19|1|0|
| Runway |7|13|0|
| Sora |15|11|0|
| Total |69|54|4|

NFI confident REAL 4/127 (3.15%, passes 10.2% ceiling). 43 missing pulse.
Earlier research used a different band. Raw scores below .40 numbered 8.
Descriptive pool of RTFS and cross-fitted NFI only, not a release criterion:
138/155 decided, 138/236 overall, 155/236 covered, FP 2, FN 15, LOW 81,
AUC 0.955701. No gate pass from pooling.

## Post-fit sanity only

In numerical file order, fake score percentages and verdicts

* Owner VID070208, 070501, 071336, 071420 — 6.13 REAL, 1.58 REAL,
  19.92 REAL, 32.66 LOW.
* Indian-man generated clip — 66.53 LOW.
* Phone reals — 97.51 FAKE, 32.47 LOW, 0.94 REAL, 2.66 REAL, 46.40 LOW.
* Original source fakes — 99.66 FAKE, 59.54 FAKE, 58.33 LOW,
  95.92 FAKE, 52.66 LOW. No screen recordings.
