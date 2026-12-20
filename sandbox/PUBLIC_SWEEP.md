# Public validation sweep and fresh RTFS evaluation

**Failed.** Decided accuracy was 0.52 percentage points below target and
coverage was 1.68 points below target. No setup or publication.

Reproduced the public fit from 82d886e once (626 training rows, seed 42,
338 per class after resampling). The original validation blend yielded
0.9582101320717524 ROC-AUC on 146 rows. Saved local head parameters were
checked against pipeline predictions. See [provenance](PUBLIC_EDITION.md).
No private research features, FakeAVCeleb or old test scores used for selection.

Run public_refit.py once, public_prepare.py, public_sweep.py, public_fresh.py
and public_once.py in order with the local public caches. The last step
creates an exclusive marker before test scoring. Local parameters, predictions,
manifest and temporary logs are ignored under sandbox/cache/public_v2.

## Selection

On RTFS validation, maximize decided accuracy with coverage at least
72.51% and at most 10.20% confident REAL on Pika validation. Ties favor
coverage, fewer Pika errors, then distance to the original point. X-CLIP
weight 0 to 1 by .05, disagreement cutoff .05 to 1 by .05, REAL cutoff
.01 to .50 and FAKE cutoff .50 to .99 by .01 with lower strictly below upper.
Missing coherence forces abstention. Seven missing RTFS validation records
were measured before selection.

Locked 35% X-CLIP, 65% MoonViT. REAL below .03, FAKE above .50, otherwise
LOW. Gap above .95 also abstains. Equivalent center .265, half-width .235.

| Validation truth | REAL | FAKE | LOW |
|---|---:|---:|---:|
| RTFS real |42|1|14|
| RTFS fake |3|49|17|
| NFI Pika fake |1|8|11|

RTFS 91/95 correct (95.79%), coverage 95/126 (75.40%). Pika confident REAL
1/20 (5%). Pika was used for selection, so this is not a fresh NFI result.

## Fresh test

Seed 42, 120 distinct target IDs and 120 distinct donors, one real and one
swap per target. Zero target, donor or filename overlap with all 800 prior
RTFS manifest rows. Each subgroup includes its 60 paired real controls.

| Domain | Correct | FP | FN | LOW | Decided accuracy | Coverage | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| InSwapper |77|7|3|33|77/87|87/120|.879167|
| UniFace |71|7|5|37|71/83|83/120|.875833|
| Total |148|14|8|70|148/170|170/240|.876319|

Real rows yielded 75 REAL, 14 FAKE, 31 LOW. Fake rows yielded 8 REAL,
73 FAKE, 39 LOW. Decided accuracy 87.06%, balanced decided accuracy 87.20%,
overall and balanced overall 61.67%, coverage 70.83%. 69 scores in the band,
two disagreements, two missing pulse readings (one missing-only). These
overlap. All 240 produced face embeddings, no temporary videos remain.
