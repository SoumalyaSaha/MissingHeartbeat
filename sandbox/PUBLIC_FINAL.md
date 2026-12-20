# Public edition • locked evaluation

Local preview only. No approval to distribute heads. The public-only logistic
and MLP parameters are prepared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The proposed attribution is Team Gradient Zero, MissingHeartbeat public
edition, adapted from [Kontur.AI RTFS-10k](https://huggingface.co/datasets/kontur-ai/rtfs-10k/tree/83063ae33220e8da968587d4365bd986c7005835)
and [Netherlands Forensic Institute synthetic portraits](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos/tree/53f07ed31127fa21c2bd7db4e043dd1770f9a921).
Both cards specify CC BY-SA 4.0. Changes include face crops, matched JPEG-85
normalization, frozen embeddings and classifier fitting. The RTFS metadata
retains original author/source URLs in videos.csv and photos.csv. Check source
attribution obligations before release. This is not a rights clearance.

## Protocol

Use expanded_split.py with prior split records, then expanded_prepare.py dev,
expanded_fit.py, expanded_prepare.py final and expanded_once.py. The final
step has an exclusive run marker. See PUBLIC_EDITION.md for feature provenance.
The prior 240 clips and all prior manifest targets, photos and filenames were
excluded from the new pool. New pairs have unique source IDs and donor photos
across partitions. They are proxies for identity, not biometric verification.
Before training, one spare exchanged with one untouched final item on generator
label alone to obtain exact stratification. SHA-256 of the local final manifest
is 6cb694cbfba3d0660f1fbfb97ae7048a874023807e5f6c1db4737cbc89c2925d.

| Split | New InSwapper pairs | New UniFace pairs | Total RTFS real | InSwapper fake | UniFace fake |
|---|---:|---:|---:|---:|---:|
| Train |200|200|688|325|326|
| Validation |75|75|207|110|109|
| Final |100|100|200|100|100|
| Unused spare |47|51|98|47|51|

Main fit used 1,339 RTFS plus 127 NFI rows, balanced by resampling to 778
per class, seed 42. No encoder updates. No restricted dataset used for
training or selection. No original format metadata supplied to the heads.
Matching format does not eliminate codec artifacts in pixels.

Six independent refits each excluded one NFI generator and scored only its
held-out rows. Their predictions constrained selection, so these numbers
are out of fold but not an independent post-selection estimate.

| Generator | FAKE | LOW | REAL |
|---|---:|---:|---:|
| KlingAI |5|14|1|
| Luma |11|9|1|
| Pika |4|12|4|
| PixVerse |18|2|0|
| Runway |7|13|0|
| Sora |7|19|0|
| Total |52|69|6|

7,436 of 8,008 grid points met both coverage ≥75% on RTFS validation and
NFI confident REAL ≤10.20%. Maximized RTFS validation decided accuracy,
then coverage, fewer NFI errors, then proximity to the original point.
Locked X-CLIP 80%, MoonViT 20%, REAL below .10, FAKE above .75.
Abstain on gap above .45 or missing coherence. NFI errors 6/127 (4.72%).

| Validation group | Correct | FP | FN | LOW | Decided |
|---|---:|---:|---:|---:|---:|
| New InSwapper pairs |120|1|0|29|121/150|
| New UniFace pairs |111|1|0|38|112/150|
| Earlier InSwapper fakes |28|0|1|6|29/35|
| Earlier UniFace fakes |26|0|0|8|26/34|
| Earlier real controls |48|2|0|7|50/57|
| All |333|4|1|88|338/426|

Validation AUC .983897. Decided accuracy 98.52%, coverage 79.34%.

## Locked final test • PASS

| Group | Correct | FP | FN | LOW | Decided accuracy | Coverage | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| InSwapper pairs |142|1|1|56|142/144|144/200|.9783|
| UniFace pairs |152|2|0|46|152/154|154/200|.9821|
| All |294|3|1|102|294/298|298/400|.9784|

98.66% decided and 74.50% coverage exceed the aggregate 87.58% and 72.51%
requirements. Overall accuracy 73.50%, balanced decided 98.69%. InSwapper
coverage individually fell short. Real row 153 REAL, 3 FAKE, 44 LOW. Fake
row 1 REAL, 141 FAKE, 58 LOW. All had measurable coherence. 65 gaps and
75 in-band scores overlap. The research validation result remains separate.

## Local verification

Python 3.11, depth-one file clone, fresh venv, no historical checkpoints,
no research heads. public_demo.py retrieved checksum-pinned unpublished
heads from a temporary two-request loopback server, encoders and landmarker
from public origins. The install was paused to remove a 2.33 GB unused
static Torch linker library in this disposable venv and restarted to keep
the drive reserve. Allow at least 8 GB free. The API and UI returned 200,
appearance_ready was true and real_3 returned REAL with coherence 0.374.
This verifies local delivery only. No public download endpoint exists.
The pinned public head digests are in public_demo.py. The loopback source
is no longer running. Use --heads-url with a file URI to the local folder
containing only the public head files, or an authorized host. Do not serve
the full experiment cache.
