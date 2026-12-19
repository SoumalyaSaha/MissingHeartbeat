# Combined gate • experiment only

Base 48e3448. Refit a145831 with sandbox/nfi_fit.py --export from the repo root
using the existing training and NFI embedding caches. The export verifies
all four recorded AUCs and writes only to sandbox/cache/combined. Frozen
encoder files stay in sandbox/cache. The submitted weights are untouched.
The NFI scripts are from the [synthetic portrait experiment](https://github.com/SoumalyaSaha/MissingHeartbeat/blob/a145831/sandbox/NFI.md).
[Netherlands Forensic Institute dataset](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Start uvicorn backend.main:app --host 127.0.0.1 --port 8013 in the GPU
environment with backend dependencies. Run sandbox/combined_check.py with
the generated video followed by four owner video paths. Head scores use
equal weight. Return REAL below .20 and FAKE above .50. Otherwise abstain.
As in 69464d6 abstain if coherence is missing, and now if absolute encoder
difference exceeds .55. Pulse has no numeric weight. No TTA.

| Validation | Submitted AUC | NFI AUC | Covered | FP | FN |
|---|---:|---:|---:|---:|---:|
| FF++ / RTFS | .895003 | .889143 |185/244|10|19|
| Celeb-DF | .931574 | .922485 |121/178|7|2|
| Combined | .894751 | .892818 |306/422|17|21|
| DFDC sample | .770898 | .774838 |278/400|10|61|

Coverage and errors use cached appearance embeddings only. No pulse metadata
in this sweep. The supplied 155 errors, 22 FP and .736 coverage were not
reproduced on these validation rows. No parameter selection.

| Clip | Submitted fake % | X-CLIP % | MoonViT % | Combined % | Coherence | Decision |
|---|---:|---:|---:|---:|---:|---|
| real_1 |88.63|99.83|99.84|99.84|.228|FAKE|
| real_2 |.18|.84|.56|.70|.088|REAL|
| real_3 |1.56|2.15|5.31|3.73|.374|REAL|
| real_4 |3.05|.20|6.99|3.59|.659|REAL|
| real_5 |43.12|41.98|31.27|36.62|.243|LOW|
| source_fake_1 |89.02|97.34|31.55|64.45|.246|LOW|
| source_fake_2 |43.67|.41|92.85|46.63|−.176|LOW|
| source_fake_3 |61.82|16.22|99.97|58.09|—|LOW|
| source_fake_4 |40.44|89.15|41.06|65.11|.051|FAKE|
| source_fake_5 |99.33|99.41|99.73|99.57|.245|FAKE|
| Generated |.18|71.89|4.78|38.33|—|LOW|
| VID070208 |2.15|.60|3.86|2.23|.151|REAL|
| VID070501 |.17|.01|.88|.45|.603|REAL|
| VID071336 |60.89|99.34|35.89|67.62|.139|LOW|
| VID071420 |38.31|28.41|27.68|28.04|—|LOW|

Submitted ten from recorded CPU uploads, generated and owner references
from submitted heads on GPU. New results from 15 native GPU HTTP uploads
with three face windows each. Missing coherence shown as a dash. No owner
labels assumed. Ten labeled results regressed from 6/1/3 to 5/1/4
(correct/wrong/low). Both target abstentions passed. Browser checks matched
the API verdict, score, face windows and coherence on source_fake_5 and
the generated video. No Docker rebuild.
