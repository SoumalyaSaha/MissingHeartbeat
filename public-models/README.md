# MissingHeartbeat public classifier heads

© 2026 Team Gradient Zero (Soumalya Saha, Syed Wahidhul Haque and Aditya Kumar Ghosh).
The two NPZ classifiers and their recipe are licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](LICENSE.txt)
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).
Credit the authors and sources below, link the license, identify changes and
share adaptations under the same or a compatible license. No endorsement is implied.
The repository's MIT code license does not replace the license on this bundle.

## Sources and changes

* Kontur.AI, [RTFS-10k](https://huggingface.co/datasets/kontur-ai/rtfs-10k/tree/83063ae33220e8da968587d4365bd986c7005835), CC BY-SA 4.0.
  See the publisher's [source video credits and original URLs](https://huggingface.co/datasets/kontur-ai/rtfs-10k/blob/83063ae33220e8da968587d4365bd986c7005835/videos.csv)
  and [photo metadata](https://huggingface.co/datasets/kontur-ai/rtfs-10k/blob/83063ae33220e8da968587d4365bd986c7005835/photos.csv).
* Netherlands Forensic Institute, [Synthetic Portrait Videos](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos/tree/53f07ed31127fa21c2bd7db4e043dd1770f9a921), CC BY-SA 4.0.

We cropped faces with YuNet, normalized samples with matched JPEG compression,
and extracted frozen Microsoft X-CLIP and Moonshot AI MoonViT features.
The [training script](../sandbox/expanded_fit.py) fitted standardization and
a logistic classifier (`xclip.npz`) and a 64-unit MLP (`moon.npz`) on 1,339
RTFS clips and 127 NFI portraits with class balancing. Neither classifier
was fitted on FF++, Celeb-DF, DFDC or FakeAVCeleb. No videos, training
embeddings, private research heads or CNN checkpoints are included here.

## Locked operating point

[recipe.json](recipe.json) weights X-CLIP at 80% and MoonViT at 20%.
REAL requires a score below 0.10 and FAKE above 0.75. Abstain otherwise,
when the absolute encoder gap exceeds 0.45, or when face or coherence data
is unavailable. [SHA256SUMS](SHA256SUMS) lists all three digests. The
launcher independently pins them in [public_demo.py](../public_demo.py).

Selection used 426 RTFS validation videos and six NFI generator-excluded
refits. On the separate, locked 400-video RTFS test there were 294 correct
decisions, 4 errors and 102 abstentions (98.66% decided accuracy, 73.50%
overall accuracy, 74.50% coverage, ROC-AUC 0.9784). These results do not
establish performance on arbitrary uploads. See the [split, evaluation and
limitations](../sandbox/PUBLIC_FINAL.md).
