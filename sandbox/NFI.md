# Synthetic portrait transfer • PASS

[Netherlands Forensic Institute, synthetic-portrait-videos](https://huggingface.co/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos),
revision 53f07ed31127fa21c2bd7db4e043dd1770f9a921, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
All 127 videos yielded usable crops. Local GPU embeddings only, downloaded videos deleted.

Percentages in FAKE / LOW / REAL order. Each candidate row excludes that generator during fitting.

| Generator | n | Submitted | Held out |
|---|---:|---|---|
| KlingAI |20|0 / 5 / 95|85 / 5 / 10|
| Luma |21|23.8 / 33.3 / 42.9|81 / 9.5 / 9.5|
| Pika |20|5 / 15 / 80|50 / 30 / 20|
| PixVerse |20|15 / 10 / 75|80 / 20 / 0|
| Runway |20|0 / 0 / 100|75 / 15 / 10|
| Sora |26|0 / 7.7 / 92.3|46.2 / 42.3 / 11.5|
| All |127|7.1 / 11.8 / 81.1|68.5 / 21.3 / 10.2|

Run nfi_fetch.py, nfi_embed.py with the external generated clip path, then nfi_fit.py from the repository root using the sandbox environment. Submitted heads scored first. Retrain sklearn logistic and MLP heads only on submitted training embeddings plus NFI matched by count to resampled Celeb-DF training reals, oversampling to equal class counts. Frozen blend 0.5, cutoff 0.4996346 ±0.1. No optional extra DFDC pairs. No NFI reals available to rule out source shortcuts.

All-six fit AUC changes on unchanged features

| Set | Master | Candidate |
|---|---:|---:|
| FF++ / RTFS | .895003 | .889143 |
| Celeb | .931574 | .922485 |
| Combined | .894751 | .892818 |
| DFDC sample | .770898 | .774838 |

Ten clips went from 6/1/3 to 7/1/2 correct/wrong/low. No correct clip became confidently wrong. real_1 remains wrong. The separate generated example still fails (0.184% → 38.475% fake, REAL). No threshold adjustment. See nfi_results.json for all paired scores. This gate measures aggregate transfer and does not guarantee safety on individual clips.
