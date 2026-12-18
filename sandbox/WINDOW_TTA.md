# Window averaging and horizontal flips

The experiment uses the submitted DFDC heads, 50/50 blend, cutoff
0.49963460053677866 and inclusive abstention interval of cutoff +/- 0.1.
The ten clips were used for comparison only. The original five fakes
were read from replay_sources. The five phone clips were the real files.

The decoder counts frames on a first pass, then samples eight frames
around the midpoint of each of up to five equal frame ranges. A window
requires four successful face detections. We average separate probabilities
for the original and mirrored crops, then average across usable windows.
Each orientation requires separate inference. CPU latency increases,
and both decode passes scale with duration. For variable frame rates the
ranges have equal frame counts, so elapsed time per range can vary.

The API reports usable and attempted face windows separately from pulse
segments. Missing pulse evidence forces LOW CONFIDENCE. Finite coherence
alone does not prove a biological pulse. A generated talking head could
still produce a measurable signal.

## Real phone clip 1

1280 x 720, 157 frames, 15.05 fps. The crop preview showed the same face
in each window, with a shadowed face and a bright background. The table
uses the center-frame YuNet box in native pixels and the mean 8-bit gray
level across the sampled RGB crops. Bright pixels are at least 250/255.

| Center frame | Face box | Gray mean | Bright pixels | Original | Flipped | Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 179 x 227 | 145.9 | 8.44% | 69.41% | 83.22% | 76.32% |
| 47 | 176 x 225 | 143.7 | 7.55% | 65.93% | 75.69% | 70.81% |
| 78 | 172 x 223 | 141.5 | 6.44% | 97.01% | 92.00% | 94.50% |
| 109 | 162 x 218 | 140.7 | 6.03% | 95.52% | 96.96% | 96.24% |
| 141 | 173 x 228 | 141.5 | 6.46% | 91.94% | 90.80% | 91.37% |

X-CLIP averaged 73.03% and MoonViT 98.66%. All five window means crossed
the fake boundary. The consistent error suggests a systematic appearance
cue. The contribution of backlighting is uncertain without a matched
recording under different lighting.

## Verification

Run `python sandbox/window_eval.py` against the branch server on port 8011.
[Recorded scores](window_results.json) include per-window outputs.
The smoke test takes the server URL and a face video as arguments and
requires FFmpeg. Eight-frame MP4, MOV, WebM and MKV inputs each produced
one face window and abstained for missing pulse. A corrupt MP4 and a
faceless 4K MKV returned LOW CONFIDENCE with zero usable windows.

## Decision

Gate failed. Both runs had one confident error and three abstentions.
Acceptance required fewer abstentions with at most one confident error.

| Clip | Baseline fake % | Window TTA fake % | Verdict |
|---|---:|---:|---|
| real_1 | 88.63 | 85.85 | FAKE |
| real_2 | 0.18 | 0.89 | REAL |
| real_3 | 1.56 | 2.47 | REAL |
| real_4 | 3.05 | 22.27 | REAL |
| real_5 | 43.12 | 45.80 | LOW CONFIDENCE |
| source_fake_1 | 89.02 | 92.26 | FAKE |
| source_fake_2 | 43.67 | 47.88 | LOW CONFIDENCE |
| source_fake_3 | 61.82 | 61.71 | FAKE |
| source_fake_4 | 40.44 | 58.84 | LOW CONFIDENCE |
| source_fake_5 | 99.33 | 88.15 | FAKE |
