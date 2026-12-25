# MissingHeartbeat

**Tagline** — A video triage tool for journalists that shows when to call the source back.

## Inspiration

Imagine a source sends a clip of a public figure making a surprising statement. The newsroom has minutes to respond. The original file is missing. A confident guess could either amplify a fabrication or discredit genuine footage. We wanted editors to see what the detector picked up and where its evidence ran out.

## Try it yourself

[Open Judge Mode](https://soumalyasaha.github.io/MissingHeartbeat/). Under **Test it yourself**, select a video and click **Show precomputed result**. Use **Change** to switch clips. The glass dashboard puts the verdict beside the two encoder scores. Scroll down to inspect the pulse evidence.

* **fake_4 — FAKE, 92.45% fake score.** We filmed a screen playing a fake. The dashboard still shows three pulse traces and coherence of 0.49. That is why we would ask for the original recording even when a pulse is measurable.
* **French woman looking in selfie — LOW CONFIDENCE, 11.38% fake score.** We know this portrait was generated. The score falls inside the review band, and the clip has too few frames to measure pulse coherence. The dashboard explains the missing signal. An editor should seek independent corroboration.
* **real_6 — REAL, 0.09% fake score.** Both encoders scored this phone recording below the real threshold. Coherence was 0.33. The journalist still needs to verify where and when the recording was made.

We ran inference on our device using the three original files. The animation replays those precomputed results. GitHub Pages serves only the three silent previews and the dashboard. It accepts no outside files. These examples are separate from the locked evaluation. The local public edition supports analysis of trusted videos.

## How we built it

YuNet finds faces. Frozen Microsoft X-CLIP and Moonshot AI MoonViT encode the crops. A logistic classifier and a small neural network turn those features into two scores. The public heads were fitted on RTFS-10k and NFI synthetic portraits. X-CLIP contributes 80% and MoonViT contributes 20%.

Scores below 10% yield REAL and scores above 75% yield FAKE. We abstain inside the band, when the models differ by more than 45 percentage points, or when a face or pulse measurement is unavailable.

## Prior work and our contribution

[FakeCatcher](https://arxiv.org/abs/1901.02212), [PulseVerify](https://devpost.com/software/pulseverify) and [DeepFakesON-Phys](https://arxiv.org/abs/2010.00400) explore physiological clues for deepfake detection. Our focus is the editorial decision. We display coherence across the forehead and cheeks as supporting evidence with zero weight in the score. A missing measurement sends the clip to review. The editor can see why, even when both appearance models agree.

## Evaluation

**Public edition, locked 400-video RTFS holdout.** We got 294 of 298 decided cases correct, with **98.66% decided accuracy at 74.50% coverage** (73.50% overall accuracy, AUC 0.9784). The remaining 102 received LOW CONFIDENCE.

Three real videos were flagged and one fake was missed. The holdout separates both target videos and donor photos. Counting every abstention as unsuccessful gives the overall accuracy above.

## Challenges and limitations

Real and altered videos can carry different compression signatures. We matched JPEG processing on face crops and excluded file metadata from the classifiers. Residual artifacts may remain. Motion and compression can obscure pulse signals. A measurable signal cannot certify a genuine recording. The RTFS result cannot establish accuracy on new generators or footage from a newsroom.

## Disclosure and work during SLAY HACKS

Team Gradient Zero previously reached the DOOMSNIGHT Top 30 with MissingHeartbeat. The detector, public heads, evaluation and local upload interface already existed. During SLAY HACKS we adapted our local glass interface for GitHub Pages, replaced the file picker with three fixed samples, and added a labelled replay of the device results. We verified the scores in a signed-out browser and captured the desktop and mobile views from the live site. The model and operating point stayed fixed.

## What’s next

We want to test whether editors request better source material after seeing an abstention. We also plan independent evaluation on newer generators and an upload security review before considering a hosted inference service.
