# MissingHeartbeat · Public edition

[**Open Judge Mode**](https://rawcdn.githack.com/SoumalyaSaha/MissingHeartbeat/11aeb149df179010b150ce993c75f59e6cf21783/judge/index.html) · [Six screenshots](#judge-screenshots) · [Devpost story](docs/devpost.md) · **Demo video** (link pending)

A journalist receives a forwarded talking-head video. Which evidence warrants another call to the source? Try three precomputed cases, including a generated clip the model sends to review despite a high fake score.

If GitHack shows a first-visit notice, select **Open the page**. For offline judging, open [judge/index.html](judge/index.html) from the downloaded judge branch in a browser. No account, uploads, dependencies or model downloads are needed. [Static hosting guide](docs/hosting.md)

**Public edition, locked 400-video RTFS holdout.** We got 294 of 298 decided cases correct, with **98.66% decided accuracy at 74.50% coverage** (73.50% overall accuracy, AUC 0.9784). The remaining 102 received LOW CONFIDENCE.

**Disclosure** — MissingHeartbeat was a DOOMSNIGHT Top-30 project at GDG on Campus NSEC. The model, evaluation and upload app predate SLAY HACKS. For SLAY HACKS we built the static case explorer, decision explanations and evaluation view, tested mobile and desktop layouts, and prepared the screenshots and submission materials. No retraining.

![Judge Mode flags the screen replay at a 99.84% fake score](docs/judge/01-fake.png)

## Clone and run

With Git and Python 3.11, clone the judge branch of the public edition for trusted local videos. If you already have the judge branch, run just the last command.

```sh
git clone --single-branch --branch judge/slay-hacks https://github.com/SoumalyaSaha/MissingHeartbeat.git
cd MissingHeartbeat
python public_demo.py
```

Open [the local upload UI](http://127.0.0.1:8015). Allow at least 8 GB free and an internet connection on first run. The launcher checks SHA-256 digests for the [bundled public heads and recipe](public-models/README.md), installs dependencies and downloads the frozen encoders, face detector and landmarker. Keep this server on loopback. From the judge branch, for just the static cases, run `python -m http.server 8020 --bind 127.0.0.1 --directory judge` instead.

## Reading the result

The fake score combines X-CLIP (80%) and MoonViT (20%). Below 10% means REAL and above 75% means FAKE. The inclusive middle band, an encoder gap above 45 percentage points, a missing face or unavailable pulse coherence triggers LOW CONFIDENCE. Remote photoplethysmography (rPPG) contributes **zero score weight**. A score alone cannot authenticate a source.

| Known label | REAL | FAKE | LOW CONFIDENCE |
|---|---:|---:|---:|
| Real | 153 | 3 | 44 |
| Fake | 1 | 141 | 58 |

The holdout uses separate target videos and donor photos. These results describe RTFS face swaps. New generators, recordings of screens and heavy compression can behave differently. [Protocol and limitations](sandbox/PUBLIC_FINAL.md)

## Judge screenshots

| View | What to check |
|---|---|
| [01 · FAKE](docs/judge/01-fake.png) | A screen replay scores 99.84% despite measurable pulse coherence. |
| [02 · REAL](docs/judge/02-real.png) | A phone video scores 0.03%. The source still needs verification. |
| [03 · LOW CONFIDENCE](docs/judge/03-low.png) | An AI portrait scores 82.53%. Missing coherence forces review. |
| [04 · Decision rules](docs/judge/04-decision.png) | The explanation shows why the appearance score alone cannot settle this case. |
| [05 · Locked evaluation](docs/judge/05-evaluation.png) | The matrix shows three false positives, one false negative and 102 abstentions. |
| [06 · Mobile review](docs/judge/06-mobile.png) | The same replay verdict and evidence fit a phone screen. |

## Credits

[FakeCatcher](https://arxiv.org/abs/1901.02212), [PulseVerify](https://devpost.com/software/pulseverify) and [DeepFakesON-Phys](https://arxiv.org/abs/2010.00400) precede our use of pulse evidence. Thanks to Microsoft for X-CLIP, Moonshot AI for MoonViT, Kontur.AI for RTFS-10k and the Netherlands Forensic Institute for Synthetic Portrait Videos. The [public classifiers and recipe](public-models/README.md) carry CC BY-SA 4.0. The code licence is separate.


## Team Gradient Zero

- Soumalya Saha - GitHub [@SoumalyaSaha](https://github.com/SoumalyaSaha)
- Syed Wahidhul Haque - GitHub [@ayandevofficial](https://github.com/ayandevofficial)
- Aditya Kumar Ghosh - GitHub [@nonchalant-akg](https://github.com/nonchalant-akg)

## Citation

```bibtex
@software{missingheartbeat2026,
  author = {Saha, Soumalya and Haque, Syed Wahidhul and Ghosh, Aditya Kumar},
  title = {MissingHeartbeat: Deepfake Detection via rPPG Heartbeat
           Signals and a Frozen Vision-Encoder Ensemble},
  year = {2026},
  url = {https://github.com/SoumalyaSaha/MissingHeartbeat},
  note = {DOOMSNIGHT, GDG on Campus NSEC, PS-12}
}
```

## Licence

MIT (see [LICENSE](LICENSE)). Third-party attribution:
[NOTICE](NOTICE) and [sandbox/ATTRIBUTION.md](sandbox/ATTRIBUTION.md).
