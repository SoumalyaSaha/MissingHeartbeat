# MissingHeartbeat · Public edition

[**Open Judge Mode**](https://soumalyasaha.github.io/MissingHeartbeat/) · [Screenshot gallery](#judge-screenshots) · [Devpost story](docs/devpost.md) · **Demo video** (link pending)

Under **Test it yourself**, select a silent sample and click **Show precomputed result**. Use **Change** to compare all three. The glass dashboard replays results we computed on our device from the original videos. The hosted page accepts no outside files.

For offline judging, open [docs/index.html](docs/index.html) from the downloaded judge branch in a browser. No account, uploads, dependencies or model downloads are needed. [Static hosting guide](docs/hosting.md)

**Public edition · Locked 400-video RTFS holdout** — 294/298 decided cases correct, **98.66% decided accuracy at 74.50% coverage** (73.50% overall, AUC 0.9784), and 102 abstentions (LOW CONFIDENCE).

[![Judge Mode showing fake_4, the 92.45% fake score, encoder breakdown and pulse evidence](docs/judge/01-fake.png)](https://soumalyasaha.github.io/MissingHeartbeat/)

## Clone and run

With Git and Python 3.11, clone the judge branch of the public edition for trusted local videos. If you already have the judge branch, run just the last command.

```sh
git clone --single-branch --branch judge/slay-hacks https://github.com/SoumalyaSaha/MissingHeartbeat.git
cd MissingHeartbeat
python public_demo.py
```

Open [the local upload UI](http://127.0.0.1:8015). Allow at least 8 GB free and an internet connection on first run. The launcher checks SHA-256 digests for the [bundled public heads and recipe](public-models/README.md), installs dependencies and downloads the frozen encoders, face detector and landmarker. Keep this server on loopback. From the judge branch, for just the static cases, run `python -m http.server 8020 --bind 127.0.0.1 --directory docs` instead.

## Architecture

These diagrams illustrate the face and pulse processing paths. The training labels, 50/50 blends and thresholds shown in the figures differ from the [public edition](public-models/README.md). Judge Mode uses heads trained on RTFS-10k and NFI, with **80% X-CLIP and 20% MoonViT**. Pulse coherence carries zero score weight. Missing coherence triggers LOW CONFIDENCE.

### Detailed 3D architecture

[![Exploded 3D view of the X-CLIP, rPPG and MoonViT processing paths](docs/architecture-3d.webp)](docs/architecture-3d.webp)

### Detailed fine architecture

[![Portrait frames, forehead and cheek regions, pulse signals, encoder features and classifier stages](docs/architecture-fine.jpg)](docs/architecture-fine.jpg)

## Reading the result

The fake score combines X-CLIP (80%) and MoonViT (20%). Below 10% means REAL and above 75% means FAKE. The inclusive middle band, an encoder gap above 45 percentage points, a missing face or unavailable pulse coherence triggers LOW CONFIDENCE. Remote photoplethysmography (rPPG) contributes **zero score weight**. A score alone cannot authenticate a source.

| Known label | REAL | FAKE | LOW CONFIDENCE |
|---|---:|---:|---:|
| Real | 153 | 3 | 44 |
| Fake | 1 | 141 | 58 |

The holdout uses separate target videos and donor photos. These results describe RTFS face swaps. New generators, recordings of screens and heavy compression can behave differently. [Protocol and limitations](sandbox/PUBLIC_FINAL.md)

## Judge screenshots

[Desktop sample picker](docs/judge/00-picker.png) · [Mobile sample picker](docs/judge/06-mobile.png) · [Locked evaluation](docs/judge/05-evaluation.png)

These three examples are separate from the 400-video holdout. Select a screenshot to see the full dashboard.

| fake_4 | French woman looking in selfie | real_6 |
|:---:|:---:|:---:|
| [![Screen replay flagged FAKE](docs/judge/01-fake.png)](docs/judge/01-fake.png) | [![Generated selfie sent for review](docs/judge/03-low.png)](docs/judge/03-low.png) | [![Phone video classified REAL](docs/judge/02-real.png)](docs/judge/02-real.png) |
| **FAKE** · 92.45% fake score | **LOW CONFIDENCE** · 11.38% fake score | **REAL** · 0.09% fake score |
| Phone recording of a screen replay. Coherence 0.49. | Generated video. The score falls in the review band and there were too few frames to measure coherence. | Phone recording. Coherence 0.33. |

![Recorded forehead and cheek waveforms beside the spectral pulse map for fake_4](docs/judge/04-decision.png)

The replay has measurable pulse coherence. The waveform alone cannot authenticate the footage. [Device results and preview preparation](docs/hosting.md)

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
  url = {https://github.com/SoumalyaSaha/MissingHeartbeat}
}
```

## Licence

MIT (see [LICENSE](LICENSE)). Third-party attribution:
[NOTICE](NOTICE) and [sandbox/ATTRIBUTION.md](sandbox/ATTRIBUTION.md).
