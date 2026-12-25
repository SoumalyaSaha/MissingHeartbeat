# Static Judge Mode

GitHub Pages serves the local public edition interface with **Test it yourself** in place of the file picker. The three buttons select fixed silent MP4s from `docs/samples`. No file input, drop target, upload request or inference service is available. The scan animation illustrates the saved analysis.

## Verification

Open `docs/index.html` directly or run `python -m http.server 8020 --bind 127.0.0.1 --directory docs` and visit http://127.0.0.1:8020/. Select each video, show its precomputed result and use Change to return to the samples.

We ran the public edition's `backend.main.analyze_video_file` on the three camera-test originals on the team's device. The HTML contains the resulting scores, decisions and available pulse evidence. Playback copies have audio and container metadata removed. The 4K replay was scaled to fit 1080p for delivery. We used the original video streams for the other two previews. The French selfie has insufficient frames for the pulse extractor.

| Sample | X-CLIP | MoonViT | Fake score | Coherence | Verdict |
|---|---:|---:|---:|---:|---|
| fake_4 · phone screen replay | 98.74% | 67.30% | 92.45% | 0.492 | FAKE |
| French woman looking in selfie · generated | 8.17% | 24.24% | 11.38% | unavailable | LOW CONFIDENCE |
| real_6 · phone recording | 0.01% | 0.41% | 0.09% | 0.326 | REAL |

## GitHub Pages

[Open Judge Mode](https://soumalyasaha.github.io/MissingHeartbeat/). GitHub Pages builds from the /docs directory on judge/slay-hacks. The Jekyll configuration excludes the other documents, images and screenshots. Keep additional files outside this folder or exclude them in docs/_config.yml.

The offline and hosted page share docs/index.html. Keep its samples directory alongside it. After deployment, compare the public HTML to the offline page and repeat the private-window checks above.

## Hosted upload withheld

The existing local server accepts a filesystem path through /live, lacks a strict total upload byte limit, falls back to .video for unexpected extensions and includes a weights_only=False load path. The upload handler uses a generated basename, but that does not secure /live. Keep this server on loopback with trusted files. Keep it off the public site.
