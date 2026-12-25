# Static Judge Mode

Publish only `judge/index.html`. The file works offline with JavaScript enabled. The case hashes are `#fake`, `#real` and `#low`. The page contains no remote fonts, tracking, uploads, API calls, classifier files, videos or source filenames.

## Local verification

Run `python -m http.server 8020 --bind 127.0.0.1 --directory judge` at the branch root. Open http://127.0.0.1:8020/ in a new private window. Switch cases, expand both explanations, and compare with the saved public-edition results below. The component scores are percentages rounded here to six decimals. The dial uses the saved combined score.

| Example | X-CLIP | MoonViT | Fake score | Coherence | Verdict |
|---|---:|---:|---:|---:|---|
| Phone screen replay of a fake | 99.998037 | 99.210782 | 99.840586 | 0.542 | FAKE |
| Real phone video | 0.003184 | 0.159654 | 0.034478 | 0.374 | REAL |
| Generated portrait | 81.995836 | 84.650037 | 82.526676 | unavailable | LOW CONFIDENCE |

The values come from pre-existing public-model sanity runs, separate from the locked evaluation. No personal media is needed to inspect the results.

## GitHub Pages

[Open Judge Mode](https://soumalyasaha.github.io/MissingHeartbeat/). GitHub Pages builds from the /docs directory on judge/slay-hacks. The Jekyll configuration excludes the other documents, images and screenshots. Keep additional files outside this folder or exclude them in docs/_config.yml.

When the offline page changes, copy judge/index.html to docs/index.html and commit both together. After deployment, compare the public HTML to the offline page and repeat the private-window checks above.

## Hosted upload withheld

The existing local server accepts a filesystem path through /live, lacks a strict total upload byte limit, falls back to .video for unexpected extensions and includes a weights_only=False load path. The upload handler uses a generated basename, but that does not secure /live. Keep this server on loopback with trusted files. Keep it off the public site.
