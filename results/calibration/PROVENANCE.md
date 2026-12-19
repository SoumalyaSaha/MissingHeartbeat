# Provenance report — extra local video files

Scope: the two local files in `C:/Users/soumalyasaha/Downloads` that were
scored alongside the known synthetic clip in §4 of `REPORT.md`. Neither came
from the FF++/RTFS, Celeb-DF or DFDC datasets, nor from the (unavailable) NFI
corpus.

**Conclusion: both files are unverified.** Neither has evidence establishing
that it is AI-generated, so both are **excluded from every calibration,
generative-video or robustness claim** in this study. Their appearance scores
are recorded below only so the numbers already quoted are traceable.

## How they were found

Both were returned by enumerating `C:/Users/soumalyasaha/Downloads/*.mp4` on
2026-12-19 while looking for local generative-video candidates (the same
listing also contained `KOMPACTLM-photoreal-small.mp4`, `export-1797607149041.mp4`
and two other clips that yielded no face crops). Nothing was downloaded for
this study and no dataset manifest references either path.

## 1. `avatar-…-working-attempt-….mp4` — UNVERIFIED

| Field | Measured value |
|---|---|
| Exact path | `C:\Users\soumalyasaha\Downloads\avatar-1797360777898359298-2-working-attempt-36762cdfaebb.mp4` |
| Size | 571,864 bytes (558.5 KiB) |
| Duration / frames | 5.00 s; 120 frames at 24 fps |
| Resolution | 480 × 480 |
| Codec / container | H.264 High, yuv420p; MP4 (`isom`, compatible `isomiso2avc1mp41`); no audio |
| Encoder tags | `Lavf62.12.102` (container), `Lavc62.28.102 libx264` (stream); no `creation_time` |
| SHA-256 | `824d3957ce57b6780ca6010bba17e91f07fc222b20befeab978ed66d511e7632` |
| Filesystem time | modified/created 2026-12-16 00:57:58 (local) |
| Appearance score | `p@rec80 = 0.2831` (X-CLIP 8.07e-7, MoonViT 0.5146) — recorded, excluded from claims |

**Evidence for AI generation:** none verified. The only hints are the
filename tokens `avatar` and `working-attempt` and the brief's description of
it as an "AI avatar". The numeric prefix (`1797360777898359298`) and suffix
(`36762cdfaebb`) are opaque identifiers and were not resolved to any tool or
service. The file carries no generator, tool, model or prompt metadata, no
manifest, and no verifiable watermark. A filename is not provenance, so it is
labelled **unverified** and excluded.

## 2. `18678966…19.mp4` — UNVERIFIED

| Field | Measured value |
|---|---|
| Exact path | `C:\Users\soumalyasaha\Downloads\18678966aab90072d98e0489df0fd249c24e0866edf63c9149bfbee85ebb9a19.mp4` |
| Byte-identical copy | `C:\Users\soumalyasaha\Downloads\18678966aab90072d98e0489df0fd249c24e0866edf63c9149bfbee85ebb9a19 (1).mp4` (same size and SHA-256; modified 2026-12-16 01:07:25) |
| Size | 2,569,949 bytes (2.45 MiB) |
| Duration / frames | 4.50 s; 135 frames at 30 fps |
| Resolution | 1250 × 634 (SAR 1:1, DAR 625:317) |
| Codec / container | H.264 Main, yuv420p, ~4.37 Mb/s; AAC-LC stereo 48 kHz; MP4 (`mp42`, compatible `mp41isom`) |
| Metadata tags | container/stream `creation_time = 2026-12-15T19:31:47Z`; stream encoder `AVC Coding` |
| SHA-256 | `18678966aab90072d98e0489df0fd249c24e0866edf63c9149bfbee85ebb9a19` |
| Filesystem time | modified/created 2026-12-16 01:06:57 (local) |
| Appearance score | `p@rec80 = 0.0010` (X-CLIP 2.64e-10, MoonViT 0.00176) — recorded, excluded from claims |

**Evidence for AI generation:** none. The filename is exactly the SHA-256 of
the file's bytes, which only shows it was stored in a content-addressed way;
it says nothing about how the video was made. The metadata (`mp42`, generic
`AVC Coding`, AAC stereo, unusual 1250 × 634 frame) is consistent with an
ordinary phone or editor export and contains no generator, prompt, model or
tool tag. It was labelled "unlabelled" in `stress.json`; this report keeps it
**unverified** and excludes it from all synthetic-video claims.

## Context: the one clip treated as synthetic

`D:\generate a video of a indian man 257661 aki.mp4` (1,795,435 bytes;
8.00 s / 192 frames at 24 fps; 1280 × 720; H.264 High in MP4 `isom`; encoder
tag `Google`; SHA-256 `658f64950a858721534ee92441be516e1f2c9caec0010192cd93b07e4bac6709`)
is the clip supplied in the brief as the fully AI-generated talking head, and
its filename is a literal text-to-video prompt. Its provenance is still only
"asserted" (brief + filename), not cryptographically verified; the report's
generative claim therefore rests on this single asserted-synthetic clip and
on the fact that its score is 0.00002, not on the two excluded files.
