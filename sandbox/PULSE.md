# Sliding pulse panel • measured streams pass, BPM unproven

Upload-only. The browser sends the same file separately to /pulse and /analyze.
The pulse endpoint streams NDJSON as fast as processed after upload. No webcam,
mock responses or verdict contribution. This panel is independent of the
submitted fixed 256-frame coherence metric. CNN weight remains zero.

Track the largest face at reduced resolution. Average skin-masked RGB in a
forehead and two cheek regions over 4.5 seconds, updating about every 0.5 s.
Use CHROM with a 0.7–3.5 Hz Butterworth bandpass. Coherence here means mean
pairwise Pearson correlation of normalized traces. Require 90% usable samples,
no gaps over 250 ms, coherence ≥0.5, two regional peaks within 0.2 Hz of the
pooled peak and ≥3 dB power within ±0.2 Hz relative to remaining band power.
Otherwise suppress BPM. No contact sensor reference or physiological accuracy
claim. Motion and illumination can induce shared oscillations.

Run sandbox/pulse_eval.py with the generated clip path. Median available
coherence, time to first output and total extraction seconds on one CPU worker
excluding transfer, appearance inference and browser rendering.

| Clip | Windows | Coherence | BPM | First s | Total s |
|---|---:|---:|---|---:|---:|
| real_2 |23|.072|—|.953|3.315|
| real_3 |27|.155|—|.563|2.522|
| real_4 |25|.558|—|.788|3.353|
| real_5 |24|.193|—|1.587|4.805|
| source_fake_1 |23|.096|—|.612|2.123|
| source_fake_2 |22|.036|—|.534|1.784|
| source_fake_3 |18|.116|—|.996|2.149|
| source_fake_4 |23|.074|—|.560|1.945|
| source_fake_5 |23|.128|—|.503|1.722|
| Generated |8|−.086|—|.907|1.557|

All 216 windows withheld BPM, including the real recordings. Processing beat
clip duration on each file. Native TestClient returned HTTP 200 with eight
generated-clip events and three final traces. JavaScript passed node --check.
No browser timing or end-to-end Docker verification.
