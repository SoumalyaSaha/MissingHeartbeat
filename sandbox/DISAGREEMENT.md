# Selective upload verdicts

Submitted preprocessing and heads, no flip or window TTA. Ported the upload and missing-pulse safeguards from 3242da9. The API reports face windows separately from pulse windows.

Cached combined validation (422), fixed appearance band. Minimize absolute errors then maximize coverage. The validation cache contains embeddings only, so additional missing-pulse abstentions are excluded from the sweep.

| Delta | Covered | Coverage | Confident errors | Abstentions |
|---|---:|---:|---:|---:|
| Off |355|84.1%|54|67|
| **0.15** |242|57.3%|26|180|
| 0.20 |258|61.1%|31|164|
| 0.25 |274|64.9%|35|148|
| 0.30 |287|68.0%|37|135|
| 0.35 |298|70.6%|40|124|

On paired cached GPU scores and recorded pulse availability, real_2/3/4 stay REAL and source_fake_5 stays FAKE. All others abstain (4 correct, 0 errors, 6 abstentions). source_fake_1 is extremely close to delta (0.150018), so CPU precision can change its result. See disagreement.json for each encoder. The external generated clip has agreement near zero fake probability. Missing pulse triggers LOW CONFIDENCE. This is a safety gate, not successful synthetic detection.

Reproduce via sandbox/disagreement.py after generating the separate gen embedding with the NFI branch. Run sandbox/gate_smoke.py with the generated clip path in the demo container.
