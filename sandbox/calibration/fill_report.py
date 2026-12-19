"""Render results/calibration/REPORT.md from REPORT.template.md.

Reads the JSON outputs of the calibration scripts, fills the stress-test and
generative tables, and writes the final Markdown report.  Keeping the
template separate makes the report reproducible after the slow CPU stress
workers finish.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("D:/heartbeat_calibration")
RES = ROOT / "results" / "calibration"
TEMPLATE = RES / "REPORT.template.md"
OUT = RES / "REPORT.md"

VARIANTS = ["original", "recompress", "downscale", "crop"]


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def stress_table(stress):
    lines = [
        "| Variant | n | AUC | mean p REAL | mean p FAKE | rec80 cov | rec80 errors | rec80 BER | rec80 FN / FP | shipped cov | shipped errors | shipped BER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in VARIANTS:
        d = stress["variants"].get(v)
        if not d or not d.get("deployed_recommended"):
            continue
        r = d["deployed_recommended"]
        s = d["deployed_shipped"]
        lines.append(
            f"| `{v}` | {r['n']} | {f4(r['auc'])} | {f3(r['mean_p_real'])} | "
            f"{f3(r['mean_p_fake'])} | {f3(r['coverage'])} | {r['errors']} | "
            f"{f4(r['balanced_error'])} | {r['fn']} / {r['fp']} | "
            f"{f3(s['coverage'])} | {s['errors']} | {f4(s['balanced_error'])} |"
        )
    return "\n".join(lines)


def stress_notes(stress):
    base = stress["variants"].get("original", {}).get("deployed_recommended")
    if not base:
        return ""
    lines = []
    labels = {
        "recompress": "H.264 CRF 35 recompression",
        "downscale": "half-resolution downscale",
        "crop": "centre 70% crop",
    }
    for v in VARIANTS[1:]:
        d = stress["variants"].get(v)
        if not d or not d.get("deployed_recommended"):
            continue
        r = d["deployed_recommended"]
        delta_auc = r["auc"] - base["auc"]
        delta_err = r["errors"] - base["errors"]
        lines.append(
            f"- **{labels[v]}**: AUC {f4(base['auc'])} → {f4(r['auc'])} "
            f"({delta_auc:+.4f}); rec80 errors {base['errors']} → {r['errors']} "
            f"({delta_err:+d}); coverage {f3(base['coverage'])} → {f3(r['coverage'])}."
        )
    # rPPG summary
    rp = []
    for v in VARIANTS:
        d = stress["variants"].get(v, {}).get("rppg", {})
        rp.append(f"`{v}` n={d.get('n', 0)} AUC={f4(d.get('auc'))}")
    lines.append("")
    lines.append(
        "rPPG head on the same clips: " + "; ".join(rp) + ". "
        "Its probabilities only move between ~0.542 and ~0.545 (class means "
        "0.542 vs 0.545 on the originals); the apparent AUC is rank noise "
        "near the model's floor, with no usable absolute threshold. The "
        "appearance head carries the stress result."
    )
    lines.append("")
    rc = stress["variants"].get("recompress", {}).get("deployed_recommended", {})
    ds = stress["variants"].get("downscale", {}).get("deployed_recommended", {})
    cr = stress["variants"].get("crop", {}).get("deployed_recommended", {})
    lines.append(
        "What actually moves: **coverage falls** (0.917 → 0.667 recompressed, "
        "0.750 downscaled/cropped) because the transforms push clips into the "
        "abstain band. Recompression and downscale cost 0.14 and 0.11 AUC. On "
        "downscale a second real clip crosses the FAKE line (`ff_orig_198` "
        "0.019 → 0.384), while `rtfs_uniface` (the only original false "
        "negative) is lifted from 0.405 to 0.435 and becomes a hit; net "
        "errors at `rec80` stay 2/12. Recompression keeps 2/12 by swapping "
        "which clips fail (uniface 0.405 → 0.025 becomes the miss; "
        "neuraltextures 0.239 → 0.454 becomes a hit). Centre crop resolves "
        "the uniface miss and gives 1/12. Under the shipped threshold the same "
        "transforms add a third error (2 → 3 on recompress and downscale)."
    )
    lines.append("")
    lines.append(
        "Caveat: 12 videos (6 real, 6 fake) is a small sample; one clip moves "
        "the error rate by 16.7 points and the AUC by up to 0.08. The direction "
        "(coverage loss, slight AUC loss) is more reliable than the exact "
        "magnitude, and crop's apparent gain is within sampling noise."
    )
    return "\n".join(lines)


def gen_table(stress):
    lines = [
        "| Clip | Label | Face crops | p@rec80 | X-CLIP | MoonViT | p_ff_rtfs | p_rPPG | Verdict @rec80 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in stress["generative"]:
        prov = g.get("provenance", "unverified")
        if prov == "unverified":
            label = "**unverified (excluded)**"
        elif g.get("label") == 1:
            label = "synthetic (asserted)"
        else:
            label = "unlabelled"
        verdict = g.get("verdict_recommended") or g.get("error") or "no face"
        lines.append(
            f"| `{g['id']}` | {label} | {g.get('n_clips') or 0} | "
            f"{f3(g.get('p_deployed'))} | {f3(g.get('p_xclip_deployed'))} | "
            f"{f3(g.get('p_moon_deployed'))} | {f3(g.get('p_ff_rtfs'))} | "
            f"{f3(g.get('rppg_prob'))} | {verdict} |"
        )
    return "\n".join(lines)


def followup_conservative(cons):
    """Table + per-point summary for the held-out conservative check."""
    rows = {r["clip"]: r for r in cons["clips"]}
    order = ["real_1", "real_2", "real_3", "real_4", "real_5",
             "source_fake_1", "source_fake_2", "source_fake_3",
             "source_fake_4", "source_fake_5", "gen_prompt_indian_man"]
    role = {"laptop_real": "real - laptop 720p low-light",
            "phone_real": "real - phone", "source_fake": "fake - source original",
            "generative": "fake - generative (asserted)"}
    short = {"shipped": "shipped", "conservative": "conservative",
             "rec80": "rec80"}
    lines = [
        "| Clip | Role | p (w 0.50) | p (w 0.45) | Shipped | Conservative | rec80 |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for cid in order:
        r = rows.get(cid)
        if not r or "error" in r:
            err = (r or {}).get("error", "missing")
            lines.append(f"| `{cid}` | {role.get((r or {}).get('group'), '')} | - | - | - | - | {err} |")
            continue
        lines.append(
            f"| `{cid}` | {role.get(r['group'], r['group'])} | "
            f"{r['p_w050']:.4f} | {r['p_w045']:.4f} | "
            f"{r['verdict_shipped']} | {r['verdict_conservative']} | "
            f"{r['verdict_rec80']} |"
        )
    lines.append("")

    groups = {
        "main10": ["real_2", "real_3", "real_4", "real_5",
                   "source_fake_1", "source_fake_2", "source_fake_3",
                   "source_fake_4", "source_fake_5",
                   "gen_prompt_indian_man"],
        "laptop_real_1": ["real_1"],
        "phone_real": ["real_2", "real_3", "real_4", "real_5"],
        "source_fakes": ["source_fake_1", "source_fake_2", "source_fake_3",
                         "source_fake_4", "source_fake_5"],
        "generative": ["gen_prompt_indian_man"],
        "all11": order,
    }
    lines.append("| Scope | Point | Correct | Confident-wrong (FN / FP) | Abstain | False positives (confident, listed) |")
    lines.append("|---|---|---:|---|---:|---|")
    for gname, ids in groups.items():
        for key, label in (("verdict_shipped", "shipped"),
                           ("verdict_conservative", "conservative"),
                           ("verdict_rec80", "rec80")):
            correct = wrong = abst = fn = fp = 0
            fps = []
            for cid in ids:
                r = rows.get(cid)
                if not r or "error" in r or key not in r:
                    continue
                v = r[key]
                if v == "LOW CONFIDENCE":
                    abst += 1
                elif (v == "FAKE") == (r["label"] == 1):
                    correct += 1
                else:
                    wrong += 1
                    if r["label"] == 1:
                        fn += 1
                    else:
                        fp += 1
                        fps.append(cid)
            fp_text = ", ".join(f"`{c}`" for c in fps) if fps else "none"
            label_txt = {"shipped": "shipped", "conservative": "conservative",
                         "rec80": "rec80"}[label]
            lines.append(
                f"| {gname} | {label_txt} | {correct} | {wrong} ({fn} / {fp}) | "
                f"{abst} | {fp_text} |"
            )
    return "\n".join(lines)


def followup_pulse(pulse):
    rows = {c["clip"]: c for c in pulse["clips"]}
    order = ["real_2", "real_3", "real_4", "real_5",
             "source_fake_1", "source_fake_2", "source_fake_3",
             "source_fake_4", "source_fake_5", "gen_prompt_indian_man"]
    glabel = {"phone_real": "phone real", "source_fake": "source fake (original)",
              "generative": "generative (asserted)"}
    lines = [
        "| Clip | Group | Frames / duration (s) | ROI coverage F/L/R | Coherence (forehead-cheeks) | Pulse-band SNR (dB) | BPM | Waveform quality | Gate failed |",
        "|---|---|---:|---|---:|---:|---|---|---|",
    ]
    for cid in order:
        c = rows.get(cid)
        if not c:
            lines.append(f"| `{cid}` | - | - | - | - | - | - | extraction failed | no record |")
            continue
        if c.get("error"):
            lines.append(
                f"| `{cid}` | {glabel.get(c.get('group'), c.get('group'))} | - | - | - | - | not measurable | not measurable | {c['error']} |"
            )
            continue
        roi = c.get("roi", [])
        cov = "/".join(f"{100 * r['coverage']:.0f}" for r in roi) + "%"
        # Gate failures are recorded in not_measurable_reason by pulse.py.
        reason = c.get("not_measurable_reason") or ""
        gate = reason if reason else "-"
        if c.get("measurable"):
            bpm = f"{c['bpm']:.1f}"
            gate = "-"
        else:
            bpm = "not measurable"
        lines.append(
            f"| `{cid}` | {glabel.get(c.get('group'), c.get('group'))} | "
            f"{c.get('frames')} / {c.get('duration_sec')} | {cov} | "
            f"{c.get('coherence'):.3f} | {c.get('snr_db'):.2f} | {bpm} | "
            f"{c.get('waveform_quality')} | {gate} |"
        )
    return "\n".join(lines)


def _point_counts(rows, ids, key):
    correct = wrong = abst = fn = fp = 0
    fps, fns = [], []
    for cid in ids:
        r = rows.get(cid)
        if not r or "error" in r or key not in r:
            continue
        v = r[key]
        if v == "LOW CONFIDENCE":
            abst += 1
        elif (v == "FAKE") == (r["label"] == 1):
            correct += 1
        else:
            wrong += 1
            if r["label"] == 1:
                fn += 1
                fns.append(cid)
            else:
                fp += 1
                fps.append(cid)
    return {"correct": correct, "wrong": wrong, "abstain": abst,
            "fn": fn, "fp": fp, "fps": fps, "fns": fns}


def _fmt_v(v):
    return {"FAKE": "FAKE", "REAL": "REAL", "LOW CONFIDENCE": "LOW CONFIDENCE"}[v]


def followup_conservative_notes(cons):
    rows = {r["clip"]: r for r in cons["clips"]}
    main10 = ["real_2", "real_3", "real_4", "real_5",
              "source_fake_1", "source_fake_2", "source_fake_3",
              "source_fake_4", "source_fake_5", "gen_prompt_indian_man"]
    points = [("verdict_shipped", "shipped"),
              ("verdict_conservative", "conservative"),
              ("verdict_rec80", "rec80")]
    counts = {}
    lines = []
    for key, name in points:
        c = _point_counts(rows, main10, key)
        counts[name] = c
        fp_txt = ", ".join(f"`{x}`" for x in c["fps"]) or "none"
        fn_txt = ", ".join(f"`{x}`" for x in c["fns"]) or "none"
        lines.append(
            f"- **{name}** on the 10 clips excluding `real_1`: {c['correct']} correct, "
            f"{c['wrong']} confident-wrong, {c['abstain']} abstain "
            f"(confident FN {c['fn']}: {fn_txt}; confident FP {c['fp']}: {fp_txt})."
        )
    r1 = rows.get("real_1")
    if r1 and "error" not in r1:
        v1 = [r1["verdict_shipped"], r1["verdict_conservative"], r1["verdict_rec80"]]
        what = ("a confident **false positive at all three points**"
                if all(v == "FAKE" for v in v1) else
                f"shipped {_fmt_v(v1[0])} / conservative {_fmt_v(v1[1])} / rec80 {_fmt_v(v1[2])}")
        lines.append(
            f"- **`real_1` (reported separately; low-light 720p laptop real):** "
            f"p = {r1['p_w050']:.4f} at w 0.50 (X-CLIP {r1['p_xclip']:.4f}, "
            f"MoonViT {r1['p_moon']:.4f}), p = {r1['p_w045']:.4f} at w 0.45 — "
            f"{what}. Both heads score it fake, MoonViT almost maximally."
        )
    # Which clips change verdict between conservative and rec80
    changed = []
    for cid in main10:
        r = rows.get(cid)
        if not r or "error" in r:
            continue
        a, b = r["verdict_conservative"], r["verdict_rec80"]
        if a != b:
            ok_a = (a != "LOW CONFIDENCE") and ((a == "FAKE") == (r["label"] == 1))
            ok_b = (b != "LOW CONFIDENCE") and ((b == "FAKE") == (r["label"] == 1))
            changed.append((cid, r["label"], a, b, ok_a, ok_b))
    if changed:
        parts = []
        for cid, lab, a, b, ok_a, ok_b in changed:
            role = "real" if lab == 0 else "fake"
            parts.append(f"`{cid}` ({role}) {a} → {b} "
                         f"({'correct' if ok_b else 'confident-wrong'})")
        lines.append(
            "- **Conservative → rec80 on these 10 clips:** " + "; ".join(parts) +
            ". rec80 removes abstentions and recalls two more source fakes, but "
            "turns `real_5` (abstain at shipped/conservative) into a confident "
            "false positive; the generative clip is missed at every point."
            if any(c[1] == 0 for c in changed) else
            "- **Conservative → rec80 on these 10 clips:** " + "; ".join(parts) + "."
        )
    # differences from the older artifact used in section 2.4
    old = {"real_1": 0.022163875732221668, "real_2": 2.3859527657084103e-06,
           "real_3": 0.0026405279754521515, "real_4": 1.2113150200357832e-05,
           "real_5": 0.01463244647751113, "source_fake_1": 0.25019561206677815,
           "source_fake_2": 0.029237383332530564, "source_fake_3": 0.32428536940576796,
           "source_fake_4": 0.5999051655885757, "source_fake_5": 0.48866125503328345}
    big = []
    for cid, p_old in old.items():
        r = rows.get(cid)
        if r and "error" not in r and abs(r["p_w050"] - p_old) > 0.05:
            big.append(f"`{cid}` {p_old:.4f} → {r['p_w050']:.4f}")
    lines.append(
        "- **Why these scores differ from §2.4:** the stored "
        "`camera_appearance.json` / `original_vs_replay.json` scores came from "
        "the frozen FF++/RTFS `xclip_head.npz` + rPPG 55/45 blend "
        "(`sandbox/camera_score.py`), not the deployed appearance heads. "
        "Fresh deployed-head scores move by >0.05 on: "
        + ("; ".join(big) if big else "none") + ". Use the table above."
    )
    return "\n".join(lines)


def followup_pulse_notes(pulse):
    clips = pulse["clips"]
    n = len(clips)
    errors = [c for c in clips if c.get("error")]
    measured = [c for c in clips if c.get("measurable")]
    only_coh = [c for c in clips
                if not c.get("error") and not c.get("measurable")
                and "coherence" in (c.get("not_measurable_reason") or "")
                and "SNR" in (c.get("not_measurable_reason") or "")
                and c.get("coherence", 0) >= 0.30]
    real_coh = sorted(
        [c for c in clips if c.get("group") == "phone_real"],
        key=lambda c: -c.get("coherence", 0))
    lines = []
    if errors:
        lines.append(
            "- **Extraction failures:** "
            + "; ".join(f"`{c['clip']}`: {c['error']}" for c in errors) + "."
        )
    else:
        lines.append(
            f"- **Extraction failed on no clip.** All {n}/10 clips were decoded "
            "and tracked end-to-end. ROI validity was 100% for every ROI except "
            "`source_fake_1` left cheek (96.6%); all are above the 85% coverage "
            "and 0.4 s max-gap gates. MediaPipe supplied every tracked detection "
            "except 3/258 detections on `source_fake_3`, which used the Haar "
            "fallback (all interpolated/smoothed by the repository tracker)."
        )
    lines.append(
        f"- **Measurable pulse: {len(measured)}/{n} clips.** No clip passed the "
        "pre-declared gate (coherence ≥ 0.30 and SNR ≥ 0 dB), so BPM is "
        "**not measurable** for every clip in the table and the spectral argmax "
        "was not accepted as a pulse estimate. Only "
        + ", ".join(f"`{c['clip']}` (coherence {c['coherence']:.3f}, SNR {c['snr_db']:.2f} dB)" for c in only_coh)
        + " passed the coherence gate but not the SNR gate."
        if only_coh else
        f"- **Measurable pulse: {len(measured)}/{n} clips.** No clip passed the "
        "pre-declared gate, so BPM is **not measurable** for every clip."
    )
    best = real_coh[0] if real_coh else None
    if best:
        lines.append(
            "- **Phone reals (real_2..5):** "
            + "; ".join(
                f"`{c['clip']}` coherence {c['coherence']:.3f}, SNR "
                f"{c['snr_db']:.2f} dB" for c in real_coh)
            + f". The strongest is `{best['clip']}` by coherence "
            f"({best['coherence']:.3f}) but its pulse-band SNR is "
            f"{best['snr_db']:.2f} dB, i.e. the peak band carries less power "
            "than the rest of the 0.7–3.5 Hz band; this is a weak/borderline "
            "signal, not a measurable pulse."
        )
    sf = [c for c in clips if c.get("group") == "source_fake"]
    gen = [c for c in clips if c.get("group") == "generative"]
    if sf:
        lines.append(
            "- **Source fakes (source_fake_1..5):** coherence "
            f"{min(c['coherence'] for c in sf):.3f}–{max(c['coherence'] for c in sf):.3f}, "
            f"SNR {max(c['snr_db'] for c in sf):.2f} to {min(c['snr_db'] for c in sf):.2f} dB. "
            "No clip shows a coherent forehead–cheek pulse; none is measurable."
        )
    if gen:
        g = gen[0]
        lines.append(
            f"- **Generative clip (`gen_prompt_indian_man`):** coherence "
            f"{g['coherence']:.3f}, SNR {g['snr_db']:.2f} dB over its 8.0 s window "
            f"({g['frames']} frames at {g['fps']:.0f} fps; frequency resolution "
            f"{g.get('resolution_hz', 0):.3f} Hz, peak half-width "
            f"{g.get('peak_halfwidth_hz', 0):.3f} Hz). It fails the coherence gate; "
            "no pulse is measurable."
        )
    lines.append(
        "- **Caveats:** one window per clip (15.3–17.2 s; 8.0 s for the generative "
        "clip), hand-held compressed phone/source videos, and a single skin-mask "
        "gate. `not measurable` means the signal did not pass the pre-declared "
        "quality gate in this recording; it is not proof that the person has no "
        "pulse. The rPPG CNN probability (≈ 0.542–0.545 for every clip) is neither "
        "used nor diagnostic."
    )
    return "\n".join(lines)


def _num(x, n=3):
    return "not measurable" if x is None else f"{x:.{n}f}"


def _coh_or_excluded(d, key, n=3):
    v = (d or {}).get(key)
    return "excluded" if v is None else f"{v:.{n}f}"


def owner_clips(owner):
    rows = owner["clips"]
    lines = [
        "**Clip metadata**",
        "",
        "| Clip | Path | Duration (s) | Source resolution | fps | Frames | Analysis resolution |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for r in rows:
        src_res = (f"{r.get('source_width')}×{r.get('source_height')}"
                   if r.get("source_width") else
                   f"{r.get('width')}×{r.get('height')}")
        ana_res = f"{r.get('width')}×{r.get('height')}"
        lines.append(
            f"| `{r['clip']}` | `{r['path']}` | "
            f"{r.get('duration_sec')} | "
            f"{src_res} | {r.get('fps')} | {r.get('frames')} | {ana_res} |"
        )
    lines += [
        "",
        "**Pulse measurement (same pre-declared gate as §6.2)**",
        "",
        "| Clip | Face tracking | ROI coverage F/L/R | Gate coherence (F–L, F–R mean) | Coherence per ROI: F / L / R | Pairwise correlations F–L / F–R / L–R | Pulse-band SNR (dB) | BPM | Waveform quality |",
        "|---|---|---|---:|---|---|---:|---|---|",
    ]
    for r in rows:
        if r.get("error"):
            lines.append(
                f"| `{r['clip']}` | - | - | - | - | - | not measurable | {r['error']} |")
            continue
        tr = r.get("tracker") or {}
        track = ", ".join(f"{k} {v}" for k, v in tr.items()) or "no detections"
        roi = r.get("roi") or []
        cov = "/".join(
            f"{100 * x['coverage']:.0f}%" if x.get("ok") else
            f"{100 * x['coverage']:.0f}%*"
            for x in roi)
        roi_coh = r.get("coherence_roi") or {}
        per_roi = " / ".join(
            _coh_or_excluded(roi_coh, k) for k in
            ("forehead", "left_cheek", "right_cheek"))
        pair_coh = r.get("coherence_pairs") or {}
        pairs_txt = " / ".join(
            _coh_or_excluded(pair_coh, k) for k in
            ("forehead_vs_left_cheek", "forehead_vs_right_cheek",
             "left_cheek_vs_right_cheek"))
        bpm = (f"{r['bpm']:.1f}" if r.get("bpm") is not None
               else "not measurable")
        lines.append(
            f"| `{r['clip']}` | {track} | {cov} | {_num(r.get('coherence'))} | "
            f"{per_roi} | {pairs_txt} | {_num(r.get('snr_db'), 2)} | {bpm} | "
            f"{r.get('waveform_quality')} |"
        )
    src_dims = sorted({
        f"{r.get('source_width')}×{r.get('source_height')}"
        for r in rows
        if r.get("source_width") and r.get("source_height")})
    src_txt = ", ".join(src_dims) if src_dims else "unknown-resolution"
    lines += [
        "",
        "`*` marks an ROI below the 85% coverage / 0.4 s gap validity gate; "
        "the gate coherence is the mean over usable forehead–cheek CHROM "
        "correlations (forehead–left and forehead–right when both cheeks pass "
        "the ROI gate), while the per-ROI column is each ROI's mean "
        "correlation with the other valid ROIs. Source "
        f"videos are portrait {src_txt}; pulse tracking and ROI sampling ran "
        "on the 640-wide analysis frames (same 640-wide preprocessing as "
        "§6.2).",
        "",
        "**Appearance score, conservative point (w = 0.50, t = 0.35, band ±0.15)**",
        "",
        "| Clip | Face crops | X-CLIP | MoonViT | p (w 0.50) | Conservative verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        a = r.get("appearance") or {}
        lines.append(
            f"| `{r['clip']}` | {a.get('n_clips', '-')} | "
            f"{_num(a.get('p_xclip'))} | {_num(a.get('p_moon'))} | "
            f"{_num(a.get('p_w050'))} | {a.get('verdict_conservative') or '-'} |"
        )
    return "\n".join(lines)


def owner_clips_notes(owner):
    lines = []
    for r in owner["clips"]:
        if r.get("error"):
            lines.append(f"- **`{r['clip']}`:** {r['error']}.")
            continue
        tr = r.get("tracker") or {}
        miss = int(tr.get("missing", 0))
        det = sum(int(v) for k, v in tr.items() if k != "missing")
        total = det + miss
        expect = (int(r.get("frames", 0)) + 1) // 2
        shown_total = max(total, expect)
        roi = r.get("roi") or []
        roi_txt = "; ".join(
            f"{x['roi']} {100 * x['coverage']:.1f}%"
            + (f" (gap {x['max_gap_sec']:.2f} s)" if x.get("max_gap_sec") is not None else "")
            + (f", skin {100 * x['mean_skin_fraction']:.1f}%"
               if x.get("mean_skin_fraction") is not None else "")
            for x in roi)
        if r.get("measurable"):
            result = (f"**measurable**; BPM **{r['bpm']:.1f}** from the "
                      f"ROI-averaged spectral peak at {r.get('f_peak_hz'):.3f} Hz "
                      f"(SNR {r['snr_db']:.2f} dB), quality {r['waveform_quality']}.")
        else:
            result = ("**not measurable** — " + (r.get("not_measurable_reason") or
                      "below the pre-declared gate") + "; no BPM is reported.")
        lines.append(
            f"- **`{r['clip']}`:** face tracking {det}/{shown_total} samples "
            f"(expected {expect} at every 2nd frame; "
            f"{', '.join(f'{k} {v}' for k, v in tr.items()) or 'none'}), "
            f"ROI validity {roi_txt}. Pulse: {result} "
            f"Appearance p = {_num(r.get('p_w050'))} (X-CLIP "
            f"{_num((r.get('appearance') or {}).get('p_xclip'))}, MoonViT "
            f"{_num((r.get('appearance') or {}).get('p_moon'))}), conservative "
            f"verdict **{r.get('verdict_conservative')}**."
        )
        bad = [x for x in roi if not x.get("ok")]
        if bad:
            bad_txt = "; ".join(
                f"`{x['roi']}` (coverage {100 * x['coverage']:.1f}%, "
                f"max gap {x['max_gap_sec']:.2f} s > 0.4 s)"
                for x in bad)
            lines.append(
                f"- **`{r['clip']}` ROI gate:** excluded {bad_txt}, so the "
                "gate coherence is computed only over the remaining valid "
                "forehead–cheek pair(s); excluded ROI coherence is not defined."
            )
    fps = [r for r in owner["clips"] if r.get("label") == 0
           and r.get("verdict_conservative") == "FAKE"]
    abstain = [r for r in owner["clips"] if r.get("label") == 0
               and r.get("verdict_conservative") == "LOW CONFIDENCE"]
    if fps or abstain:
        parts = []
        if fps:
            parts.append("confident false positive (FAKE): " + ", ".join(
                f"`{r['clip']}` p = {r['p_w050']:.3f}" for r in fps))
        if abstain:
            parts.append("abstain (LOW CONFIDENCE): " + ", ".join(
                f"`{r['clip']}` p = {r['p_w050']:.3f}" for r in abstain))
        lines.append(
            "- **Verdict vs owner label (all real):** " + "; ".join(parts) + "."
        )
    lines.append(
        "- Labels are filenames only; no artificial/natural-light attribution "
        "is inferred. The pulse gate, SNR definition and CHROM/band settings "
        "are unchanged from §6.2, and no threshold was tuned on these clips."
    )
    return "\n".join(lines)


def owner_comparison(owner, owner_1080):
    lines = [
        "| Clip | Pair | Source resolution | Duration (s) | Gate coherence | Per-ROI coherence F / L / R | SNR (dB) | Measurable / BPM | Conservative p / verdict |",
        "|---|---|---|---:|---:|---|---:|---|---|",
    ]
    groups = [("4K", owner["clips"]), ("1080p", owner_1080["clips"])]
    for pair, rows in groups:
        for r in rows:
            if r.get("error"):
                lines.append(
                    f"| `{r['clip']}` | {pair} | - | - | - | - | - | - | "
                    f"error: {r['error']} |")
                continue
            a = r.get("appearance") or {}
            roi_coh = r.get("coherence_roi") or {}
            per_roi = " / ".join(
                _coh_or_excluded(roi_coh, k) for k in
                ("forehead", "left_cheek", "right_cheek"))
            measurable = "yes" if r.get("measurable") else "no"
            bpm = (f"{r['bpm']:.1f}" if r.get("bpm") is not None
                   else "not measurable")
            src = (f"{r.get('source_width')}×{r.get('source_height')}"
                   if r.get("source_width") else
                   f"{r.get('width')}×{r.get('height')}")
            lines.append(
                f"| `{r['clip']}` | {pair} | {src} | "
                f"{r.get('duration_sec')} | {_num(r.get('coherence'))} | "
                f"{per_roi} | {_num(r.get('snr_db'), 2)} | "
                f"{measurable} / {bpm} | "
                f"{_num(a.get('p_w050'), 4)} / **{r.get('verdict_conservative')}** |"
            )
    return "\n".join(lines)


def owner_comparison_notes(owner, owner_1080):
    groups = {}
    for pair, data in (("4K", owner), ("1080p", owner_1080)):
        rows = [r for r in data["clips"] if not r.get("error")]
        groups[pair] = {
            "n": len(rows),
            "coh": [r["coherence"] for r in rows],
            "snr": [r["snr_db"] for r in rows],
            "meas": sum(1 for r in rows if r.get("measurable")),
        }

    def rng(vals):
        return f"{min(vals):.3f}–{max(vals):.3f}" if vals else "n/a"

    def mean(vals):
        return sum(vals) / len(vals) if vals else float("nan")

    c4, c1 = groups["4K"], groups["1080p"]
    lines = []
    if c4["n"] and c1["n"]:
        lines.append(
            "- **Values (4K vs 1080p):** gate coherence "
            f"{rng(c4['coh'])} vs {rng(c1['coh'])} (mean "
            f"{mean(c4['coh']):.3f} vs {mean(c1['coh']):.3f}); pulse-band SNR "
            f"{min(c4['snr']):.2f} to {max(c4['snr']):.2f} dB vs "
            f"{min(c1['snr']):.2f} to {max(c1['snr']):.2f} dB (mean "
            f"{mean(c4['snr']):.2f} vs {mean(c1['snr']):.2f} dB)."
        )
        coh_better = mean(c1["coh"]) > mean(c4["coh"])
        snr_better = mean(c1["snr"]) > mean(c4["snr"])
        if coh_better and snr_better:
            answer = ("On this pair the 1080p clips have **higher mean "
                      "coherence and higher mean SNR** than the 4K pair.")
        elif coh_better and not snr_better:
            answer = ("On this pair the 1080p clips have **higher mean "
                      "coherence but lower mean SNR** than the 4K pair.")
        elif not coh_better and snr_better:
            answer = ("On this pair the 1080p clips have **lower mean "
                      "coherence but higher mean SNR** than the 4K pair.")
        else:
            answer = ("On this pair the 1080p clips have **lower mean "
                      "coherence and lower mean SNR** than the 4K pair.")
        lines.append("- **Does 1080p improve the signal?** " + answer +
                     f" Measurable clips: 4K {c4['meas']}/{c4['n']}, "
                     f"1080p {c1['meas']}/{c1['n']}.")
    lines.append(
        "- **Scope:** these are four separate recordings, two per resolution, "
        "not a same-scene resolution-only manipulation; both are downscaled "
        "to the same 640×1138 analysis frames. The comparison is descriptive "
        "and does not isolate a resolution effect from clip content. The gate "
        "is the same pre-declared coherence ≥ 0.30 and SNR ≥ 0 dB used in "
        "§6.2–§8, with no tuning."
    )
    partial = []
    for pair, data in (("4K", owner), ("1080p", owner_1080)):
        for r in data["clips"]:
            bad = [x["roi"] for x in (r.get("roi") or []) if not x.get("ok")]
            if bad:
                partial.append(
                    f"`{r['clip']}` ({pair}) excluded {', '.join(bad)} "
                    "from coherence under the pre-declared ROI gate"
                )
    if partial:
        lines.append(
            "- **ROI coverage caveat:** " + "; ".join(partial) +
            ". For those clips gate coherence uses only the remaining valid "
            "pair(s), not all three ROIs."
        )
    return "\n".join(lines)


def disagreement_table(report):
    rows = [("POOLED (822 validation videos)", report["pooled"])]
    rows += [(d["name"], d) for d in report["by_dataset"]]
    lines = [
        "| Validation set | n | Base conf | Base errors (FN / FP) | Base coverage | Gate conf | Gate errors (FN / FP) | Gate coverage | Δ errors | Δ coverage (pp) |",
        "|---|---:|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for name, r in rows:
        b, g, d = r["base"], r["gate"], r["delta"]
        lines.append(
            f"| {name} | {b['n']} | {b['confident']} | "
            f"{b['errors']} ({b['fn']} / {b['fp']}) | {b['coverage']:.4f} | "
            f"{g['confident']} | {g['errors']} ({g['fn']} / {g['fp']}) | "
            f"{g['coverage']:.4f} | {d['errors']:+d} | "
            f"{d['coverage_pp']:+.2f} |"
        )
    return "\n".join(lines)


def disagreement_notes(report):
    s = report["settings"]
    base_pt = s["base_point"]
    dthr = s["disagreement_gate"]["max_abs_xclip_minus_moon"]
    p = report["pooled"]
    b, g, rem, dis, d = (p["base"], p["gate"], p["removed_from_confident"],
                         p["all_disagreeing"], p["delta"])
    lines = [
        f"- **Base confirms the reference:** conservative alone "
        f"(w = {base_pt['xclip_weight']:.2f}, t = {base_pt['threshold']:.2f}, "
        f"band ±{base_pt['band']:.2f}) marks {b['confident']}/{b['n']} videos "
        f"confident: coverage **{b['coverage']:.4f}**, **{b['errors']}** "
        f"confident errors ({b['fn']} FN / {b['fp']} FP; BER "
        f"{b['balanced_error']:.4f}).",
        f"- **Adding the disagreement gate (`|p_XCLIP − p_MoonViT| > {dthr:.2f}` "
        f"→ LOW CONFIDENCE):** {g['confident']}/{g['n']} confident: coverage "
        f"**{g['coverage']:.4f}**, **{g['errors']}** confident errors "
        f"({g['fn']} FN / {g['fp']} FP; BER {g['balanced_error']:.4f}). "
        f"That is **{abs(d['errors'])} fewer confident errors "
        f"({abs(d['errors_pct']):.1f}%)** at **{abs(d['coverage_pp']):.2f} "
        f"percentage points lower coverage**.",
        f"- **Who becomes an abstention:** the gate removes {rem['confident']} "
        f"of the {b['confident']} base-confident videos "
        f"({100 * rem['share_of_base_confident']:.1f}%): {rem['errors']} "
        f"errors ({rem['fn']} FN / {rem['fp']} FP) and {rem['correct']} "
        f"correct calls. Across all {g['n']} videos, {dis['n']} "
        f"({100 * dis['share_of_validation']:.1f}%) exceed the 0.25 "
        f"disagreement threshold, but {dis['already_abstaining']} of those "
        "were already abstaining at the conservative point.",
        f"- **Error rate among retained confident clips:** "
        f"{100 * g['confident_error_rate']:.1f}% vs "
        f"{100 * b['confident_error_rate']:.1f}% base — essentially unchanged. "
        "The drop in absolute confident errors is therefore mostly the "
        f"coverage cost of abstaining on {rem['confident']} base-confident "
        "clips, with both FN and FP counts lower.",
        f"- **Per dataset:** errors fall from {report['by_dataset'][0]['base']['errors']} "
        f"to {report['by_dataset'][0]['gate']['errors']} (FF++/RTFS val), "
        f"{report['by_dataset'][1]['base']['errors']} to "
        f"{report['by_dataset'][1]['gate']['errors']} (Celeb-DF v2 val), and "
        f"{report['by_dataset'][2]['base']['errors']} to "
        f"{report['by_dataset'][2]['gate']['errors']} (DFDC sample-400); "
        "all three datasets lose coverage (table above).",
        "- **Scope:** validation-only check on the fixed 822 cached validation "
        "embeddings from `common.datasets()`. The owner clips (§7–§8) were not "
        "used to choose or evaluate this gate, and the 0.25 threshold is "
        "pre-specified, not tuned.",
    ]
    return "\n".join(lines)


def disagreement_sweep_table(report):
    sw = report["sweep"]
    b = report["pooled"]["base"]
    lines = [
        "| Disagreement threshold | Confident | Coverage | Coverage ≥ 0.75 floor | Errors | FN | FP | Δ errors vs base |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
        f"| Conservative alone (no gate) | {b['confident']} | "
        f"{b['coverage']:.4f} | yes | {b['errors']} | {b['fn']} | "
        f"{b['fp']} | — |",
    ]
    for s in sw["pooled"]:
        met = "yes" if s["coverage_floor_met"] else "no"
        lines.append(
            f"| {s['threshold']:.2f} | {s['confident']} | "
            f"{s['coverage']:.4f} | {met} | {s['errors']} | {s['fn']} | "
            f"{s['fp']} | {s['delta']['errors']:+d} |"
        )
    return "\n".join(lines)


def disagreement_sweep_notes(report):
    sw = report["sweep"]
    pts = sw["pooled"]
    b = report["pooled"]["base"]
    floor = sw["coverage_floor"]
    lowest_fp = min(pts, key=lambda s: (s["fp"], s["errors"]))
    highest_cov = max(pts, key=lambda s: s["coverage"])
    covs = ", ".join(f"{s['coverage']:.4f}" for s in pts)
    fps = ", ".join(str(s["fp"]) for s in pts)
    fns = ", ".join(str(s["fn"]) for s in pts)
    errs = ", ".join(str(s["errors"]) for s in pts)
    detail = "; ".join(
        f"t = {s['threshold']:.2f}: errors {s['errors']} "
        f"({s['fn']} FN / {s['fp']} FP), coverage {s['coverage']:.4f}"
        for s in pts
    )
    lines = [
        f"- **Sweep setup:** same pooled 822 validation videos, deployed heads, "
        f"conservative point (w = 0.50, t = 0.35, band ±0.15); thresholds "
        f"0.35 / 0.45 / 0.55. Selection rule: coverage ≥ {floor:.2f}, then "
        "lowest FP. Validation-only; no owner clips were read or used.",
        f"- **Sweep result:** {detail}.",
        f"- **Recommendation: none of 0.35 / 0.45 / 0.55 qualifies.** Every "
        f"swept point is below coverage {floor:.2f}; the highest is "
        f"{highest_cov['threshold']:.2f} at {highest_cov['coverage']:.4f} "
        f"({100 * (floor - highest_cov['coverage']):.2f} pp short). The "
        f"lowest-FP swept point is {lowest_fp['threshold']:.2f} with FP "
        f"{lowest_fp['fp']} ({lowest_fp['fn']} FN, {lowest_fp['errors']} "
        f"errors), but coverage is only {lowest_fp['coverage']:.4f} "
        f"({100 * (floor - lowest_fp['coverage']):.2f} pp below the floor). "
        "Reaching coverage ≥ 0.75 would require a disagreement threshold "
        "above 0.55, which was not in this sweep and is not recommended here.",
        f"- **Versus conservative alone:** all three thresholds reduce FP "
        f"({b['fp']} → {fps}), FN ({b['fn']} → {fns}), errors ({b['errors']} "
        f"→ {errs}) and coverage ({b['coverage']:.4f} → {covs}). If the floor "
        "were relaxed to 0.70, 0.35 would be the lowest-FP swept choice; "
        f"under the stated {floor:.2f} floor no swept point is eligible.",
    ]
    return "\n".join(lines)


def main():
    stress = json.loads((RES / "stress.json").read_text())
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("{{STRESS_TABLE}}", stress_table(stress))
    text = text.replace("{{STRESS_NOTES}}", stress_notes(stress))
    text = text.replace("{{GEN_TABLE}}", gen_table(stress))
    cons_path = RES / "conservative_check.json"
    pulse_path = RES / "pulse_measurement.json"
    if "{{FOLLOWUP_CONSERVATIVE}}" in text or "{{FOLLOWUP_CONSERVATIVE_NOTES}}" in text:
        if cons_path.exists():
            cons = json.loads(cons_path.read_text(encoding="utf-8"))
            text = text.replace("{{FOLLOWUP_CONSERVATIVE}}", followup_conservative(cons))
            text = text.replace("{{FOLLOWUP_CONSERVATIVE_NOTES}}",
                                followup_conservative_notes(cons))
        else:
            raise SystemExit("REPORT.template.md needs conservative_check.json")
    if "{{FOLLOWUP_PULSE}}" in text or "{{FOLLOWUP_PULSE_NOTES}}" in text:
        if pulse_path.exists():
            pulse = json.loads(pulse_path.read_text(encoding="utf-8"))
            text = text.replace("{{FOLLOWUP_PULSE}}", followup_pulse(pulse))
            text = text.replace("{{FOLLOWUP_PULSE_NOTES}}",
                                followup_pulse_notes(pulse))
        else:
            raise SystemExit("REPORT.template.md needs pulse_measurement.json")
    if "{{OWNER_CLIPS}}" in text or "{{OWNER_CLIPS_NOTES}}" in text:
        owner_path = RES / "owner_clips.json"
        if owner_path.exists():
            owner = json.loads(owner_path.read_text(encoding="utf-8"))
            text = text.replace("{{OWNER_CLIPS}}", owner_clips(owner))
            text = text.replace("{{OWNER_CLIPS_NOTES}}", owner_clips_notes(owner))
        else:
            raise SystemExit("REPORT.template.md needs owner_clips.json")
    need_1080 = any(tok in text for tok in (
        "{{OWNER_1080_CLIPS}}", "{{OWNER_1080_NOTES}}",
        "{{OWNER_COMPARISON}}", "{{OWNER_COMPARISON_NOTES}}"))
    if need_1080:
        owner_1080_path = RES / "owner_clips_1080.json"
        owner_base_path = RES / "owner_clips.json"
        if not owner_1080_path.exists() or not owner_base_path.exists():
            raise SystemExit("REPORT.template.md needs owner_clips_1080.json "
                             "and owner_clips.json")
        owner_1080 = json.loads(owner_1080_path.read_text(encoding="utf-8"))
        owner_base = json.loads(owner_base_path.read_text(encoding="utf-8"))
        text = text.replace("{{OWNER_1080_CLIPS}}", owner_clips(owner_1080))
        text = text.replace("{{OWNER_1080_NOTES}}", owner_clips_notes(owner_1080))
        text = text.replace("{{OWNER_COMPARISON}}",
                            owner_comparison(owner_base, owner_1080))
        text = text.replace("{{OWNER_COMPARISON_NOTES}}",
                            owner_comparison_notes(owner_base, owner_1080))
    need_disagreement = any(tok in text for tok in (
        "{{DISAGREEMENT_TABLE}}", "{{DISAGREEMENT_NOTES}}",
        "{{DISAGREEMENT_SWEEP_TABLE}}", "{{DISAGREEMENT_SWEEP_NOTES}}"))
    if need_disagreement:
        dg_path = RES / "disagreement_gate.json"
        if not dg_path.exists():
            raise SystemExit("REPORT.template.md needs disagreement_gate.json")
        dg = json.loads(dg_path.read_text(encoding="utf-8"))
        text = text.replace("{{DISAGREEMENT_TABLE}}", disagreement_table(dg))
        text = text.replace("{{DISAGREEMENT_NOTES}}",
                            disagreement_notes(dg))
        text = text.replace("{{DISAGREEMENT_SWEEP_TABLE}}",
                            disagreement_sweep_table(dg))
        text = text.replace("{{DISAGREEMENT_SWEEP_NOTES}}",
                            disagreement_sweep_notes(dg))
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} chars)")


if __name__ == "__main__":
    main()
