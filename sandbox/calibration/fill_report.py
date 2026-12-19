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


def main():
    stress = json.loads((RES / "stress.json").read_text())
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text.replace("{{STRESS_TABLE}}", stress_table(stress))
    text = text.replace("{{STRESS_NOTES}}", stress_notes(stress))
    text = text.replace("{{GEN_TABLE}}", gen_table(stress))
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} chars)")


if __name__ == "__main__":
    main()
