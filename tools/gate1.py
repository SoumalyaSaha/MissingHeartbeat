"""Dev-only gate and method comparison. Label 0 (real) is AUC positive."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppg import extract as ex


def snr(w, fps):
    n = w.shape[1]
    f = np.fft.rfftfreq(n, 1 / fps)
    power = abs(np.fft.rfft(w * np.hanning(n))) ** 2
    band = power[:, (f >= 0.7) & (f <= 3)]
    peak = band.max(1)
    db = 10 * np.log10(peak / np.maximum(band.sum(1) - peak, 1e-15))
    return np.r_[db, db.mean()]


def grouped_interval(d, draws=5000):
    """Resample source groups within each dataset, retaining all their clips."""
    rng = np.random.default_rng(42)
    weights = np.zeros((draws, len(d)), dtype=np.int16)
    for domain in d.dataset.unique():
        mask = d.dataset.to_numpy() == domain
        groups, ix = np.unique(d.group.to_numpy()[mask], return_inverse=True)
        size = len(groups)
        weights[:, mask] = rng.multinomial(size, np.full(size, 1 / size), draws)[:, ix]
    y = d.label.to_numpy() == 0
    c = d.coherence.to_numpy()
    diffs = c[y, None] - c[None, ~y]
    wins = (diffs > 0) + 0.5 * (diffs == 0)
    a, b = weights[:, y], weights[:, ~y]
    count = a.sum(1) * b.sum(1)
    total = np.einsum("ij,jk,ik->i", a, wins, b)
    valid = count > 0
    return np.quantile(total[valid] / count[valid], [0.025, 0.975])


def summarize(records, out):
    import pandas as pd

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No valid dev windows")
    df.to_csv(out / "scores.csv", index=False)
    rows = []
    for (method, roi), d in df.groupby(["method", "roi"]):
        y = d.label.to_numpy() == 0
        c = d.coherence.to_numpy()
        row = dict(
            method=method,
            roi=roi,
            auc=roc_auc_score(y, c),
            gap=c[y].mean() - c[~y].mean(),
        )
        for label, side in [(y, "real"), (~y, "fake")]:
            row[side + "_n"] = label.sum()
            for key in ["coherence", "snr_db"]:
                v = d[key].to_numpy()[label]
                for stat, value in zip(
                    ["mean", "sd", "q25", "median", "q75"],
                    [v.mean(), v.std(ddof=1), *np.percentile(v, [25, 50, 75])],
                ):
                    row[f"{side}_{key}_{stat}"] = value
        row["auc_lo"], row["auc_hi"] = grouped_interval(d)
        for domain, g in d.groupby("dataset"):
            if g.label.nunique() == 2:
                row[domain + "_auc"] = roc_auc_score(g.label == 0, g.coherence)
        # Compare each matched original only with its own manipulations.
        matched = []
        for _, group in d.groupby("source"):
            originals = group[group.label == 0].coherence
            fakes = group[group.label == 1].coherence
            if len(originals) == 1 and len(fakes):
                delta = originals.iloc[0] - fakes.to_numpy()
                matched.append(
                    (delta.mean(), ((delta > 0) + 0.5 * (delta == 0)).mean())
                )
        if matched:
            row["paired_sources"] = len(matched)
            row["paired_gap"], row["paired_win_rate"] = np.mean(matched, axis=0)
            row["sources_positive"] = sum(gap > 0 for gap, _ in matched)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    print(
        table[
            [
                "method",
                "roi",
                "auc",
                "gap",
                "real_n",
                "real_coherence_mean",
                "real_snr_db_mean",
                "fake_n",
                "fake_coherence_mean",
                "fake_snr_db_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, action="append")
    ap.add_argument(
        "--sample", type=Path, help="Ordered SHA-256 path keys from a prior dev run"
    )
    ap.add_argument("--data", type=Path, default=Path("D:/datasets"))
    ap.add_argument("--out", type=Path, default=ROOT / "results/dev_gate")
    ap.add_argument(
        "--full", action="store_true", help="Compare all methods on up to 50 per class"
    )
    args = ap.parse_args()
    manifests = args.manifest or [
        ROOT / "data/manifest_ffpp.csv",
        ROOT / "data/manifest_rtfs.csv",
    ]
    rows = {}
    for manifest in manifests:
        with manifest.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["split"] not in ("val", "validation", "dev"):
                    continue
                key = hashlib.sha256(Path(row["path"]).as_posix().encode()).hexdigest()
                rows[key] = dict(row, key=key)
    if args.sample:
        pool = [rows[key] for key in args.sample.read_text().splitlines()]
    else:
        pool = [r for r in rows.values() if (args.data / r["path"]).is_file()]
    limit = 50 if args.full else 10
    selected = [
        r for label in "01" for r in [v for v in pool if v["label"] == label][:limit]
    ]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample.txt").write_text("".join(r["key"] + "\n" for r in selected))
    sources = {
        Path(r["path"]).stem: i for i, r in enumerate(selected) if r["label"] == "0"
    }
    groups = {g: i for i, g in enumerate(sorted({r["group_id"] for r in selected}))}
    records = []
    with PdfPages(out / "windows.pdf") as pdf:
        for i, row in enumerate(selected):
            label = int(row["label"])
            path = args.data / row["path"]
            stem = path.stem
            domain = Path(row["path"]).parts[0]
            if domain == "ffpp":
                source = sources.get(stem.split("_")[0])
            else:
                source = next(
                    (j for key, j in sources.items() if len(key) > 3 and key in stem),
                    None,
                )
            try:
                waves, fps, n, stats = ex.analyze(path)
            except ValueError as err:
                print("Excluded", i, label, err)
                continue
            for method in ex.METHODS if args.full else [ex.DEFAULT]:
                w = waves[method][:, :n]
                for roi, c, s in zip((*ex.ROIS, "all"), ex.coherence(w), snr(w, fps)):
                    records.append(
                        dict(
                            clip=i,
                            label=label,
                            method=method,
                            roi=roi,
                            coherence=c,
                            snr_db=s,
                            fps=fps,
                            frames=n,
                            source=source,
                            dataset=domain,
                            group=groups[row["group_id"]],
                            **stats,
                        )
                    )
            fig, ax = plt.subplots(figsize=(10, 3.8))
            for k, name in enumerate(ex.ROIS):
                ax.plot(
                    np.arange(n) / fps,
                    waves[ex.DEFAULT][k, :n] - 5 * k,
                    lw=1.2,
                    label=name.replace("_", " "),
                )
            ax.set(
                title=f"{ex.DEFAULT}   /   {'Fake' if label else 'Real'}   /   Clip {i:02d}",
                xlabel="Seconds",
                ylabel="Standardized amplitude (offset)",
                yticks=[],
            )
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    summarize(records, out)


if __name__ == "__main__":
    main()
