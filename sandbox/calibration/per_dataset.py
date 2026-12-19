"""Task 1: per-dataset AUC and confident-error counts.

Run from the repository root:
    python sandbox/calibration/per_dataset.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

OUT = common.ROOT / "results" / "calibration" / "per_dataset.json"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    report = {"settings": {}, "datasets": {}}
    for label, kind, settings in (
        ("deployed", "deployed", common.DEPLOYED),
        ("ff_rtfs_heads", "ff_rtfs", common.FF_RTFS),
    ):
        report["settings"][label] = {"heads": kind, **settings}
        report["datasets"][label] = {}
        print(f"\n=== {label} heads, w={settings['xclip_weight']}, "
              f"t={settings['threshold']:.4f}, band=+/-{settings['band']}")
        print(f"{'dataset':<18}{'n':>5}{'auc':>8}{'cov':>7}{'conf':>6}"
              f"{'err':>5}{'err/100':>9}{'fake missed':>13}{'real flagged':>14}")
        for ds in common.datasets():
            row, _ = common.summarise(ds, kind, settings)
            report["datasets"][label][ds["name"]] = row
            print(f"{ds['name']:<18}{row['n']:>5}{row['auc']:>8.4f}"
                  f"{row['coverage']:>7.2f}{row['confident']:>6}{row['errors']:>5}"
                  f"{row['errors_per_100']:>9.2f}"
                  f"{row['fake_missed_confident']:>13}"
                  f"{row['real_flagged_confident']:>14}")
            if "by_source" in row:
                for source, part in row["by_source"].items():
                    print(f"  {source:<16}{part['n']:>5}{part['auc']:>8.4f}")
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
