"""Score the ten original files on a running experiment server, using the saved baseline."""
import argparse
import json
from pathlib import Path

import requests


def evaluate(endpoint, path):
    with path.open("rb") as f:
        response = requests.post(endpoint + "/analyze", files={"file": f}, timeout=600)
    response.raise_for_status()
    d = response.json()
    if d.get("verdict_basis") == "unavailable":
        raise RuntimeError(f"Analysis failed for {path.name}")
    return {k: v for k, v in d.items() if k not in
            ("ppg_map_png_base64", "frame_png_base64", "waveforms")}


def counts(results):
    errors = abstentions = 0
    for key, d in results.items():
        expected = "REAL" if key.startswith("real_") else "FAKE"
        if d["label"] == "LOW CONFIDENCE":
            abstentions += 1
        elif d["label"] != expected:
            errors += 1
    return errors, abstentions


def report(results):
    baseline = json.loads(Path("sandbox/dfdc_uploads.json").read_text())
    recipe = json.loads(Path("sandbox/dfdc_results.json").read_text())["recipe"]
    assert len(results) == 10 and results.keys() == baseline.keys()
    for key, d in results.items():
        if d.get("threshold") is not None:
            assert d["threshold"] == recipe["threshold"]
        if d["coherence"] is None:
            assert d["label"] == "LOW CONFIDENCE" and d["message"]
        print(key, baseline[key]["verdict_score"], d["prob_fake"], d["label"])
    old, new = counts(baseline), counts(results)
    print("Errors and abstentions", old, new)
    print("Gate passed", new[0] <= old[0] and new[1] < old[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://localhost:8011")
    args = parser.parse_args()
    results = {}
    for prefix, folder in [("real_", "D:/datasets/camera_test"), ("source_fake_", "D:/replay_sources")]:
        for i in range(1, 6):
            key = prefix + str(i)
            results[key] = evaluate(args.endpoint, Path(folder) / (key + ".mp4"))
    report(results)
    Path("sandbox/window_results.json").write_text(json.dumps(results, indent=2)+"\n")
