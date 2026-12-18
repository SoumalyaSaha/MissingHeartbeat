"""Confirm the original Youden threshold and build an isolated runtime cache."""
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve
from celeb import combined, WORK, CACHE
from rescue_fit import load, scores


def main():
    recipe = json.loads(Path("sandbox/rescue.json").read_text())["recipe"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-validation", action="store_true")
    parser.add_argument("--dfdc", type=Path, help="Folder with the two fitted DFDC heads")
    args = parser.parse_args()
    if args.dfdc:
        recipe = json.loads((args.dfdc / "recipe.json").read_text())
        assert recipe == json.loads(Path("sandbox/dfdc_results.json").read_text())["recipe"]
        for key in ("xclip", "moon"):
            assert (args.dfdc / (key+".npz")).is_file()
    if args.check_validation and not args.dfdc:
        verify_cutoff(recipe)
    prepare(recipe, args.dfdc)


def verify_cutoff(recipe):
    val = [r for r in combined() if r["split"] == "val"]
    y = [int(r["label"]) for r in val]
    probs = []
    for key in ["xclip", "moon"]:
        with np.load(WORK / (recipe[key]+".npz")) as head:
            probs.append(scores(head, load(val, key)))
    w = recipe["xclip_weight"]
    fpr, tpr, t = roc_curve(y, w*probs[0]+(1-w)*probs[1], drop_intermediate=False)
    j = np.argmax(tpr - fpr)
    cutoff = float((t[j]+t[j+1])/2)
    assert abs(cutoff - recipe["threshold"]) < 1e-8
    print("Validation rows, Youden cutoff and abstention bounds", len(y), cutoff, cutoff-.1, cutoff+.1)


def prepare(recipe, folder=None):
    dest = Path("models/appearance")
    files = ["model.safetensors", "config.json", "preprocessor_config.json", "face.onnx",
             "moon/model.safetensors", "moon/config.json", "moon/configuration_moonvit.py",
             "moon/modeling_moonvit.py"]
    for name in files:
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.exists() and target.samefile(CACHE / name):
            continue
        tmp = target.with_suffix(target.suffix + ".new")
        try:
            os.link(CACHE / name, tmp)
        except OSError:
            shutil.copyfile(CACHE / name, tmp)
        tmp.replace(target)
    for name in ("xclip", "moon"):
        shutil.copyfile(folder / (name+".npz") if folder else WORK / (recipe[name]+".npz"), dest / (name+".npz"))
    (dest / "recipe.json").write_text(json.dumps(recipe))


if __name__ == "__main__":
    main()
