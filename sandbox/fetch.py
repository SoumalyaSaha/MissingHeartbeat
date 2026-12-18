"""Run from repository root before extraction. Downloads into ignored cache only."""
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

cache = Path("sandbox/cache")
moon = cache / "moon"
moon.mkdir(exist_ok=True, parents=True)


def get(url, path, digest=None):
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    if digest:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest.lower():
                raise ValueError(f"Bad SHA-256 for {path}")


def model(name, revision, dest, hashes):
    url = f"https://huggingface.co/{name}/resolve/{revision}/"
    get(url + "README.md", dest / "README.md")
    header = (dest / "README.md").read_text(encoding="utf-8").split("---")[1]
    if "license: mit" not in header.splitlines():
        raise ValueError(f"Check license for {name}")
    for filename in ["config.json", "preprocessor_config.json", *hashes]:
        get(url + filename, dest / filename, hashes.get(filename))


model("microsoft/xclip-base-patch32", "a2e27a78a2b5d802e894b8a1ef14f3a8ce490963", cache, {
    "model.safetensors": "abf286e8cdd0612761c3e42d3a55eca998382dfa67a04a0f3fdcdfa4f150cdbb"})
model("moonshotai/MoonViT-SO-400M", "a889d399ff2306053e4e28d499d3b8f97d3e5007", moon, {
    "configuration_moonvit.py": "AB2557BA6E169B370A5136915F91264C1D694678D0F7FE40854C7325986B7A12",
    "modeling_moonvit.py": "3BAD36CABBA8740F9545BE8D8DC6459C3EC92499C30F286EA1F45DE58D1D688D",
    "model.safetensors": "a375216ea19430d70c8f68d4d205fae011f1b2ad9a124238bcd7006324e1fdde"})
get("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx", cache / "face.onnx",
    "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4")
