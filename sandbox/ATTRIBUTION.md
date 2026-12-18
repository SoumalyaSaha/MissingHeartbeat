# Auxiliary appearance experiment

Both pinned Hugging Face cards declared `license: mit` on 2026-12-18.
This was checked before downloading the weights. SHA-256 checks in
`fetch.py` cover both weight files, the two imported MoonViT modules and
the face detector. No weights, upstream model code or images are distributed.

* Microsoft X-CLIP, Ni et al., [Expanding Language-Image Pretrained Models for General Video Recognition](https://arxiv.org/abs/2208.02816).
  [Pinned model card](https://huggingface.co/microsoft/xclip-base-patch32/blob/a2e27a78a2b5d802e894b8a1ef14f3a8ce490963/README.md).
  [VideoX](https://github.com/microsoft/VideoX/tree/master/X-CLIP) provides the
  Microsoft MIT notice retained in [LICENSE-XCLIP](LICENSE-XCLIP).
* Moonshot AI, MoonViT-SO-400M, standalone vision encoder from Kimi-VL.
  [Pinned model card](https://huggingface.co/moonshotai/MoonViT-SO-400M/blob/a889d399ff2306053e4e28d499d3b8f97d3e5007/README.md).
  [Kimi-VL technical report](https://arxiv.org/abs/2504.07491).
  The pinned model repository declares MIT without a standalone LICENSE file.
  [LICENSE-MoonViT](LICENSE-MoonViT) records the MIT terms with attribution.
* Shiqi Yu, [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
  March 2023 ONNX face detector, [MIT notice](LICENSE-YuNet).
