# Sources and notices

The source revisions are listed in `third_party/sources.json`. Each bundled
repository includes its upstream license.

- **AnomalyDINO** - Simon Damm, Mike Laszkiewicz, Johannes Lederer, Asja Fischer.
  WACV 2025. Apache 2.0 code. Official detection, augmentation, image processing,
  mask generation, and score/map helpers are used directly. Revision and URL:
  `third_party/sources.json`. The upstream source is not modified.
- **DINOv2** - Maxime Oquab et al., TMLR 2024. Meta's official ViT-S/14 source and
  pretrained weights. See `third_party/dinov2/LICENSE` and `MODEL_CARD.md`.
  Only original DINOv2 ViT-S/14 is used, not the optional biomedical models.
- **VisA / SPot-the-Difference** - Yang Zou, Jongheon Jeong, Latha Pemula,
  Dongqing Zhang, Onkar Dabeer, ECCV 2022. VisA images are CC BY 4.0. The official
  preparation repository supplies the 1cls split and preparation script; its code
  license is retained in `third_party/spot-diff`. Figures derived from VisA must
  retain this attribution.
- **CVPR author kit** - The official CVPR 2027 LaTeX style and IEEE bibliography
  style are retained without layout changes. Original headers retain attribution.
- **FAISS, PyTorch, torchvision, NumPy, SciPy, scikit-learn, OpenCV, Pillow,
  Matplotlib, pandas, Gradio, imageio-ffmpeg** - Used as dependencies, not copied
  into our source. Their own licenses apply.
- **ChatGPT and OpenAI Codex** - The report and the AI-use declaration and prompt
  list in `docs/` describe their use.
