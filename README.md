# Few-shot industrial visual anomaly detection

AIAA 3201 Project 2 · Tom Juan-Wen Nahn and Anna Agnes J. Raes

Given a few defect-free reference images, the system scores a new product
image, makes an OK/NG decision, and highlights possible defects. We compare a
closest-template RGB baseline with official AnomalyDINO and compressed banks
built from frozen DINOv2 ViT-S/14 features. Our block-medoid method keeps one
observed patch from each 2 × 2 block. A follow-up greedy selector uses the
same patch budget.

[Report](report/main.pdf) · [Recorded demo](output/demo/app_interaction.mp4) ·
[Project guide](docs/START_HERE.md)

## Four-shot results

| Method | Image AUROC | Pixel AUROC | Reference storage (MiB) | NVIDIA A30 (ms/image) |
| --- | ---: | ---: | ---: | ---: |
| RGB template | 58.47% | 77.48% | 91.49 | 221.3 |
| AnomalyDINO, full bank | 96.15% | 98.09% | 59.75 | 753.1 |
| Block medoids, quarter bank | 95.31% | 97.80% | 15.00 | 265.7 |
| Greedy selection within 4 × 4 tiles, quarter bank | 95.84% | 97.88% | 15.00 | Unmeasured |
| Greedy selection, quarter bank | 96.13% | 98.01% | 15.00 | Unmeasured |

AUROC averages the six VisA categories equally across three reference seeds.
Storage counts one copy of the RGB templates or DINO reference vectors. A30
timings use seed zero and 20 images per category, and include feature extraction
for the DINO methods and CPU nearest-neighbor search. Block medoids reduced
storage by about 75% and ran 2.8× faster on the A30 at a cost of 0.84 image-AUROC
points. Greedy selection recovered near-full mean image AUROC at the same reduced
storage. [Accuracy data](results/main/summary.csv) ·
[A30 benchmark](results/main/benchmarks/cuda_0.json)

With one, two, four, and eight normal references, whole-view greedy reached
94.60%, 95.39%, 96.13%, and 96.67% mean image AUROC. The full bank reached
94.61%, 95.33%, 96.15%, and 96.62%. Greedy's mean pixel AUROC was slightly
lower at every shot count. Each comparison uses six categories and three seeds.

A matched Apple MPS rerun averaged 166.9 ms/image for the full bank, 137.9 for
medoids, and 137.7 for greedy. It used the same four-shot, seed-zero setting
and timed the same 20 images per category for each bank. Timing starts after
bank construction. [Apple MPS benchmark](results/main/benchmarks/mps_bank_comparison.json)

On the same Mac, constructing a four-shot bank from cached reference features
took 0.49 s for the full bank, 0.56 s for medoids, and 0.77 s for greedy. These
are medians across the 18 category and seed settings, with three timed builds
per setting. [Bank construction benchmark](results/main/benchmarks/bank_build.json)

## Install

Use Python 3.12. From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/bootstrap_sources.py
python -m pytest -q
```

`requirements-macos-lock.txt` records the macOS environment used for the main
experiments. On Linux, install the CUDA-enabled PyTorch and torchvision wheels
for the host before installing the requirements. The frozen backbone can run on
CUDA, Apple MPS, or CPU. Neighbor search uses CPU FAISS.

## Data and weights

```bash
python scripts/prepare.py
```

The script downloads the original [VisA archive](https://github.com/amazon-science/spot-diff)
and [DINOv2 ViT-S/14 weights](https://github.com/facebookresearch/dinov2), validates
archive paths, and runs the official `spot-diff/utils/prepare_data.py` with the
official `split_csv/1cls.csv`. No account or application is needed for this archive.
The model loader uses local pinned source and local weights, so experiment
inference does not need network access. Set `DINO_WEIGHTS=/path/to/weights.pth`
to override the default. Source revisions are in `third_party/sources.json`.
The released data and weight checksums are in `provenance/provenance.json`.

Expected structure:

```text
data/VisA_pytorch/1cls/candle/
  train/good/*.JPG
  test/good/*.JPG
  test/bad/*.JPG
  ground_truth/bad/*.png
weights/dinov2_vits14_pretrain.pth
```

Only `candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, and `pipe_fryum` are
evaluated. The archive contains the other six categories, which are unused.

## Reproduce the required experiments

The reported measurements are in `results/main`. For a full rerun on an
existing CUDA machine, start from a fresh copy of the source release, activate
the Python environment described above, and run:

```bash
bash scripts/run_gpu.sh
```

This prepares VisA and runs all 414 settings, the matched CUDA benchmark, and
the error and bank-coverage analyses under `results/reproduction-cuda`.
Regenerated figures are in `results/reproduction-cuda/figures`. Repeating the
command resumes that run. The project report is available at
[`report/main.pdf`](report/main.pdf).

For a smoke test or to run on another device, prepare the data as above and use
the following commands. Replace `cuda:0` with `mps` on Apple Silicon or
`cpu` for a CPU run.

```bash
# First check one complete category/shot/seed, including native-resolution pixel AUROC.
python -m industrial_ad.run --categories candle --shots 1 --seeds 0 --device auto --output results/smoke

# Required 6 categories x 4 shot counts x 3 seeds x 3 methods = 216 runs.
python -m industrial_ad.run --device cuda:0 --output results/reproduction --benchmark-images 0

# Controlled Part 3 ablations at 4 shots, all six categories, three seeds.
python -m industrial_ad.run --device cuda:0 --output results/reproduction \
  --shots 4 --methods random25 medoid50 tile25 --cache-only --benchmark-images 0

# Additional same-budget control using the already cached features and masks.
python -m industrial_ad.run --device cuda:0 --output results/reproduction \
  --shots 1 2 4 8 --methods coreset25 --cache-only --benchmark-images 0

# Smoothing-only RGB comparison reported in the morphology ablation.
python -m industrial_ad.run --device cuda:0 --output results/reproduction \
  --methods template_raw --benchmark-images 0

python scripts/benchmark.py --results results/reproduction --device cuda:0 --images 20 --update-results
python -m industrial_ad.summarize --output results/reproduction
python scripts/analyze_errors.py --results results/reproduction
python scripts/compare_rgb_pooling.py --results results/reproduction
python scripts/analyze_coverage.py --results results/reproduction --device cuda:0 --include-coreset --cache-only
python scripts/make_visuals.py --results results/reproduction --output-dir results/reproduction/figures --report-cases
```

To reproduce the four-shot RGB alignment ablation across all three seeds, run:

```bash
python -m industrial_ad.run --shots 4 --seeds 0 1 2 --device cpu \
  --methods template template_aligned --benchmark-images 0 --output results/reproduction-alignment
python scripts/analyze_errors.py --results results/reproduction-alignment
```

The aligned variant uses grayscale ECC translation on the selected template,
with a fixed displacement limit of 5% per axis. It uses the same scoring and
postprocessing as the main RGB baseline and recalibrates on the same held-out
normal images. [Saved alignment results](results/main/analysis/rgb_alignment) ·
[Paired comparisons](results/main/analysis/rgb_alignment/comparison.csv)

A separate four-shot check keeps the original RGB maps and uses the highest
mean difference in a 14 × 14 window as the image score. With thresholds fitted
on the same calibration files, this gave 56.74% image AUROC, 258/327
large-defect misses and 56/1,080 normal false alarms. The original top-1% score
gave 58.47%, 256/327 and 33/1,080. The pixel scores are identical.
[Paired RGB pooling results](results/main/analysis/rgb_pooling/per_run.csv)

Runs resume at completed category/shot/seed/method boundaries. A run is marked
complete only after metrics and predictions are saved. Feature caching avoids
repeating the frozen transformer for identical image contents. The cache includes
the weight hash and resolution, and stores float32 features. Atomic cache writes
use a process-specific temporary filename. Concurrent experiments must write
different category/shot/seed/method folders.

`--image-only` is a diagnostic option; those runs **do not count** toward the final
matrix. Use a different output directory for diagnostics. Do not overwrite a
completed image-only run with a final run; create a new directory or remove that
diagnostic run explicitly.

## Reproduction details

- The first 20 normal training filenames in sorted order are calibration-only.
  They never enter references, PCA fitting across images, or bank compression.
- After that exclusion, use the official code's deterministic contiguous slices:
  `eligible[seed * shots : (seed + 1) * shots]`. Seeds are 0, 1, 2. Selections for
  different shot counts are not necessarily nested; this is the official policy.
- Shared references are recorded in the manifest and each run's `references.json`.
  Augmented rotations do not count as additional shots.
- Official smaller-edge resize 448, bicubic interpolation, ImageNet normalization,
  top-left crop to multiples of 14, eight rotations, PCA test masking, unmasked
  reference bank, normalized squared L2 distance divided by two, and the official
  floor-based top 1% image score are preserved.
- Official runs invoke `src.detection.run_anomaly_detection` from the pinned
  repository. An input view enforces the shared reference selection. A wrapper
  caches features and redirects unconditional CUDA synchronization on CPU/MPS.
  The first test image is checked against the demo inference implementation.
- The PCA randomized SVD seed is derived from image contents and held fixed
  across methods. This stabilizes the official masking algorithm; it is disclosed
  as an execution adaptation rather than claimed as an upstream default.
- `medoid25` retains an actual L2-normalized patch nearest the mean of each
  2 x 2 block within each rotated reference. It is a local restricted medoid,
  not a global k-means model or exact global coreset. `medoid50` uses 1 x 2
  blocks. `random25` and `coreset25` match the `medoid25` count in each reference
  view. The PatchCore-inspired greedy control starts with the patch nearest the
  view mean and repeatedly takes the patch farthest from its nearest retained
  neighbor. It operates on each view independently in the original normalized
  feature space. Its reported results use the saved feature and mask cache.
  `tile25` applies the same selection rule within each 4 × 4 tile, with the
  same total vector budget, including partial tiles at the image edges.
- Template difference uses the same reference images, rotations, resize, and crop.
  It chooses the closest template by mean absolute RGB difference, averages the
  RGB channel differences, and smooths with sigma 1 at input resolution.
- Native-resolution pixel maps use the official bilinear resize and Gaussian
  sigma 4. Pixel AUROC includes **all** test pixels, with all-zero normal masks.
  Scores are float32 for saved maps and metric ranking. No per-image score
  stretching, pixel subsampling, histogram approximation, or test-label tuning.
- Image AUROC is calculated within each category. Categories receive equal
  weight within a seed, followed by mean and population SD (`ddof=0`) across seeds.
  Per-category tables also include seed counts so incomplete rows are visible.
- Uncached timing includes file decoding, preprocessing, DINO features where used,
  PCA masking, CPU neighbor search, and native map construction. Three warm-ups
  are excluded; ten evenly spaced test images are measured by default. Exact
  device details and peak CUDA allocated memory are recorded. MPS has no CUDA
  memory measurement, so that field is null rather than zero. The separate
  benchmark records MPS tensor/driver maxima sampled every 5 ms over five
  forwards; these are lower bounds on the true peak, explicitly labeled as such.
- Bank bytes refer to the float32 vectors in one bank copy; our NumPy bank and
  CPU FAISS index each hold a copy. GPU memory is separate. Pixel-metric working
  files and feature-cache storage are not deployment memory.

For a clean timing comparison, run `scripts/benchmark.py` after evaluation and
other heavy work have finished. It measures the RGB baseline, full DINO bank,
and quarter-bank medoids at four shots and seed zero, with 20 uncached timed
images per category and method. This
separates efficiency measurement from the cached feature/evaluation workflow.

## Demo

```bash
python -m industrial_ad.demo --device auto
```

Open `http://127.0.0.1:7860`. Choose the category, reference count, seed, and method;
upload a product image; click **Inspect image**. The app shows the raw anomaly
score, calibrated OK/NG decision, pixel heatmap, overlay, and threshold metadata.
Its heatmap scale comes from calibration images and is fixed across inspected
images. Scores are not probabilities. Thresholding is not used for AUROC.

[The app recording](output/demo/app_interaction.mp4) shows uploads of a normal
candle and a defective candle, with the resulting decisions and heatmaps.

## Report and experimental records

The LaTeX source under `report/` uses the official CVPR 2027 author kit in camera-ready mode.
Build with `latexmk -pdf main.tex` from that directory.
`python scripts/build_report.py --results results/main` also copies the compiled
report to `output/pdf/project_report.pdf` after regenerating tables from the
saved results. Recreating figures from a new run requires that run's anomaly
maps.

The 414 saved runs include 216 main settings, 72 view-wide greedy runs, 54
four-shot controls (random, half-size medoids, and tiled greedy), and 72
smoothing-only RGB runs. Each run records its
references, thresholds, scores, and metrics. The analysis files include defect-size
miss rates, normal false alarms, and reference coverage. [Saved runs](results/main) ·
[Analysis](results/main/analysis)

## Attribution and AI use

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), the report bibliography,
the [AI-use declaration](docs/AI_Use_Declaration_CV-project_Anna_and_Tom.pdf),
and the [prompt list](docs/Prompt_List_CV_project_Anna_And_Tom.pdf).
The vendored repositories retain their original license files.

## Representative visuals

![Normal-only inspection pipeline](report/figures/pipeline.png)

![Five measured difficult examples with ground truth and method comparisons](report/figures/qualitative.png)

The qualitative figure compares the RGB baseline and all three DINO banks at
four shots, with zooms and calibrated decisions. The DINO banks share one
heatmap scale and RGB uses its own fixed scale. Read the accompanying
filenames, decisions, and thresholds in `report/figures/qualitative_cases.json`.
VisA images and masks are attributed to Zou et al., ECCV 2022, CC BY 4.0.

The evaluation builds each reference bank from normal images and fits its
threshold on separate calibration images. DINOv2 remains frozen throughout.
