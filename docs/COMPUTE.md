# Compute and setup

The project supports CPU, Apple MPS, and NVIDIA CUDA. A CUDA GPU is useful for
the full experiment matrix and for measuring PyTorch CUDA allocator peaks.
On a shared cluster, use an existing allocation and confirm GPU permissions and
scheduler limits with the operator.

## Suggested sequence on an existing Linux GPU instance

1. Choose a PyTorch image with Python 3.12 and a CUDA-enabled torch build. Keep the
   host's CUDA driver and installed torch wheel compatible.
2. Upload or clone this project. Allow at least 40 GB free for raw/prepared VisA, weights,
   feature cache, saved maps, and temporary full-resolution pixel-score files.
   More free storage is useful for archives and retained outputs.
3. Activate an isolated environment. Install `requirements.txt` and restore pinned
   vendors with `python scripts/bootstrap_sources.py` if necessary.
4. Check `python -c 'import torch; print(torch.cuda.is_available())'` and run tests.
5. Run `bash scripts/run_gpu.sh` in a fresh copy of the source release. Outputs
   are written to `results/reproduction-cuda/`, including figures under
   `figures/`. Reuse that directory to resume an interrupted CUDA run.
6. Download the reproduction results before releasing the instance. Preserve
   the manifests, environment records, predictions, and benchmark JSONs.

The submitted report is included at `report/main.pdf`. Compiling the report
source on Ubuntu requires `latexmk`, `texlive-latex-extra`, and
`texlive-fonts-recommended`.

Use one device and output directory for reported efficiency comparisons. If
moving between Apple MPS and CUDA, use a new results directory and regenerate the
complete paired matrix there. Content-addressed frozen-feature caches can be
transferred as an acceleration aid, but final runtime measurements always disable
the feature cache. Small backend differences are possible; report the actual host.

## Data and model links

- [VisA-2K mirror](https://huggingface.co/datasets/XimiaoZhang/VisA-2K)
- [DINOv2 Transformers documentation](https://huggingface.co/docs/transformers/en/model_doc/dinov2)
- [Official VisA archive and split preparation](https://github.com/amazon-science/spot-diff)
- [Official AnomalyDINO](https://github.com/dammsi/AnomalyDINO)
- [Official DINOv2](https://github.com/facebookresearch/dinov2)

For strict reproduction use the official AnomalyDINO feature wrapper and local
DINOv2 code in this project. A Transformers image processor can use different
resize/crop defaults, so following that documentation alone is not enough to
reproduce the assigned preprocessing.

## CUDA peak-memory benchmark

HPC1 job 32276 completed on an NVIDIA A30 on December 3, 2026. The saved record
`results/main/benchmarks/cuda_0.json` contains peak PyTorch CUDA tensor allocation
and timing for 20 images per category and method. The report presents this run
separately from the original Mac MPS benchmark, which uses a sampled memory lower
bound. The experiment matrix and its accuracy metrics are from the original run.

On an existing CUDA machine, with the same prepared data, weights and source,
copy the result manifests and metric JSONs, then run:

```bash
python scripts/benchmark.py --results results/main --device cuda:0 --images 20
```

This builds the same four-shot, seed-zero banks for all six categories and three
methods, measures uncached inference and CUDA allocator peaks, and writes
`results/main/benchmarks/cuda_0.json`. It does not overwrite the existing MPS
measurements unless `--update-results` is explicitly supplied. The report builder
reads the CUDA measurements from this JSON file for the separate A30 table.

To extend the timing comparison to greedy on an A30, use the same image set,
shot count and seed and rerun all three banks in one allocation:

```bash
python scripts/benchmark.py --results results/main --device cuda:0 \
  --shot 4 --seed 0 --methods official medoid25 coreset25 --images 20 \
  --output results/main/benchmarks/cuda_bank_comparison.json
```

This is a reproduction command. The measured three-bank timing currently
reported is the Apple MPS comparison below.

## Matched Apple MPS bank timing

With the prepared data and weights, time the full, medoid, and greedy banks in
one session at four shots and seed zero. Each method processes the same 20
images per category. Timing includes decoding, feature extraction, CPU search,
and the full-resolution map. It starts after the reference bank is built.

```bash
python scripts/benchmark.py --results results/main --device mps \
  --methods official medoid25 coreset25 --images 20 \
  --output results/main/benchmarks/mps_bank_comparison.json
```

To measure reference-bank construction, first populate the reference feature
cache with the full experiment run, then use
`python scripts/benchmark_bank_build.py`. The script uses one CPU thread and
the same four-shot references for all three banks across all categories and
seeds. It warms up each setting and rotates method order over three repeats.
It measures image decoding, rotations, cache reads, selection, and indexing.
The summary is the median of the 18 per-setting medians. Model startup,
feature extraction, calibration, and image inspection are outside this timing.

## Troubleshooting

- No CUDA on the Mac: use `--device mps` or `--device cpu`, not `cuda:0`.
- `faiss.StandardGpuResources` missing: this project deliberately uses `faiss-cpu`;
  neighbor search is on the CPU even when DINO features use the GPU.
- `xFormers is not available`: DINOv2 can use standard PyTorch attention. This was
  the tested Mac execution path; it is slower than some CUDA configurations.
- Missing mask: rerun official split preparation. Do not replace an anomalous
  image's missing mask with zeros.
- Certificate verification error: configure Python to use the machine's trusted
  CA bundle. On this Mac, pip worked with `--cert /etc/ssl/cert.pem`; do not disable
  certificate checking.
- Out of memory: reduce concurrent jobs, keep CPU FAISS, and retain sequential
  native-resolution metric evaluation. Do not silently reduce input resolution or
  evaluate only anomalous images.
