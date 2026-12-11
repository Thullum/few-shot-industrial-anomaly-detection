# Project guide

This project evaluates few-shot defect detection and localization on six VisA
product categories. Each method uses the same normal references. Twenty separate
normal images per category set the OK/NG decision threshold.

| To inspect | Open |
| --- | --- |
| Method, experiments, and limitations | [CVPR report](../report/main.pdf) |
| An upload, a score, an OK/NG decision, and a heatmap | [Recorded inspection demo](../output/demo/app_interaction.mp4) |
| Image and pixel AUROC for each method and shot count | [Results summary](../results/main/summary.csv) |
| Per-run metrics and saved predictions | [Experiment records](../results/main) |
| Misses by defect size, false alarms, and bank coverage | [Analysis files](../results/main/analysis) |
| Matched timing and peak allocation on the NVIDIA A30 | [CUDA benchmark](../results/main/benchmarks/cuda_0.json) |

To run the demo locally, follow the install and data preparation steps in the
README, then start the app with `python -m industrial_ad.demo --device auto`.
The README also provides a one-category smoke test and commands for the full
reproduction. [Install and reproduce](../README.md#install) ·
[Compute guide](COMPUTE.md)
