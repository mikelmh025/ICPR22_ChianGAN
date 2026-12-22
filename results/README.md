# ChainGAN experiments

[Quick start](../README.md) · [Training](../docs/training.md) · [Evaluation protocol](../docs/ZOO.md)

## Compare available models

| Evaluation | Images | Report | Per-image CSV |
| --- | ---: | --- | --- |
| LOL-v1 and LOL-v2, native RGB | 215 pairs | [PSNR, SSIM, MSE and LPIPS](paired/report.md) | [Scores](paired/scores.csv) |
| LIME, DICM, MEF, NPE and VV | 232 | [BRISQUE and brightness](unpaired/report.md) | [Scores](unpaired/scores.csv) |
| Custom real and synthetic holdouts | 52 pairs | [Paired metrics](holdout/report.md) | [Scores](holdout/scores.csv) |

LOL-v1 eval15 was used for model selection. The [overlap audit](../results/overlap.txt) found 91 of 100 real LOL-v2 pairs with an exact image match to LOL-v1 training in the pinned mirrors. Read the [separate group means](paired/strata.csv) before interpreting these scores. The holdouts come from LOL-v2 Train.

## Inspect the reconstruction

1. [Base training sweep](sweep.md) compares two learning rates and four epochs per run.
2. [Restoration fine-tuning](refinement/README.md) tests nine settings on a separate validation split.
3. [One stage versus two](ablation/README.md) compares quality and network speed at the same search budget.
4. [Adaptive denoising](denoise/README.md) evaluates an optional inference step on the same checkpoints.

The [600 × 400 timings](../results/latency.csv) include device transfers and RGB conversion. The [720p timings](../results/ablation/speed.csv) measure the forward pass only.

## Compare with the paper

The [historical tables](../docs/reproduction.md) separate the paper’s 267 image pairs from the reconstructed LOL-v1 experiments scored at 256 × 256. The interactive [Figure 2 viewer](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/) uses the original paper panels.
