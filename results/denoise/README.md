# Optional denoising for noisy photos

[Validation](selection.csv) · [Holdout scores](../holdout/scores.csv) · [Standard splits](../paired/report.md) · [Latency](../../results/latency.csv)

Use `python inference.py --input photo.jpg --output runs/clean --denoise`. The filter operates on the enhanced image before 8-bit rounding. It adds no learned parameters. The default output is unchanged.

| Data | Pairs | PSNR, original → filtered | SSIM, original → filtered | LPIPS, original → filtered |
| --- | ---: | ---: | ---: | ---: |
| Custom real holdout | 26 | 16.30 → 16.72 | 0.3963 → 0.5539 | 0.6841 → 0.5037 |
| Custom synthetic holdout | 26 | 16.02 → 16.02 | 0.7038 → 0.7037 | 0.3587 → 0.3590 |
| LOL-v1 development | 15 | 19.22 → 19.24 | 0.7016 → 0.7176 | 0.3181 → 0.3100 |
| LOL-v2 real with overlap | 100 | 19.18 → 19.25 | 0.7061 → 0.7369 | 0.3319 → 0.3258 |
| LOL-v2 synthetic | 100 | 16.39 → 16.39 | 0.7046 → 0.7030 | 0.3752 → 0.3770 |

The largest gains came on the noisy real holdout. LPIPS fell on 18 of its 26 images and stayed unchanged on eight. The filter can soften fine texture, and severe noise can leave blotches. Native 600 × 400 median latency increased from 11.13 to 12.20 ms on an RTX 6000 Ada.

## How it works

[HVI-CIDNet](https://arxiv.org/abs/2502.20272) motivated separating color and intensity. Our [postprocessing](../../chaingan/denoise.py) uses RGB luma Y with weights (0.299, 0.587, 0.114) and three residual channels RGB − Y. It uses no HVI transform, external network or reference image.

Estimate noise σ in 8-bit units from the median absolute diagonal difference of overlapping 2 × 2 luma patches divided by 2 × 0.67449. The scale assumes independent Gaussian noise, so it is approximate for processed photographs. Leave images with σ ≤ 2 untouched. Otherwise compute local mean μ and population variance v independently per component in a clipped 5 × 5 window. Replace each value z with μ + (z − μ) v / (v + s²), where s = 4 max(σ − 2, 0). Add the luma and residuals back together and clip.

## Selection and reproduction

Fixed smoothing hurt synthetic validation images in exploratory tests. We then compared five adaptive strengths (2–6) and chroma multipliers (1 or 2) against the unfiltered output. Strength 4 with multiplier 1 gave the lowest mean LPIPS across the [two validation groups](../../chaingan/manifests/tuning.csv) of 32 images each. We froze that choice before evaluating the filter on the two previously studied 26-pair holdouts. Those holdouts and the validation groups come from LOL-v2 Train. We used no gradients or paired data at inference.

After installing the [zoo dependencies](../../chaingan/requirements-zoo.txt), run

```bash
python -m chaingan.tune fetch
python -m chaingan.check_denoise
python -m chaingan.zoo --splits holdout-real holdout-synthetic --models refined refined-denoise \
  --save --lpips --out runs/denoise-view
```

Open `runs/denoise-view/index.html` to compare the outputs, input and reference. For the full benchmark see the [model zoo](../../docs/ZOO.md).
