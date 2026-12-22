# Low-light benchmark

RGB8 · native resolution · arithmetic means per image

PSNR (dB), SSIM and MSE use the paired reference.

LPIPS uses AlexNet v0.1 on final RGB8 predictions. Lower is better.

## holdout-real

Custom ChainGAN holdout from the LOL-v2 training folders. Training overlap for external models has not been screened.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| refined-denoise | 26 | 16.72 | 0.5539 | 1582.65 | 0.5037 |
| single-refined | 26 | 16.55 | 0.3879 | 1751.54 | 0.7366 |
| refined | 26 | 16.30 | 0.3963 | 1755.19 | 0.6841 |
| single-base | 26 | 16.25 | 0.3485 | 1902.43 | 0.8204 |
| cidnet | 26 | 16.20 | 0.4073 | 2266.16 | 0.7343 |
| chain | 26 | 15.63 | 0.3627 | 2008.83 | 0.7212 |
| chain10 | 26 | 14.90 | 0.2916 | 2382.95 | 0.8437 |
| gamma4 | 26 | 14.24 | 0.2922 | 2985.26 | 0.9279 |
| zero-dce | 26 | 13.04 | 0.2467 | 3888.20 | 0.8640 |
| clahe | 26 | 12.28 | 0.2289 | 4585.24 | 0.8655 |
| sci-medium | 26 | 12.13 | 0.2123 | 4424.38 | 0.8942 |
| input | 26 | 9.17 | 0.1439 | 8797.08 | 0.9114 |

## holdout-synthetic

Custom ChainGAN holdout from the LOL-v2 training folders. Training overlap for external models has not been screened.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| zero-dce | 26 | 18.02 | 0.8166 | 1558.11 | 0.1584 |
| gamma4 | 26 | 16.47 | 0.7802 | 2339.75 | 0.2191 |
| refined-denoise | 26 | 16.02 | 0.7037 | 1924.30 | 0.3590 |
| refined | 26 | 16.02 | 0.7038 | 1924.41 | 0.3587 |
| single-refined | 26 | 15.87 | 0.7135 | 1998.78 | 0.3416 |
| cidnet | 26 | 15.32 | 0.7805 | 2680.62 | 0.2245 |
| sci-medium | 26 | 14.58 | 0.7460 | 2855.05 | 0.2346 |
| chain | 26 | 14.30 | 0.6311 | 2923.98 | 0.4410 |
| single-base | 26 | 14.08 | 0.6714 | 3106.99 | 0.3694 |
| clahe | 26 | 13.90 | 0.6323 | 4268.38 | 0.2807 |
| chain10 | 26 | 13.02 | 0.5758 | 3906.30 | 0.4580 |
| input | 26 | 12.36 | 0.5319 | 5775.69 | 0.3294 |

[All image scores](scores.csv) · [Methods and data](../../docs/ZOO.md)
