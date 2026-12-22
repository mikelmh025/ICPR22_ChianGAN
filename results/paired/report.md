# Low-light benchmark

RGB8 · native resolution · arithmetic means per image

PSNR (dB), SSIM and MSE use the paired reference.

LPIPS uses AlexNet v0.1 on final RGB8 predictions. Lower is better.

## lol

**Development split** · Used for base checkpoint selection in both architectures.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| cidnet | 15 | 23.22 | 0.8396 | 625.78 | 0.0998 |
| single-refined | 15 | 19.25 | 0.7131 | 1087.80 | 0.3024 |
| refined-denoise | 15 | 19.24 | 0.7176 | 1090.04 | 0.3100 |
| refined | 15 | 19.22 | 0.7016 | 1093.96 | 0.3181 |
| single-base | 15 | 18.96 | 0.6621 | 1041.67 | 0.3627 |
| chain | 15 | 18.48 | 0.6610 | 1252.41 | 0.3672 |
| chain10 | 15 | 17.65 | 0.5597 | 1309.23 | 0.4263 |
| gamma4 | 15 | 16.87 | 0.6344 | 1665.06 | 0.4145 |
| zero-dce | 15 | 14.86 | 0.5588 | 3281.72 | 0.3352 |
| sci-medium | 15 | 14.85 | 0.5239 | 3449.88 | 0.3389 |
| clahe | 15 | 11.79 | 0.4362 | 6366.77 | 0.3857 |
| input | 15 | 7.77 | 0.1952 | 12613.62 | 0.5595 |

## real

**Overlap warning** · 91 of these 100 pairs share at least one image with LOL-v1 our485 in the pinned mirrors. Check your training split with `python -m chaingan.overlap`.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| cidnet | 100 | 29.78 | 0.8964 | 108.84 | 0.0623 |
| single-refined | 100 | 20.73 | 0.7471 | 784.86 | 0.2765 |
| single-base | 100 | 19.76 | 0.6791 | 886.41 | 0.3514 |
| refined-denoise | 100 | 19.25 | 0.7369 | 1242.81 | 0.3258 |
| refined | 100 | 19.18 | 0.7061 | 1259.60 | 0.3319 |
| chain10 | 100 | 18.57 | 0.5664 | 1213.37 | 0.4142 |
| zero-dce | 100 | 18.06 | 0.5736 | 1776.81 | 0.3125 |
| chain | 100 | 17.96 | 0.6606 | 1528.87 | 0.3878 |
| gamma4 | 100 | 17.57 | 0.6234 | 1336.37 | 0.4265 |
| sci-medium | 100 | 17.36 | 0.5362 | 2104.43 | 0.3073 |
| clahe | 100 | 13.44 | 0.4503 | 4123.39 | 0.3422 |
| input | 100 | 9.72 | 0.1989 | 7633.60 | 0.5194 |

## synthetic

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| zero-dce | 100 | 17.76 | 0.8163 | 1541.26 | 0.1681 |
| gamma4 | 100 | 17.48 | 0.8008 | 1761.38 | 0.2253 |
| cidnet | 100 | 16.78 | 0.8098 | 1974.62 | 0.2255 |
| refined | 100 | 16.39 | 0.7046 | 1898.49 | 0.3752 |
| refined-denoise | 100 | 16.39 | 0.7030 | 1898.90 | 0.3770 |
| single-refined | 100 | 16.27 | 0.7091 | 1955.99 | 0.3653 |
| sci-medium | 100 | 15.43 | 0.7499 | 2543.85 | 0.2329 |
| single-base | 100 | 14.51 | 0.6652 | 2986.23 | 0.3905 |
| chain | 100 | 14.41 | 0.6241 | 2976.97 | 0.4614 |
| chain10 | 100 | 13.02 | 0.5723 | 4059.88 | 0.4675 |
| clahe | 100 | 12.51 | 0.5626 | 4875.92 | 0.3150 |
| input | 100 | 11.22 | 0.4526 | 6714.59 | 0.3793 |

[All image scores](scores.csv) · [Methods and data](../../docs/ZOO.md)
