# Low-light benchmark

RGB8 · native resolution · arithmetic means per image

PSNR (dB), SSIM and MSE use the paired reference.

## lol

**Development split** · Used to select the base checkpoint for chain and refined.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| refined | 15 | 19.22 | 0.7016 | 1093.96 |
| chain | 15 | 18.48 | 0.6610 | 1252.41 |
| chain10 | 15 | 17.65 | 0.5597 | 1309.23 |
| gamma4 | 15 | 16.87 | 0.6344 | 1665.06 |
| zero-dce | 15 | 14.86 | 0.5588 | 3281.72 |
| sci-medium | 15 | 14.85 | 0.5239 | 3449.88 |
| clahe | 15 | 11.79 | 0.4362 | 6366.77 |
| input | 15 | 7.77 | 0.1952 | 12613.62 |

## real

**Overlap warning** · 91 of these 100 pairs share at least one image with LOL-v1 our485 in the pinned mirrors. Check your training split with overlap.py.

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| refined | 100 | 19.18 | 0.7061 | 1259.60 |
| chain10 | 100 | 18.57 | 0.5664 | 1213.37 |
| zero-dce | 100 | 18.06 | 0.5736 | 1776.81 |
| chain | 100 | 17.96 | 0.6606 | 1528.87 |
| gamma4 | 100 | 17.57 | 0.6234 | 1336.37 |
| sci-medium | 100 | 17.36 | 0.5362 | 2104.43 |
| clahe | 100 | 13.44 | 0.4503 | 4123.39 |
| input | 100 | 9.72 | 0.1989 | 7633.60 |

## synthetic

| Model | N | PSNR ↑ | SSIM ↑ | MSE ↓ |
| --- | ---: | ---: | ---: | ---: |
| zero-dce | 100 | 17.76 | 0.8163 | 1541.26 |
| gamma4 | 100 | 17.48 | 0.8008 | 1761.38 |
| refined | 100 | 16.39 | 0.7046 | 1898.49 |
| sci-medium | 100 | 15.43 | 0.7499 | 2543.85 |
| chain | 100 | 14.41 | 0.6241 | 2976.97 |
| chain10 | 100 | 13.02 | 0.5723 | 4059.88 |
| clahe | 100 | 12.51 | 0.5626 | 4875.92 |
| input | 100 | 11.22 | 0.4526 | 6714.59 |

[All image scores](scores.csv) · [Methods and data](../../ZOO.md)
