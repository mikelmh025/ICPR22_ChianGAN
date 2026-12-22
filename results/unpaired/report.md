# Low-light benchmark

RGB8 · long edge ≤ 768 px · arithmetic means per image

Lower BRISQUE is preferable on its own scale. It cannot measure fidelity to the scene.
Mean RGB (0–255) describes exposure.

## dicm

| Model | N | BRISQUE ↓ | Mean RGB |
| --- | ---: | ---: | ---: |
| single-base | 44 | 8.12 | 94.39 |
| clahe | 44 | 9.44 | 72.45 |
| input | 44 | 12.26 | 62.89 |
| cidnet | 44 | 13.30 | 144.79 |
| chain10 | 44 | 13.98 | 92.88 |
| chain | 44 | 16.11 | 96.87 |
| zero-dce | 44 | 16.59 | 102.92 |
| sci-medium | 44 | 17.43 | 128.82 |
| refined | 44 | 17.64 | 108.97 |
| refined-denoise | 44 | 17.64 | 108.97 |
| gamma4 | 44 | 19.85 | 142.24 |
| single-refined | 44 | 22.06 | 104.15 |

## lime

| Model | N | BRISQUE ↓ | Mean RGB |
| --- | ---: | ---: | ---: |
| single-base | 10 | 12.68 | 84.51 |
| chain10 | 10 | 14.73 | 86.35 |
| clahe | 10 | 16.08 | 51.11 |
| chain | 10 | 16.13 | 82.90 |
| refined-denoise | 10 | 16.43 | 93.07 |
| refined | 10 | 16.60 | 93.06 |
| zero-dce | 10 | 17.99 | 89.70 |
| input | 10 | 18.88 | 36.61 |
| sci-medium | 10 | 18.98 | 107.11 |
| gamma4 | 10 | 20.86 | 132.25 |
| cidnet | 10 | 20.96 | 118.45 |
| single-refined | 10 | 23.59 | 90.32 |

## mef

| Model | N | BRISQUE ↓ | Mean RGB |
| --- | ---: | ---: | ---: |
| single-base | 79 | 12.20 | 88.20 |
| chain10 | 79 | 14.10 | 85.63 |
| clahe | 79 | 17.15 | 52.24 |
| sci-medium | 79 | 18.90 | 100.94 |
| chain | 79 | 21.22 | 89.45 |
| refined-denoise | 79 | 22.26 | 96.43 |
| refined | 79 | 22.27 | 96.43 |
| zero-dce | 79 | 22.58 | 82.59 |
| cidnet | 79 | 23.09 | 120.36 |
| gamma4 | 79 | 27.35 | 125.69 |
| single-refined | 79 | 28.22 | 89.64 |
| input | 79 | 28.30 | 42.94 |

## npe

| Model | N | BRISQUE ↓ | Mean RGB |
| --- | ---: | ---: | ---: |
| single-base | 75 | 13.86 | 100.23 |
| chain | 75 | 16.51 | 101.75 |
| refined-denoise | 75 | 17.52 | 117.19 |
| refined | 75 | 18.05 | 117.19 |
| clahe | 75 | 18.72 | 89.17 |
| chain10 | 75 | 19.50 | 97.18 |
| input | 75 | 19.75 | 76.64 |
| gamma4 | 75 | 19.86 | 169.48 |
| zero-dce | 75 | 20.94 | 127.92 |
| sci-medium | 75 | 21.96 | 169.33 |
| cidnet | 75 | 23.42 | 163.97 |
| single-refined | 75 | 25.17 | 116.47 |

## vv

| Model | N | BRISQUE ↓ | Mean RGB |
| --- | ---: | ---: | ---: |
| clahe | 24 | 6.73 | 71.72 |
| sci-medium | 24 | 7.69 | 134.16 |
| gamma4 | 24 | 10.47 | 150.16 |
| input | 24 | 10.85 | 65.41 |
| zero-dce | 24 | 11.05 | 109.06 |
| chain10 | 24 | 11.17 | 87.72 |
| single-base | 24 | 11.63 | 94.59 |
| cidnet | 24 | 15.43 | 150.02 |
| chain | 24 | 19.93 | 95.90 |
| refined | 24 | 21.90 | 109.65 |
| refined-denoise | 24 | 21.90 | 109.65 |
| single-refined | 24 | 25.23 | 105.27 |

[All image scores](scores.csv) · [Methods and data](../../docs/ZOO.md)
