# Does the second stage help?

The two-stage model did not consistently beat the single-stage model. The single stage ran about twice as fast. Keep both available when comparing quality and compute.

## Same search budget

Both architectures used the [April configuration](../../docs/training.md#april-2020-cyclegan-experiment), seed 42, LOL-v1 our485, two learning rates (0.0004 and 0.0002), and 20 epochs per rate on the original 200-epoch schedule. Both 0.0004 jobs resumed from epoch 5. We ranked epochs 5, 10, 15 and 20 by native PSNR on eval15. The chosen rates were 0.0002 for one stage and 0.0004 for two, both at epoch 15. See the [single-stage candidates](base.csv) and [two-stage candidates](../sweep.md).

We applied the same [nine fine-tuning recipes](../refinement/README.md) to both base models. Each received five epochs per recipe, with raw and EMA checkpoints after each epoch. We scored 90 candidates and the respective base on the same 64 validation pairs with the same selection rule. The grid was originally developed for two stages. Matching trials and epochs does not equalize compute or remove this history.

| Model | LR | Anchor | Crop | Selected | Mean validation PSNR |
| --- | ---: | ---: | ---: | --- | ---: |
| [Single stage](selection.csv) | 0.0001 | 0 | 160 | Raw, epoch 3 | 15.771 |
| [Two stages](../refinement/selection.csv) | 0.0001 | 0.5 | 256 | Raw, epoch 5 | 16.153 |

## Results on the same 52 held-out pairs

[Per-image results](holdout.csv) use native RGB8. We reused the custom LOL-v2 subsets from the previous fine-tuning experiment. No further selection used these scores. PSNR is in dB. The single-stage control removes the middle domain and its losses, and uses half as many forward parameters. This comparison includes the effects of model capacity, training objective and the selected hyperparameters.

| Model | Real PSNR | Real SSIM | Synthetic PSNR | Synthetic SSIM |
| --- | ---: | ---: | ---: | ---: |
| Single, unpaired | 16.25 | 0.3485 | 14.08 | 0.6714 |
| Two, unpaired | 15.63 | 0.3627 | 14.30 | 0.6311 |
| Single, refined | 16.55 | 0.3879 | 15.87 | 0.7135 |
| Two, refined | 16.30 | 0.3963 | 16.02 | 0.7038 |

The two-stage refined model had higher PSNR on 16 of 26 real images and 15 of 26 synthetic images. Its mean PSNR was 0.25 dB lower on real and 0.15 dB higher on synthetic. The small sample and mixed results do not establish a general advantage. See also [three paired splits](../paired/report.md) and [five unpaired sets](../unpaired/report.md).

## Cost of the forward generators

One NVIDIA RTX 6000 Ada, PyTorch 2.3.0, batch 1, FP32 tensors, 10 warmups and 50 timed calls per resolution. Each call ends with device synchronization. Inputs are already resident on the GPU. Excludes I/O, transfers and RGB conversion. Memory is peak allocated PyTorch memory including the model and input. GMAC counts convolution multiply-accumulates only. [Full timings](../../results/ablation/speed.csv).

| Input | Single median | Two-stage median | Single GMAC | Two-stage GMAC |
| --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 0.81 ms | 1.57 ms | 9.89 | 19.78 |
| 600 × 400 | 3.70 ms | 7.44 ms | 36.22 | 72.44 |
| 1280 × 720 | 19.69 ms | 39.49 ms | 139.08 | 278.16 |

## Reproduce

From the repository root with [LOL-v1 training data](../../README.md#train), use a fresh output directory. The commands below keep the bundled weights intact.

```bash
python -m chaingan.tune fetch
python -m chaingan.ablation base
python -m chaingan.ablation pick
python -m chaingan.ablation refine
python -m chaingan.ablation compare
python -m chaingan.speed weights/single-refined.pt weights/refined.pt
```

The first four ablation commands populate `runs/single`. The comparison evaluates both new single-stage checkpoints and the bundled two-stage weights. To repeat the two-stage search, see [base training](../sweep.md) and [refinement](../refinement/README.md).
