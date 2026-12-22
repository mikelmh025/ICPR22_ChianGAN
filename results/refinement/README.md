# Fine-tuning ChainGAN for restoration

[Default weights](../../weights/refined.pt) · [Original unpaired run](../sweep.md) · [Validation scores](selection.csv) · [Holdout scores](holdout.csv)

The default model starts from the reconstructed April preset at epoch 15. Fine-tuning updates both forward generators without changing the inference architecture or parameter count. This is an extension to the ICPR experiment. The earlier unpaired weights remain available as `chain`.

## Results after selection

We locked the learning rate, crop size, loss weight, epoch and checkpoint type before scoring these 52 image pairs. Each score averages native RGB8 images. These are custom holdouts from the LOL-v2 training folders. The standard benchmark splits are reported [separately](../paired/report.md).

| Holdout | N | Base PSNR | Refined PSNR | Base SSIM | Refined SSIM | Higher PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real | 26 | 15.63 | 16.30 | 0.3627 | 0.3963 | 20/26 |
| Synthetic | 26 | 14.30 | 16.02 | 0.6311 | 0.7038 | 20/26 |

The refined model scores better on average on these paired images. It also produces brighter outputs on all five [unpaired collections](../unpaired/report.md), with worse mean BRISQUE on each. Compare `refined` and `chain` on your own images when exposure and noise matter.

## Data and objective

- Training uses the 485 normal and 485 dark images in LOL-v1 our485. Each normal crop supplies a synthetic input and clean target. Each independently sampled dark crop supplies an input for the frozen base model and the trainable copy. The algorithm never uses a real low-to-normal correspondence in gradient updates.
- For RGB values in [0, 1], we draw a per-image exponent from [1.4, 3.2] and gain from [0.18, 0.9]. To the resulting intensity x we add Gaussian noise with variance a x + b², where a is uniform on [0.0001, 0.003] and b on [0.002, 0.022]. Clip and round to 8 bits. This approximates low exposures.
- The objective is L1 reconstruction on synthetic inputs plus a weighted L1 difference from the frozen model on real dark inputs. The latter limits changes to the original enhancement. No discriminator updates occur during this phase.
- Selection uses 32 real and 32 synthetic pairs from [LOL-v2 Train](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405). A further 26 pairs per source were reserved for verification. The [manifest](../../chaingan/manifests/tuning.csv) fixes the split. All 689 real and 72 shuffled synthetic candidate pairs were considered. For each source we greedily excluded pairs with correlation ≥ 0.97 on either side against prior accepted examples, LOL-v1 our485 or the three paired benchmark splits. We compared matching domains using centered 48 × 48 grayscale thumbnails. This [similarity check](similarity.txt) cannot guarantee different scenes.

## Hyperparameters

The first six runs crossed two rates and three anchor weights at crop size 160. Three follow-ups changed one setting at a time from LR 0.0001, anchor 0.5 and size 160. Each run produced both raw and exponential moving average (EMA) weights after each of five epochs. We ranked all 90 snapshots and the base by the mean of real and synthetic validation PSNR, discarding any candidate more than 0.25 dB below the base on real images.

| LR | Anchor | Crop | Best epoch | Type | Real | Synthetic | Mean PSNR |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0.00002 | 0 | 160 | 2 | Raw | 16.16 | 14.67 | 15.412 |
| 0.00002 | 0.5 | 160 | 5 | Raw | 16.01 | 15.10 | 15.555 |
| 0.00002 | 1.5 | 160 | 5 | Raw | 15.79 | 14.49 | 15.144 |
| 0.0001 | 0 | 160 | 4 | EMA | 16.08 | 15.63 | 15.856 |
| 0.0001 | 0.5 | 160 | 5 | Raw | 16.20 | 15.77 | 15.986 |
| 0.0001 | 1.5 | 160 | 5 | Raw | 15.87 | 15.13 | 15.499 |
| 0.0002 | 0.5 | 160 | 3 | EMA | 16.33 | 15.71 | 16.020 |
| 0.0001 | 0.25 | 160 | 1 | Raw | 16.53 | 15.51 | 16.020 |
| **0.0001** | **0.5** | **256** | **5** | **Raw** | **16.37** | **15.93** | **16.153** |

All runs used Adam (0.9, 0.999), batch size 4, random horizontal flips, cosine decay per step, EMA decay 0.98 and seed 42. A repeat of the selected recipe with seed 123 yielded 16.43 and 15.95 dB on validation. We kept seed 42. The raw and EMA versions of the winning run differ by less than 0.01 dB on average. Small ranking differences may change across hardware or seeds.

## Reproduction

Run from the repository root after installing the [base dependencies](../../requirements.txt). For verification only, the bundled checkpoints and the custom evaluation images suffice.

```bash
python -m chaingan.tune fetch
python -m chaingan.tune verify
```

With [LOL-v1 training data](../../README.md#train), reproduce the selected recipe in one run and score the resulting checkpoint.

```bash
python -m chaingan.refine --lr 0.0001 --anchor 0.5 --size 256 --epochs 5 --out runs/refine
python -m chaingan.tune verify --checkpoint runs/refine/raw-05.pt --out runs/refine
```

To repeat the whole search in a fresh directory, run the following commands. Compare the selected snapshot to the base using the printed path under `runs/tuning`. Use a different `--out` if you already have snapshots.

```bash
python -m chaingan.tune train
python -m chaingan.tune select
```

Selection runs inference in batches of two. Holdout verification and model zoo scoring use one image at a time. These commands write results locally and leave bundled weights unchanged.
