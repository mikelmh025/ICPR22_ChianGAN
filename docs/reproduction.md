# Reproducing the ICPR 2022 paper

[ChainGAN](../README.md) · [Model zoo](ZOO.md) · [Results](../results/README.md)

This PyTorch reimplementation follows the paper and supports the residual connections in a recovered March 2020 PyTorch prototype. The original end-to-end training script, trained weights and exact mixed-dataset split remain unavailable. The base checkpoints were trained from scratch on LOL-v1. The default model adds a restoration fine-tuning stage using synthetically darkened normal images and independent dark photos.

## Paper-style benchmark

```bash
python benchmark.py --dark LOLdataset/eval15/low --reference LOLdataset/eval15/high \
  --checkpoint weights/lol-skip-10.pt --csv runs/eval15.csv
```

The evaluator always scores the input and gamma correction (γ = 4). Supply any number of saved prediction folders with `--predictions LIME=path/to/lime --predictions RetinexNet=path/to/retinex`. The checkpoint is optional. Use the same relative paths and filename stems across folders. Different extensions work. Missing, extra or ambiguous images raise an error.

Images are enhanced at native resolution by default. Predictions and references are then resized to 256 × 256 with bicubic interpolation. Use `--size 0` to score matching native sizes, or `--input-size 128` to change only the model input. The CSV stores per-image RGB MSE (0–255 scale), SSIM (11 × 11 Gaussian window, σ = 1.5, population covariance) and PSNR in dB. The console shows arithmetic means over images and over thirds sorted by mean input RGB intensity, following Table V.

### Earlier runs on LOL-v1

Each row links to per-image scores for the 15 eval15 pairs. We used native-resolution inference and 256 × 256 scoring. Both 128 × 128 training runs used seed 42, batch size 1 and the same ten-epoch schedule. Only the generator skip path changed. Omit `--cumulative-skip` and change the output directory to repeat the Table I run.

| Method | MSE ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| [Input](../results/lol-eval15.csv) | 12557.62 | 0.1909 | 7.80 |
| [Gamma](../results/lol-eval15.csv) | 1489.68 | 0.7638 | 17.58 |
| [Table I, epoch 2](../results/lol-eval15-02.csv) | 1555.87 | 0.7223 | 17.13 |
| [Table I, epoch 10](../results/lol-eval15.csv) | 1612.23 | 0.6495 | 16.82 |
| [Cumulative, epoch 2](../results/lol-skip-02.csv) | 1635.93 | 0.7345 | 16.60 |
| [Cumulative, epoch 10](../results/lol-skip-10.csv) | 1209.36 | 0.7242 | 18.13 |

At epoch 10 the cumulative skip improved mean PSNR by 1.32 dB (before rounding the table entries) over the Table I implementation. Gamma had higher SSIM. Some enhanced images still show color shifts and amplified noise. These comparisons are exploratory given the small test set, repeated evaluation and single seed.

Training used PyTorch 2.3.0 on an RTX 6000 Ada. Evaluation used Apple MPS with PyTorch 2.16.0, Pillow 13.0.0 and scikit-image 0.26.0. The earlier [epoch 2](../weights/lol-02.pt) and [epoch 10](../weights/lol-10.pt) checkpoints still use the Table I path. Inference reads the architecture from the checkpoint.

A separate [256 × 256 training run](../results/lol-basic70-04.csv) reached 17.32 dB and 0.7104 SSIM. To repeat it, use the cumulative training command with a new output directory, replace the size, epochs and workers with `--size 256 --epochs 4 --workers 4`, and add `--batch-size 4 --basic70`. Several settings changed together, so this run cannot isolate the effect of resolution.

### Published results

Table II in the [author manuscript](../ChainGAN-ICPR2022.pdf) reports the following results on 267 pairs. Training used 1,018 dark and 1,143 normal-light images from multiple sources. The two tables use different test data and should be read separately.

| Method | MSE ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| RetinexNet | 4309.1 | 0.464 | 12.61 |
| LIME | 3953.1 | 0.549 | 13.69 |
| Gamma | 5658.2 | 0.540 | 11.97 |
| CycleGAN | 2816.5 | 0.535 | 16.08 |
| ChainGAN | 2201.2 | 0.593 | 16.73 |

We checked the archived scores for all 267 unique images. The per-image means for ChainGAN were 2201.222490 MSE, 0.592604 SSIM and 16.732858 dB. The archived gamma mean is 11.976685 dB. The table retains the paper's printed 11.97. This check uses historical scores. The original pixels and model weights remain unavailable.

If you have the original files, add `--paper-ids` to the benchmark command. It selects stems `low00043`–`low00046` and `low00053`–`low00315`, requires all 267 in every folder and ignores other stems. Arrange references and predictions under the same stems as their inputs. Filenames alone cannot verify image content or pairing.

[Compare the eight published scenes locally](../chaingan/viewer/index.html) or open the [online viewer](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/). These panels come from the paper. The benchmark reads original image files.

## Implementation notes

- [model.py](../chaingan/model.py) supports two interpretations of Table I. Let `b1`, `b3` and `b5` be the raw outputs of blocks 1, 3 and 5. Both paths feed `b3 + b1` into block 4. The default feeds `b5 + b3` into the final convolution. The recovered generator reassigns block 3 after addition and passes `b5 + (b3 + b1)` to the final convolution. Use `--cumulative-skip` for this version.
- The default discriminator uses Table I strides 2, 2, 2, 2, 1 for a 94 × 94 receptive field. Use `--patch70` for the 70 × 70 field in the text. The prototype's `--basic70` variant also applies LeakyReLU after the first convolution. The recovered file defines multiple discriminators. It does not identify the one used in the final paper.
- We compared the cumulative generator and basic discriminator with the archived PyTorch classes using identical parameters and instance normalization. CPU outputs and input gradients matched exactly across three generator input shapes and two discriminator input shapes. This checks the network definitions only.
- The four link cycles and two full cycles use L1. Each adversarial and link cycle term has weight 0.05. Each full cycle, full identity and brightness term has weight 0.1. Link identity applies only to Gdm and Gbm, each with weight 0.1.
- Images use RGB in [−1, 1]. For cycles and identities that start in the medium domain, we square bright RGB values in [0, 1] and scale back. This choice follows an early prototype. The paper leaves the sampling rule unspecified.
- Brightness follows Eqs. 6–7 as printed. For each channel and pixel, compute `max(abs(mean_batch(log((m+ε)/(b+ε))) - r) - t, 0)` in [0, 1], then average. We use r = 0.2, t = 0.4 and ε = 10⁻⁶. The prose swaps the roles of r and t.
- Training defaults to a square 256 × 256 resize and batch size 1. The paper does not specify these, the interpolation filter or the exact SSIM implementation.
- For Table IV ablations, use separate output folders with `--single`, `--no-identity`, or `--no-identity --no-brightness`. The single-stage variant uses the same generator architecture with one mapping in each direction. Table III reports human judgments and requires a separate user study.

Run `python -m unittest -v` for offline CPU checks of training, inference and scoring.
