# ChainGAN · Low-light image enhancement

[Paper PDF](ChainGAN-ICPR2022.pdf) · [IEEE](https://doi.org/10.1109/ICPR56361.2022.9956704) · [Interactive Figure 2](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/)

**Low-light Image Enhancement Using Chain-consistent Adversarial Networks**<br>
Minghao Liu, Jiahao Luo, Xiaohan Zhang, Yang Liu and James Davis · ICPR 2022

ChainGAN enhances a dark photograph in two steps, first estimating a medium exposure and then a bright one. During training, two reverse generators reconstruct the input. Discriminators see only the dark and bright endpoints. The training folders can contain different scenes and different numbers of images.

This PyTorch reimplementation follows the paper. The original training code, weights and exact mixed-dataset split have not been recovered. Two small checkpoints come from a new 10-epoch run on LOL-v1. Start with [epoch 2](weights/lol-02.pt) for less color noise. [Epoch 10](weights/lol-10.pt) is the final model.

## Enhance a photo

Use Python 3.10+ and a PyTorch build for your hardware. The scripts select CUDA, Apple MPS or CPU automatically. Pass `--device cpu` to override this.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py --checkpoint weights/lol-02.pt --input photo.jpg --output runs/photos
```

A folder also works as input. Output PNGs keep the original resolution and relative paths. For large photos, `--size 512` resizes to a square before inference. Use a separate output directory.

## Train

Download [LOL-v1 from the RetinexNet project](https://daooshee.github.io/BMVC2018website/) and extract it as `LOLdataset/`. Use `our485/{low,high}` for training and reserve `eval15/{low,high}` for evaluation. Training shuffles each domain independently. You can substitute any two RGB image folders.

Recreate the training setup and keep snapshots every two epochs with

```bash
python train.py --dark LOLdataset/our485/low --bright LOLdataset/our485/high \
  --out runs/lol --size 128 --lr 0.0002 --epochs 10 --workers 2 --non-saturating --save-every 2
```

Each epoch saves `enhance.pt` for inference and `latest.pt` for recovery. To resume an interrupted run, repeat the command with `--resume runs/lol/latest.pt`. Keep the original schedule and total epoch count. Hardware and software versions can affect the learned weights.

For the published optimizer settings, omit the overrides and run

```bash
python train.py --dark data/train/dark --bright data/train/bright --out runs/paper
```

This uses Adam (β₁ = 0.5, β₂ = 0.999), 200 epochs, cosine decay from 0.04 and the minimax objective in Eq. 1. The printed learning rate is unusually high. A 12-step check at 0.04 produced poor images. We recommend the first command for a short run. Its non-saturating generator objective minimizes −log D(fake).

## Benchmark

```bash
python benchmark.py --dark LOLdataset/eval15/low --reference LOLdataset/eval15/high \
  --checkpoint weights/lol-10.pt --csv runs/eval15.csv
```

The evaluator always scores the input and gamma correction (γ = 4). Supply any number of saved prediction folders with `--predictions LIME=path/to/lime --predictions RetinexNet=path/to/retinex`. The checkpoint is optional. Use the same relative paths and filename stems across folders. Different extensions work. Missing, extra or ambiguous images raise an error.

Images are enhanced at native resolution by default. Predictions and references are then resized to 256 × 256 with bicubic interpolation. Use `--size 0` to score matching native sizes, or `--input-size 128` to change only the model input. The CSV stores per-image RGB MSE (0–255 scale), SSIM (11 × 11 Gaussian window, σ = 1.5, population covariance) and PSNR in dB. The console shows arithmetic means over images and over thirds sorted by mean input RGB intensity, following Table V.

### New run on LOL-v1

[Per-image scores](results/lol-eval15.csv) · 15 held-out pairs · 256 × 256 scoring

| Method | MSE ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| Input | 12557.62 | 0.1909 | 7.80 |
| Gamma | 1489.68 | 0.7638 | 17.58 |
| ChainGAN, epoch 2 | 1555.87 | 0.7223 | 17.13 |
| ChainGAN, epoch 10 | 1612.23 | 0.6495 | 16.82 |

Training used PyTorch 2.3.0 on one RTX 6000 Ada, seed 42 and batch size 1. We evaluated both checkpoints on Apple MPS with PyTorch 2.16.0, Pillow 13.0.0 and scikit-image 0.26.0. Use `weights/lol-02.pt` in the benchmark command for [epoch 2 scores](results/lol-eval15-02.csv). We inspected both checkpoints on this test set. These are exploratory results. Gamma scored higher overall. The final model can amplify color noise, especially on fine textures.

### Published results

Table II in the [author manuscript](ChainGAN-ICPR2022.pdf) reports the following results on 267 pairs. Training used 1,018 dark and 1,143 normal-light images from multiple sources. The two tables use different test data and should be read separately.

| Method | MSE ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| RetinexNet | 4309.1 | 0.464 | 12.61 |
| LIME | 3953.1 | 0.549 | 13.69 |
| Gamma | 5658.2 | 0.540 | 11.97 |
| CycleGAN | 2816.5 | 0.535 | 16.08 |
| ChainGAN | 2201.2 | 0.593 | 16.73 |

[Compare the eight published scenes locally](viewer/index.html) or open the [online viewer](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/). These panels come from the paper. The benchmark reads original image files.

## Implementation notes

- [model.py](model.py) follows Table I, including the two skip sums and discriminator strides 2, 2, 2, 2, 1. These strides give a 94 × 94 receptive field. For the 70 × 70 PatchGAN described in the text, use `--patch70`.
- The four link cycles and two full cycles use L1. Each adversarial and link cycle term has weight 0.05. Each full cycle, full identity and brightness term has weight 0.1. Link identity applies only to Gdm and Gbm, each with weight 0.1.
- Images use RGB in [−1, 1]. For cycles and identities that start in the medium domain, we square bright RGB values in [0, 1] and scale back. This choice follows an early prototype. The paper leaves the sampling rule unspecified.
- Brightness follows Eqs. 6–7 as printed. For each channel and pixel, compute `max(abs(mean_batch(log((m+ε)/(b+ε))) - r) - t, 0)` in [0, 1], then average. We use r = 0.2, t = 0.4 and ε = 10⁻⁶. The prose swaps the roles of r and t.
- Training defaults to a square 256 × 256 resize and batch size 1. The paper does not specify these, the interpolation filter or the exact SSIM implementation.
- For Table IV ablations, use separate output folders with `--single`, `--no-identity`, or `--no-identity --no-brightness`. The single-stage variant uses the same generator architecture with one mapping in each direction. Table III reports human judgments and requires a separate user study.

Run `python -m unittest -v` for offline CPU checks of training, inference and scoring.

## Citation

```bibtex
@inproceedings{liu2022chaingan,
  title={Low-light Image Enhancement Using Chain-consistent Adversarial Networks},
  author={Liu, Minghao and Luo, Jiahao and Zhang, Xiaohan and Liu, Yang and Davis, James},
  booktitle={2022 26th International Conference on Pattern Recognition (ICPR)},
  year={2022},
  pages={713--719},
  doi={10.1109/ICPR56361.2022.9956704}
}
```
