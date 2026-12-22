# ChainGAN · Low-light image enhancement

[Paper PDF](ChainGAN-ICPR2022.pdf) · [Hugging Face models](https://huggingface.co/mikelmh025/ChainGAN) · [IEEE](https://doi.org/10.1109/ICPR56361.2022.9956704) · [Interactive Figure 2](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/)

**Low-light Image Enhancement Using Chain-consistent Adversarial Networks**<br>
Minghao Liu, Jiahao Luo, Xiaohan Zhang, Yang Liu and James Davis · ICPR 2022

ChainGAN enhances a dark photograph in two steps, first estimating a medium exposure and then a bright one. During training, two reverse generators reconstruct the input. Discriminators see only the dark and bright endpoints. The training folders can contain different scenes and different numbers of images.

This PyTorch reimplementation follows the paper and supports the residual connections in a recovered March 2020 PyTorch prototype. The original end-to-end training script, trained weights and exact mixed-dataset split remain unavailable. The base checkpoints were trained from scratch on LOL-v1. The default model adds a restoration fine-tuning stage using synthetically darkened normal images and independent dark photos.

Start with [fine-tuned ChainGAN](weights/refined.pt) or open the [model zoo](ZOO.md). The zoo runs ChainGAN, HVI-CIDNet, Zero-DCE, SCI and classical baselines on your images. It includes eight evaluation splits and an offline comparison viewer.

[One vs two stages](results/ablation/README.md) · [Fine-tuning and holdout results](results/refinement/README.md) · [Base training sweep](results/sweep.md) · [Paired scores](results/paired/report.md) · [No-reference scores](results/unpaired/report.md) · [Original Figure 2](viewer/index.html)

## Enhance a photo

Use Python 3.10+ and a PyTorch build for your hardware. The scripts select CUDA, Apple MPS or CPU automatically. Pass `--device cpu` to override this.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py --input photo.jpg --output runs/photos
```

For grainy photos, try `--denoise`. On 26 held-out real pairs it improved SSIM from 0.3963 to 0.5539 and reduced LPIPS from 0.6841 to 0.5037. It can soften texture and slightly worsened LPIPS on synthetic images. [See examples of how to compare the outputs](results/denoise/README.md).

Use `--checkpoint weights/sight.pt` for the unpaired base model. For faster inference, `--checkpoint weights/single-refined.pt` selects the single-stage control. On an RTX 6000 Ada, median 720p latency was 19.69 ms for one stage and 39.49 ms for two. [Quality varied by split and metric](results/ablation/README.md). A folder also works as input. Output PNGs keep the original resolution and relative paths. For large photos, `--size 512` resizes to a square before inference. Use a separate output directory.

## Try the model zoo

```bash
python fetch.py lol
python zoo.py --splits lol --models refined refined-denoise chain gamma4 sci-medium --save --out runs/demo
```

Open `runs/demo/index.html` to compare models and references with a slider. This run also writes `scores.csv` and `report.md`. To compare your own photos offline use `python zoo.py --input photos --models refined single-refined chain gamma4 --only-save`. Third-party models fetch their own weights on first use. See [usage, terms and additional datasets](ZOO.md).

Fine-tuning improved mean PSNR by 0.67 dB on 26 held-out real pairs and 1.71 dB on 26 synthetic pairs. Mean BRISQUE worsened on all five unpaired sets. See the [selection protocol](results/refinement/README.md).

We used LOL-v1 eval15 for the base checkpoint selection. Treat those scores as development results. In the pinned LOL-v2 real mirror, 91 of 100 pairs overlap the LOL-v1 training set on at least one side. Our [pixel audit](results/overlap.txt) found no exact matches in the synthetic split. The older paper-style tables below score at 256 × 256.

| Native RGB PSNR (dB) | Refined | + Denoise | Base | HVI-CIDNet | Zero-DCE | SCI medium | Gamma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LOL-v1 development | 19.22 | 19.24 | 18.48 | 23.22 | 14.86 | 14.85 | 16.87 |
| LOL-v2 real, training overlap | 19.18 | 19.25 | 17.96 | 29.78 | 18.06 | 17.36 | 17.57 |
| LOL-v2 synthetic | 16.39 | 16.39 | 14.41 | 16.78 | 17.76 | 15.43 | 17.48 |

These are local measurements using one checkpoint per method across splits. HVI-CIDNet uses [supervised LOL-v1 weights](https://huggingface.co/Fediory/HVI-CIDNet-LOLv1-wperc). The [12-way comparison](results/paired/report.md) includes controls and reports SSIM, MSE and LPIPS. See [per-image results](results/paired/scores.csv), [scores by training overlap](results/paired/strata.csv), [52 custom holdout pairs](results/holdout/report.md), [latency](results/latency.csv) and [model terms](ZOO.md).

## Train

Download [LOL-v1 from the RetinexNet project](https://daooshee.github.io/BMVC2018website/) and extract it as `LOLdataset/`. Use `our485/{low,high}` for training and reserve `eval15/{low,high}` for evaluation. The default training loop shuffles each domain independently. The April preset shuffles the dark inputs and draws bright samples with replacement. You can substitute any two RGB image folders.

For the default model, start from the bundled unpaired checkpoint and run `python refine.py`. This produces `runs/refine/raw-05.pt`. See the [nine-run search](results/refinement/README.md) and [base training sweep](results/sweep.md) for details. To recreate the earlier `chain10` checkpoint and keep snapshots every two epochs, use

```bash
python train.py --dark LOLdataset/our485/low --bright LOLdataset/our485/high \
  --out runs/lol --size 128 --lr 0.0002 --epochs 10 --workers 2 \
  --non-saturating --save-every 2 --cumulative-skip
```

Each epoch saves `enhance.pt` for inference and `latest.pt` for recovery. To resume an interrupted run, repeat the command with `--resume runs/lol/latest.pt`. Keep the original schedule and total epoch count. Hardware and software versions can affect the learned weights.

For the published optimizer settings, omit the overrides and run

```bash
python train.py --dark data/train/dark --bright data/train/bright --out runs/paper
```

This uses Adam (β₁ = 0.5, β₂ = 0.999), 200 epochs, cosine decay from 0.04 and the minimax objective in Eq. 1. The printed learning rate is unusually high. A 12-step check at 0.04 produced poor images. We recommend the first command for a short run. Its non-saturating generator objective minimizes −log D(fake).

### April 2020 CycleGAN experiment

A saved training configuration from April 3, 2020 identifies a custom `sight` model built on [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/b21e552cf26bc6dbafd8161f77662367804a13c4). It records an experiment on EnlightenGAN-Mix with a learning rate of **0.0004**. The paper reports **0.04**. The exact settings of the published run are still unknown.

To run the first five epochs on LOL-v1 and keep the original schedule, use

```bash
python train.py --sight --dark LOLdataset/our485/low --bright LOLdataset/our485/high \
  --out runs/sight --until 5 --save-every 1
```

To continue, remove `--until 5` and add `--resume runs/sight/latest.pt`. To test the single-stage ablation, start a new run with `--single` and a different output folder.

- The saved options specify a chain generator, basic PatchGAN, instance normalization, normal initialization (σ = 0.02), LSGAN, batch size 2, 286 → 256 random crops, flips, and a 50-image pool. The preset uses two independent pools and saves both on resume.
- The archived scheduler sets cosine `T_max` to 100. The matching upstream training loop runs 100 + 100 epochs. With those settings the learning rate reaches zero after epoch 100 and rises again. Use `--until` for a shorter check.
- The custom `sight_model.py` is missing. We use the recovered generator for all links and the paper's loss weights. The options also list `netG2=resnet_9blocks` and standard CycleGAN lambda values. It is unknown whether the custom model used them.

After five epochs, [two stages](results/lol-sight-05.csv) reached 16.03 dB and 0.6922 SSIM on LOL-v1 eval15. [One stage](results/lol-sight-single-05.csv) reached 16.91 dB and 0.7322 SSIM. This is a short ablation of the reconstructed setup. The single-stage generator differs from the CycleGAN baseline in Table II.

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
| [Input](results/lol-eval15.csv) | 12557.62 | 0.1909 | 7.80 |
| [Gamma](results/lol-eval15.csv) | 1489.68 | 0.7638 | 17.58 |
| [Table I, epoch 2](results/lol-eval15-02.csv) | 1555.87 | 0.7223 | 17.13 |
| [Table I, epoch 10](results/lol-eval15.csv) | 1612.23 | 0.6495 | 16.82 |
| [Cumulative, epoch 2](results/lol-skip-02.csv) | 1635.93 | 0.7345 | 16.60 |
| [Cumulative, epoch 10](results/lol-skip-10.csv) | 1209.36 | 0.7242 | 18.13 |

At epoch 10 the cumulative skip improved mean PSNR by 1.32 dB (before rounding the table entries) over the Table I implementation. Gamma had higher SSIM. Some enhanced images still show color shifts and amplified noise. These comparisons are exploratory given the small test set, repeated evaluation and single seed.

Training used PyTorch 2.3.0 on an RTX 6000 Ada. Evaluation used Apple MPS with PyTorch 2.16.0, Pillow 13.0.0 and scikit-image 0.26.0. The earlier [epoch 2](weights/lol-02.pt) and [epoch 10](weights/lol-10.pt) checkpoints still use the Table I path. Inference reads the architecture from the checkpoint.

A separate [256 × 256 training run](results/lol-basic70-04.csv) reached 17.32 dB and 0.7104 SSIM. To repeat it, use the cumulative training command with a new output directory, replace the size, epochs and workers with `--size 256 --epochs 4 --workers 4`, and add `--batch-size 4 --basic70`. Several settings changed together, so this run cannot isolate the effect of resolution.

### Published results

Table II in the [author manuscript](ChainGAN-ICPR2022.pdf) reports the following results on 267 pairs. Training used 1,018 dark and 1,143 normal-light images from multiple sources. The two tables use different test data and should be read separately.

| Method | MSE ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| RetinexNet | 4309.1 | 0.464 | 12.61 |
| LIME | 3953.1 | 0.549 | 13.69 |
| Gamma | 5658.2 | 0.540 | 11.97 |
| CycleGAN | 2816.5 | 0.535 | 16.08 |
| ChainGAN | 2201.2 | 0.593 | 16.73 |

We checked the archived scores for all 267 unique images. The per-image means for ChainGAN were 2201.222490 MSE, 0.592604 SSIM and 16.732858 dB. The archived gamma mean is 11.976685 dB. The table retains the paper's printed 11.97. This check uses historical scores. The original pixels and model weights remain unavailable.

If you have the original files, add `--paper-ids` to the benchmark command. It selects stems `low00043`–`low00046` and `low00053`–`low00315`, requires all 267 in every folder and ignores other stems. Arrange references and predictions under the same stems as their inputs. Filenames alone cannot verify image content or pairing.

[Compare the eight published scenes locally](viewer/index.html) or open the [online viewer](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/). These panels come from the paper. The benchmark reads original image files.

## Implementation notes

- [model.py](model.py) supports two interpretations of Table I. Let `b1`, `b3` and `b5` be the raw outputs of blocks 1, 3 and 5. Both paths feed `b3 + b1` into block 4. The default feeds `b5 + b3` into the final convolution. The recovered generator reassigns block 3 after addition and passes `b5 + (b3 + b1)` to the final convolution. Use `--cumulative-skip` for this version.
- The default discriminator uses Table I strides 2, 2, 2, 2, 1 for a 94 × 94 receptive field. Use `--patch70` for the 70 × 70 field in the text. The prototype's `--basic70` variant also applies LeakyReLU after the first convolution. The recovered file defines multiple discriminators. It does not identify the one used in the final paper.
- We compared the cumulative generator and basic discriminator with the archived PyTorch classes using identical parameters and instance normalization. CPU outputs and input gradients matched exactly across three generator input shapes and two discriminator input shapes. This checks the network definitions only.
- The four link cycles and two full cycles use L1. Each adversarial and link cycle term has weight 0.05. Each full cycle, full identity and brightness term has weight 0.1. Link identity applies only to Gdm and Gbm, each with weight 0.1.
- Images use RGB in [−1, 1]. For cycles and identities that start in the medium domain, we square bright RGB values in [0, 1] and scale back. This choice follows an early prototype. The paper leaves the sampling rule unspecified.
- Brightness follows Eqs. 6–7 as printed. For each channel and pixel, compute `max(abs(mean_batch(log((m+ε)/(b+ε))) - r) - t, 0)` in [0, 1], then average. We use r = 0.2, t = 0.4 and ε = 10⁻⁶. The prose swaps the roles of r and t.
- Training defaults to a square 256 × 256 resize and batch size 1. The paper does not specify these, the interpolation filter or the exact SSIM implementation.
- For Table IV ablations, use separate output folders with `--single`, `--no-identity`, or `--no-identity --no-brightness`. The single-stage variant uses the same generator architecture with one mapping in each direction. Table III reports human judgments and requires a separate user study.

Run `python -m unittest -v` for offline CPU checks of training, inference and scoring.

## Offline release bundle

Download [all four SafeTensors checkpoints and the standalone runner](https://huggingface.co/mikelmh025/ChainGAN/tree/main) from Hugging Face. The [model card](https://huggingface.co/mikelmh025/ChainGAN) explains how to run them. To rebuild the bundle from this repository, run

```bash
python -m pip install "safetensors>=0.4"
python package_hf.py --out runs/huggingface
```

This local export creates a [model card](MODEL_CARD.md), the [author manuscript](ChainGAN-ICPR2022.pdf), the MIT license, four SafeTensors files, a minimal inference runner, result CSVs and SHA-256 checksums. It compares the exported networks with the originals and makes no network requests. No Hub credentials are needed.

## License

The [MIT license](LICENSE) covers the original ChainGAN code in this repository and the checkpoints trained for this reconstruction. The paper, its figures and the datasets are excluded. Third-party code and model weights retain their own terms. See [HVI-CIDNet](cidnet/LICENSE), [SCI](notices/SCI.txt) and the [model zoo](ZOO.md) for attribution and restrictions, including Zero-DCE’s non-commercial terms.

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
