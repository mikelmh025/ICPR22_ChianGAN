# Low-light model zoo

[Home](../README.md) · [Paired results](../results/paired/report.md) · [No-reference results](../results/unpaired/report.md) · [Holdouts](../results/holdout/report.md) · [Latency](../results/latency.csv) · [Training sweep](../results/sweep.md)

## Compare your photos

Install [the base requirements](../requirements.txt) and run from the repository root. The default model is the fine-tuned two-stage ChainGAN. Its weights ship with the repo. The first command works offline.

```bash
python -m chaingan.zoo --input photos --only-save --out runs/my-chain
python -m chaingan.zoo --list
python -m chaingan.zoo --input photos --models refined refined-denoise chain gamma4 clahe sci-medium zero-dce \
  --max-edge 1280 --only-save --out runs/my-comparison
```

Open `index.html` in the chosen output folder. Choose two methods, drag the divider or swap sides. Scored galleries show per-image metrics and highlight the better value for each metric. The viewer reads local PNGs and needs no server. Give each new gallery an empty output folder. An individual input file also works. With `--only-save`, the tool writes images and skips scoring. Use `--save` for both. For plain enhancement with no gallery, use `python inference.py --input photos --output runs/enhanced`.

| Name | What runs | Source |
| --- | --- | --- |
| `refined` | Default ChainGAN with an additional restoration stage during training | [Tuning report](../results/refinement/README.md) · [weights](../weights/refined.pt) |
| `refined-denoise` | Same checkpoint with adaptive luma and chroma denoising | [Method and validation](../results/denoise/README.md) |
| `chain` | ChainGAN with cumulative residuals and the reconstructed April training preset | [ICPR 2022](../ChainGAN-ICPR2022.pdf) · [weights](../weights/sight.pt) |
| `single-base`, `single-refined` | Single-stage controls under the same search budget | [Comparison and speed](../results/ablation/README.md) |
| `chain10` | Previous two-stage run trained at 128 pixels for 10 epochs | [weights](../weights/lol-skip-10.pt) |
| `sci-easy`, `sci-medium`, `sci-difficult` | The three CVPR 2022 SCI illumination estimators. The comparison uses medium for every image. | [Ma et al.](https://github.com/vis-opt-group/SCI/tree/f6f88fd73cd614dbeee17d61a0dbde3678b7e183/CVPR) · [MIT notice](../chaingan/notices/SCI.txt) |
| `cidnet` | Supervised HVI-CIDNet trained on LOL-v1 with perceptual loss | [Yan et al., CVPR 2025](https://arxiv.org/abs/2502.20272) · [weights](https://huggingface.co/Fediory/HVI-CIDNet-LOLv1-wperc/tree/1fa9b6993413a8fe7df1ba433682ccf525349c88) · [MIT notice](../chaingan/cidnet/LICENSE) |
| `zero-dce` | Eight iterations of the learned RGB curve with Epoch99 | [Guo et al., CVPR 2020](https://github.com/Li-Chongyi/Zero-DCE) · **non-commercial use only** |
| `gamma4` | Raise RGB values in [0, 1] to the power 1/4 | Analytical baseline |
| `clahe` | Adaptive histogram equalization in HSV with clip limit 0.01 | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.equalize_adapthist) |
| `input` | Original exposure | Control |

[Inference adapters](../chaingan/peers.py) use fixed upstream checkpoints. Each requested asset downloads once into `runs/assets` and is SHA-256 checked on every load. The Zero-DCE adapter reads known tensor offsets from the digest-verified legacy file. No remote Python code runs. We checked the SCI, Zero-DCE and HVI-CIDNet adapters against upstream PyTorch inference on three input shapes each. Maximum absolute error was zero before RGB8 conversion. The common export rounds to the nearest integer, which can differ from upstream image writers.

The [CIDNet source](../chaingan/cidnet) adapts the [authors’ code](https://github.com/Fediory/HVI-CIDNet/tree/1a695d659ddaed807edb80c1bd435055d444b0ac) with local imports, PyTorch reshaping and a separate SafeTensors loader. We use one LOL-v1 checkpoint on every dataset. Gamma, intensity and saturation factors are 1. Reflect-pad the bottom and right to multiples of eight, then crop to the original shape. The parity check used 33 × 47, 128 × 128 and 400 × 600 inputs. All scores here are measured with our own evaluation protocol.

## Reproduce the comparisons

The fetcher downloads only the named evaluation subsets. It keeps source filenames, verifies image decoding and reuses existing images. Use a fresh data root to ensure the pinned files are used. Follow the terms of each dataset and model. External weights and photos stay out of Git.

Install matching PyTorch and torchvision builds for your hardware. The full comparison also requires SafeTensors for CIDNet, LPIPS for paired scores and OpenCV contrib for unpaired scores. The shell variable below selects the 12 methods and controls used in the tables.

```bash
python -m pip install -r chaingan/requirements-zoo.txt
models="refined refined-denoise chain chain10 single-base single-refined input gamma4 clahe sci-medium zero-dce cidnet"
python -m chaingan.fetch lol real synthetic
python -m chaingan.zoo --splits lol real synthetic --models $models --lpips --out runs/paired
python -m chaingan.fetch lime dicm mef npe vv
python -m chaingan.zoo --splits lime dicm mef npe vv --models $models --max-edge 768 --out runs/unpaired
python -m chaingan.tune fetch
python -m chaingan.zoo --splits holdout-real holdout-synthetic --models $models --lpips --out runs/holdout
python -m chaingan.latency
```

Each run writes `scores.csv` and `report.md`. Add `--save` for a visual comparison. Use `--root PATH` with both scripts for an alternate data root. Use a clean environment with one OpenCV package for BRISQUE. Paired evaluation and inference do not depend on OpenCV. For custom holdouts use `tune.py fetch --root PATH/tuning` with `zoo.py --root PATH`.

| Split | Images or pairs | Interpretation |
| --- | ---: | --- |
| `lol` | 15 | LOL-v1 eval15. Used for checkpoint selection, so treat as development data. |
| `real` | 100 | LOL-v2 real. **91 pairs overlap training** in the mirrors used here. |
| `synthetic` | 100 | LOL-v2 synthetic. No exact decoded RGB matches to our LOL-v1 training split. |
| `holdout-real`, `holdout-synthetic` | 26 each | Custom subsets of LOL-v2 Train, [screened for ChainGAN](../results/refinement/README.md). Other models may have used these images. |
| `lime`, `dicm`, `mef`, `npe`, `vv` | 10, 44, 79, 75, 24 | No paired targets. Counts refer to this mirror and can vary across collections. |

The [split list](../chaingan/manifests/splits.txt) pins the inputs. Paired images come from [data4LLIE](https://huggingface.co/datasets/apeanut/data4LLIE/tree/73482cc0cd72f391b265e25e7334fd4acfc69405), with background in [RetinexNet](https://daooshee.github.io/BMVC2018website/) and the [LOL-v2 project](https://github.com/flyywh/CVPR-2020-Semi-Low-Light). Unpaired images come from the [Low-Light collection](https://github.com/smallsmallchiken/Low-Light/tree/53032c3ea9039e05694821412598552b67dc985c). Named splits require the complete set of input IDs. LOL-v2 real maps low00690 to normal00690 by numeric ID.

**Overlap audit.** Run `python -m chaingan.overlap` with the default training paths from the [training guide](../README.md#train), or set `--train-low` and `--train-high`. The [audit](../results/overlap.txt) compares decoded image dimensions and RGB bytes in the same domain. Of the 100 real pairs, 86 inputs and 91 targets match a training image. Different exposures, crops and recompressed images can escape this check. We have not audited the training sets of other methods.

The [stratified scores](../results/paired/strata.csv) use the same partition for all methods. For example, HVI-CIDNet reached 30.40 dB on the 91 matching pairs and 23.44 dB on the other nine. Those groups differ in scene content and size. The difference alone cannot establish memorization. To recompute the groups, run `python -m chaingan.overlap --splits real --scores runs/paired/scores.csv --csv runs/strata.csv` after downloading the training set.

**Protocol.** The paired suite uses native resolution, RGB8 MSE, per-image PSNR with peak 255 and channel-averaged SSIM with an 11 × 11 Gaussian window, σ = 1.5 and population covariance. No target-based exposure adjustment. All tables use arithmetic means within a split. The [paper-style evaluator](../benchmark.py) defaults to 256 × 256 scoring, so its scores belong in separate tables. For unpaired images the long edge is capped at 768 pixels before inference, preserving aspect ratio. We report the [OpenCV BRISQUE](https://docs.opencv.org/4.x/d8/d99/classcv_1_1quality_1_1QualityBRISQUE.html) score and mean RGB. A dark input can get a good BRISQUE score. Inspect the images before drawing conclusions about enhancement.

Optional `--lpips` uses [LPIPS-Alex v0.1](https://github.com/richzhang/PerceptualSimilarity) on paired RGB8 outputs and references scaled to [−1, 1]. Lower is better. Both dimensions must be at least 64 pixels. On first use torchvision downloads AlexNet to its PyTorch cache. The LPIPS package supplies the calibration weights.

[Adapter latency](../results/latency.csv) measures decoded RGB image to RGB image, including device transfers, padding and output conversion. Each model processes the same 15 native 600 × 400 photos in rotating order for 30 warmups and 90 timed calls. CUDA calls are synchronized. File I/O, model loading and scoring are excluded. The [720p stage comparison](../results/ablation/speed.csv) times only network execution.

Runs used RTX 6000 Ada, PyTorch 2.3, torchvision 0.18, LPIPS 0.1.4, NumPy 1.26.4, Pillow 10.3, scikit-image 0.24 and OpenCV contrib 4.10. Different builds may change rounded pixels. All methods use their own training recipes and the same evaluation inputs. These tables compare available checkpoints, without retraining competing methods on a common training set.

## Bring another method

Use `--checkpoint label=path` for extra ChainGAN inference weights or `--predictions label=folder` for arbitrary RGB outputs. Both flags can repeat. With predictions, run one split at a time. Each folder must mirror input stems and relative paths. File extensions may differ. Predictions must already be at the evaluation dimensions. The evaluator rejects missing, duplicate, extra or mismatched files.

```bash
python -m chaingan.zoo --splits lol --models chain --predictions Retinexformer=outputs/retinexformer \
  --out runs/external --save
python -m chaingan.zoo --input mine/dark --reference mine/bright --models input chain \
  --checkpoint trial=runs/trial/enhance.pt --out runs/custom
```

For [RetinexNet](https://daooshee.github.io/BMVC2018website/), [EnlightenGAN](https://github.com/VITA-Group/EnlightenGAN) or [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer), export each method's predictions with its own environment. Record the checkpoint and preprocessing. Leave any ground-truth mean adjustment disabled. The measured tables include only methods actually run here.
