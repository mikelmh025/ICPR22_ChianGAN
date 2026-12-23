[![ChainGAN · Low-light image enhancement. A dark street and an enhanced yellow bicycle from Figure 2.](docs/assets/chaingan.svg)](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/)

<h1 align="center">Low-light Image Enhancement Using Chain-consistent Adversarial Networks</h1>

<p align="center">
  <a href="https://mikelmh025.github.io/Minghao-web-page/pub/#low"><strong>Minghao Liu</strong></a> · Jiahao Luo · Xiaohan Zhang · Yang Liu · James Davis<br>
  <strong>ICPR 2022</strong> &nbsp;·&nbsp; University of California, Santa Cruz
</p>

<p align="center">
  <a href="ChainGAN-ICPR2022.pdf"><strong>Paper PDF</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.36108"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/papers/2612.36108"><strong>Hugging Face Papers</strong></a><br>
  <a href="https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/"><strong>Interactive Figure 2</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/mikelmh025/ChainGAN"><strong>Model weights</strong></a> &nbsp;·&nbsp;
  <a href="docs/ZOO.md"><strong>Model zoo</strong></a> &nbsp;·&nbsp;
  <a href="https://mikelmh025.github.io/Minghao-web-page/pub/">Publications</a>
</p>

ChainGAN brightens a photo in two steps. One generator estimates a medium exposure and a second produces the final image. During training, reverse generators reconstruct the input so the model can learn from unpaired photos.

The bicycle panels above come from the [published paper](https://doi.org/10.1109/ICPR56361.2022.9956704). This PyTorch reconstruction uses newly trained weights. The original checkpoints, full training script and exact mix of training images remain unavailable.

## Enhance a photo

Use Python 3.10+ with a PyTorch build for your hardware. The default weights ship with the repository.

```bash
git clone https://github.com/mikelmh025/ICPR22_ChianGAN.git ChainGAN
cd ChainGAN
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py --input photo.jpg --output runs/photos
```

Replace `photo.jpg` with an image or directory. The script selects CUDA, Apple MPS or CPU and saves full-resolution PNGs. Use a separate output folder. For grainy photos, try [`--denoise`](results/denoise/README.md). It can soften fine details.

| Choose a checkpoint | Stages | Parameters | 720p latency |
| --- | ---: | ---: | ---: |
| [Fine-tuned ChainGAN](weights/refined.pt) · default | 2 | 302,470 | 39.49 ms |
| [Single-stage control](weights/single-refined.pt) | 1 | 151,235 | 19.69 ms |
| [Unpaired ChainGAN](weights/sight.pt) · before fine-tuning | 2 | 302,470 | — |

Select a different model with `--checkpoint weights/single-refined.pt`. Times are [median network forwards on an RTX 6000 Ada](results/ablation/README.md). The [standalone download](https://huggingface.co/mikelmh025/ChainGAN/tree/main) includes four SafeTensors checkpoints.

## Compare models

```bash
python -m chaingan.fetch lol
python -m chaingan.zoo --splits lol --models refined refined-denoise single-refined chain gamma4 --save --out runs/demo
```

Open `runs/demo/index.html` to drag a divider between outputs or compare against the reference. Each run also writes per-image scores and a Markdown report. For your own photos, use `--input photos` instead of `--splits lol` and `--only-save` instead of `--save`.

### Benchmark highlights

Mean PSNR in dB at native resolution. Higher is better. Each method uses one checkpoint across splits.

| Method | LOL-v1 · 15 | LOL-v2 real · 100 | LOL-v2 synthetic · 100 |
| --- | ---: | ---: | ---: |
| ChainGAN · unpaired | 18.48 | 17.96 | 14.41 |
| **ChainGAN · fine-tuned** | **19.22** | **19.18** | **16.39** |
| ChainGAN · fine-tuned + denoise | 19.24 | 19.25 | 16.39 |
| HVI-CIDNet | 23.22 | 29.78 | 16.78 |
| Zero-DCE | 14.86 | 18.06 | 17.76 |
| SCI · medium | 14.85 | 17.36 | 15.43 |
| Gamma correction | 16.87 | 17.57 | 17.48 |

> **Reading the scores.** We selected base checkpoints on LOL-v1 eval15. In the LOL-v2 real mirror, 91 pairs share at least one image with LOL-v1 training. See the [overlap audit](results/paired/strata.csv) and [52 custom holdout pairs](results/holdout/report.md). Training protocols differ across models.

The [benchmark guide](docs/ZOO.md) covers 12 methods and controls across eight evaluation sets, plus adapters for your own predictions. Browse [paired results](results/paired/report.md) for SSIM and LPIPS, [unpaired results](results/unpaired/report.md) for BRISQUE, or [all experiments](results/README.md) for per-image data.

## Train

The [training guide](docs/training.md) covers data preparation, the recovered April 2020 preset, checkpoint selection and resuming training. With LOL-v1 extracted to `LOLdataset/`, run this to fine-tune the bundled unpaired checkpoint.

```bash
python -m chaingan.refine --out runs/refine
python inference.py --checkpoint runs/refine/raw-05.pt --input photo.jpg --output runs/refined
```

| Research question | Where to look |
| --- | --- |
| What could be recovered from the original experiments? | [Architecture and losses](docs/reproduction.md#implementation-notes) · [Paper results](docs/reproduction.md#published-results) |
| How did we choose the default model? | [Base training](results/sweep.md) · [Nine fine-tuning runs](results/refinement/README.md) |
| Does the second stage help? | [Quality and speed comparison](results/ablation/README.md) |
| How do I reproduce the benchmarks? | [Model zoo](docs/ZOO.md) · [Paper-style evaluator](docs/reproduction.md#paper-style-benchmark) |

Run `python -m unittest -v` for offline checks. See [how to export SafeTensors](docs/training.md#offline-release-bundle) to rebuild the Hugging Face package.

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

## License

The [MIT license](LICENSE) covers the original ChainGAN code in this repository and the checkpoints trained for this reconstruction. The paper, its figures and the datasets are excluded. Third-party code and model weights retain their own terms. See [HVI-CIDNet](chaingan/cidnet/LICENSE), [SCI](chaingan/notices/SCI.txt) and the [model zoo](docs/ZOO.md) for attribution and restrictions, including Zero-DCE’s non-commercial terms.
