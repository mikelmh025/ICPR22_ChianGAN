---
license: mit
pipeline_tag: image-to-image
library_name: pytorch
tags:
  - low-light-image-enhancement
  - image-restoration
  - image-to-image
  - gan
---

# ChainGAN · Low-light enhancement

A compact PyTorch reconstruction of [Low-light Image Enhancement Using Chain-consistent Adversarial Networks](https://doi.org/10.1109/ICPR56361.2022.9956704), by Minghao Liu, Jiahao Luo, Xiaohan Zhang, Yang Liu and James Davis, ICPR 2022. See the [research repository](https://github.com/mikelmh025/ICPR22_ChianGAN) for the manuscript, architecture caveats and training code.

[arXiv:2612.36108](https://arxiv.org/abs/2612.36108) · [Hugging Face Papers](https://huggingface.co/papers/2612.36108) · [Author manuscript (PDF)](ChainGAN-ICPR2022.pdf) · [Training and benchmarks](https://github.com/mikelmh025/ICPR22_ChianGAN) · [Interactive Figure 2](https://mikelmh025.github.io/Minghao-web-page/labs/chaingan/)

## Choose a checkpoint

| File | Stages | Parameters | Purpose |
| --- | ---: | ---: | --- |
| [model.safetensors](model.safetensors) | 2 | 302,470 | Default model with an additional restoration fine-tuning step |
| [unpaired.safetensors](unpaired.safetensors) | 2 | 302,470 | Reconstructed unpaired training recipe |
| [single-base.safetensors](single-base.safetensors) | 1 | 151,235 | Unpaired architecture control |
| [single-refined.safetensors](single-refined.safetensors) | 1 | 151,235 | Fine-tuned architecture control |

All four checkpoints contain forward generators trained for this reconstruction. The original 2022 training script, full data split and weights remain unavailable. Each SafeTensors file includes the stage count and skip configuration in its ChainGAN metadata. No pickle loader is needed for these weights.

## Local inference

Download the files into one folder. Use Python 3.10+ with a PyTorch build for your device. The included runner accepts a single image or a directory of photos. It selects CUDA, Apple MPS or CPU automatically.

```bash
python -m pip install -r requirements.txt
python inference.py --input photo.jpg --output enhanced
python inference.py --checkpoint unpaired.safetensors --input photos --output baseline
```

Add `--denoise` to reduce noise after enhancement. This uses local luma and chroma statistics and the same weights. It may soften texture. We chose the strength on [validation](results/denoise/selection.csv). On 26 real holdout pairs SSIM rose from 0.3963 to 0.5539 and LPIPS fell from 0.6841 to 0.5037. On 26 synthetic pairs LPIPS rose slightly from 0.3587 to 0.3590. See the [holdout scores](results/holdout/scores.csv).

The input is decoded as RGB, mapped to [−1, 1] and enhanced at native resolution. Output is rounded to 8-bit RGB PNG. The optional `--size 512` resizes inputs to a 512 × 512 square. Use an output directory outside the input tree.

## Training and evaluation

The two-stage model estimates a medium exposure followed by a brighter one. Pretraining uses independently sampled images from the two domains of LOL-v1 our485. Fine-tuning adds synthetic exposure and noise degradation to bright crops and penalizes deviations from the base model on real dark images. The architecture stays fixed. These experiments use settings from an archived April 2020 configuration and assumptions documented in the research repository.

We used LOL-v1 eval15 to choose base checkpoints. For fine-tuning we used a separate subset of the LOL-v2 training folders with 32 real and 32 synthetic pairs for model selection. We set aside another 26 pairs per source for the [stage comparison](results/ablation/holdout.csv). These small custom subsets were screened for highly similar images and differ from the official test splits.

| Fine-tuned model | Real PSNR | Real SSIM | Synthetic PSNR | Synthetic SSIM | 720p latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single stage | 16.55 | 0.3879 | 15.87 | 0.7135 | 19.69 ms |
| Two stages | 16.30 | 0.3963 | 16.02 | 0.7038 | 39.49 ms |

The two stages did not consistently improve image quality across these small sets. The single-stage model uses half the parameters and was faster on a single RTX 6000 Ada. Latencies are medians of 50 synchronized batch-one forwards after 10 warmups.

Scores are native-resolution RGB8 PSNR (dB) and SSIM averaged by image. The [paired comparisons](results/paired/scores.csv) include a LOL-v2 real mirror where 91 of 100 test pairs have at least one exact image match to our LOL-v1 training data. That split is unsuitable for estimating generalization here. Fine-tuning improved the two-stage model's mean paired scores, but mean BRISQUE worsened on [five unpaired collections](results/unpaired/scores.csv). The [timings](results/ablation/speed.csv) cover model calls only.

The paired CSVs also report LPIPS-Alex v0.1, where lower scores indicate closer agreement with the reference. See [results grouped by overlap with our485](results/paired/strata.csv) and [600 × 400 adapter timings](results/latency.csv), which include transfers and RGB conversion. External methods appear only in the scores. Their weights are excluded.

## Limitations

Designed for research and photographic enhancement. Exposure, texture and color may change. Compare against the input before using an output where fidelity matters. The runner expects rendered RGB photos and does not preserve RAW sensor values, EXIF or transparency.

## License

The [MIT license](LICENSE) covers the ChainGAN code and the four reconstructed checkpoints. The included author manuscript and its figures are excluded. Datasets, third-party models and their software retain their respective terms.

## Citation

```bibtex
@inproceedings{liu2022chaingan,
  title={Low-light Image Enhancement Using Chain-consistent Adversarial Networks},
  author={Liu, Minghao and Luo, Jiahao and Zhang, Xiaohan and Liu, Yang and Davis, James},
  booktitle={2022 26th International Conference on Pattern Recognition (ICPR)},
  pages={713--719},
  year={2022},
  doi={10.1109/ICPR56361.2022.9956704}
}
```
