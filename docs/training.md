# Training ChainGAN

[ChainGAN](../README.md) · [Model zoo](ZOO.md) · [Results](../results/README.md)

## Data and checkpoints

Run all commands from the repository root. [Install the base dependencies](../README.md#enhance-a-photo) first. The unpaired training stage and synthetic restoration stage use different objectives. The base learns both directions between exposures. Fine-tuning updates only the forward generators and uses a frozen copy of the base model as an anchor.

Download [LOL-v1 from the RetinexNet project](https://daooshee.github.io/BMVC2018website/) and extract it as `LOLdataset/`. Use `our485/{low,high}` for training and reserve `eval15/{low,high}` for evaluation. The default training loop shuffles each domain independently. The April preset shuffles the dark inputs and draws bright samples with replacement. You can substitute any two RGB image folders.

## Rebuild the default model

The base checkpoint was selected after 15 epochs. To reproduce both steps from scratch, keep the full schedule and stop at epoch 15.

```bash
python train.py --sight --dark LOLdataset/our485/low --bright LOLdataset/our485/high \
  --lr 0.0004 --until 15 --save-every 5 --out runs/base
python -m chaingan.refine --checkpoint runs/base/enhance-015.pt --out runs/restoration
```

The final checkpoint is `runs/restoration/raw-05.pt`. GPU type and software versions can affect repeat runs.

## Short training run

For the default model, start from the bundled unpaired checkpoint and run `python -m chaingan.refine`. This produces `runs/refine/raw-05.pt`. See the [nine-run search](../results/refinement/README.md) and [base training sweep](../results/sweep.md) for details. To recreate the earlier `chain10` checkpoint and keep snapshots every two epochs, use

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

After five epochs, [two stages](../results/lol-sight-05.csv) reached 16.03 dB and 0.6922 SSIM on LOL-v1 eval15. [One stage](../results/lol-sight-single-05.csv) reached 16.91 dB and 0.7322 SSIM. This is a short ablation of the reconstructed setup. The single-stage generator differs from the CycleGAN baseline in Table II.

## Offline release bundle

Download [all four SafeTensors checkpoints and the standalone runner](https://huggingface.co/mikelmh025/ChainGAN/tree/main) from Hugging Face. The [model card](https://huggingface.co/mikelmh025/ChainGAN) explains how to run them. To rebuild the bundle from this repository, run

```bash
python -m pip install "safetensors>=0.4"
python -m chaingan.package_hf --out runs/huggingface
```

This local export creates a [model card](MODEL_CARD.md), the [author manuscript](../ChainGAN-ICPR2022.pdf), the MIT license, four SafeTensors files, a minimal inference runner, result CSVs and SHA-256 checksums. It compares the exported networks with the originals and makes no network requests. No Hub credentials are needed.
