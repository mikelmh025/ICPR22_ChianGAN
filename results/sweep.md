# ChainGAN learning rate sweep

Two unpaired LOL-v1 training runs with seed 42 and the April preset. Each ran for 20 epochs of the original 200-epoch schedule. We selected the checkpoint with the highest mean native-resolution RGB PSNR on eval15. The same 15 images serve as development data. The two LOL-v2 splits did not enter the selection rule.

| Initial LR | Epoch | PSNR ↑ | SSIM ↑ |
| ---: | ---: | ---: | ---: |
| 0.0004 | 5 | 15.70 | 0.5879 |
| 0.0004 | 10 | 17.67 | 0.6424 |
| 0.0004 | 15 | 18.48 | 0.6610 |
| 0.0004 | 20 | 16.23 | 0.5384 |
| 0.0002 | 5 | 15.11 | 0.5802 |
| 0.0002 | 10 | 17.74 | 0.6444 |
| 0.0002 | 15 | 17.03 | 0.5779 |
| 0.0002 | 20 | 15.89 | 0.6134 |

Selected [checkpoint](../weights/sight.pt) · LR 0.0004, epoch 15. [Per-image scores](sweep.csv).

```bash
for lr in 0.0004 0.0002; do
  python train.py --sight --dark LOLdataset/our485/low --bright LOLdataset/our485/high \
    --lr "$lr" --until 20 --save-every 5 --out "runs/sweep-$lr"
  for epoch in 005 010 015 020; do
    python benchmark.py --dark LOLdataset/eval15/low --reference LOLdataset/eval15/high \
      --checkpoint "runs/sweep-$lr/enhance-$epoch.pt" --size 0 --csv "runs/$lr-$epoch.csv"
  done
done
```

The 0.0004 job resumed from epoch 5. The other job started from scratch. Both use 256-pixel crops, batch size 2 and two generators for enhancement. The lower learning rate alone did not guarantee better results. Hardware and random operations can affect the exact scores.
