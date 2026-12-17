# M2: person re-identification on Market-1501

Standard protocol: 3,368 queries against 15,913 gallery boxes (19,732 minus 3,819 junk boxes) of 750 people never seen in training, plus distractors; gallery boxes of the same person from the same camera are excluded. Features are L2-normalised, ranked by cosine; trained models average the image and its mirror.

| model | training | rank-1 | rank-5 | mAP | params | CPU ms / crop |
|---|---|---:|---:|---:|---:|---:|
| mobilenetv3 | ImageNet only (no re-ID training) | 10.6% | 21.7% | 3.2% | 3.7 M | 13.7 |
| resnet50 | ImageNet only (no re-ID training) | 13.5% | 25.1% | 4.1% | 25.1 M | 115.6 |
| CLIP ViT-B/16 | zero-shot (image encoder) | 9.9% | 21.3% | 2.7% | 86 M | – |
| mobilenetv3 | Market-1501, 120 epochs (46 min on a T4) | **92.1%** | 97.7% | **79.6%** | 3.7 M | 13.7 |
| resnet50 | Market-1501, 120 epochs (95 min on a T4) | **94.6%** | 98.1% | **86.4%** | 25.1 M | 115.6 |
