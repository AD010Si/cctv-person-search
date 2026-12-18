# cctv-person-search: find people in CCTV by appearance or by description

![tests](https://github.com/AD010Si/cctv-person-search/actions/workflows/ci.yml/badge.svg)

Security teams search hours of CCTV for "the man in the red jacket with a backpack near gate 3". This project builds
that search end to end on public data and a CPU-only laptop, and measures every stage:

1. **Detect and track** every person in the video (YOLO + ByteTrack, MOT17).
2. **Re-identify**: an embedding that says "same person" across time and cameras (Market-1501).
3. **Re-ID inside tracking**, so a person who is hidden for a moment keeps their ID.
4. **Text search**: CLIP embeddings per track, queried in natural language; evaluated with Market-1501's attribute labels.
5. **Search app**: video → tracks → index → web page with time and zone filters.

| Milestone | Status |
|---|---|
| M1 Person detection + tracking on MOT17 | ✅ IDF1 57.7% with a COCO-only YOLO11n at 1280 px, 345 ms/frame on a laptop CPU |
| M2 Re-ID model on Market-1501 | ✅ ResNet50 94.6% rank-1 / 86.4% mAP; MobileNetV3 92.1% / 79.6% at 14 ms per crop on CPU |
| M3 Re-ID inside the tracker | ✅ ID switches −27% (154 → 113), IDF1 +1.2 with YOLO11n; +162 ms/frame on CPU |
| M4 Natural-language search over tracks | ✅ SigLIP + adapter 26.8% crop mAP, 31.9% proxy-track mAP, 88.3% crop hit@10 |
| M5 Search app, CPU latency, demo | ✅ 404 MOT17 tracks, 37.5 ms median text search on CPU |

## M1: detect and track people (MOT17)

7 MOT17 training sequences (5,316 frames; 3 static and 4 moving cameras, day and night). The detectors are
COCO-pretrained YOLO11 models that never saw MOT17. Tracker settings are chosen on the **first half** of every
sequence (max IDF1) and reported on the **second half**, scored with the MOTChallenge rules (people on vehicles,
reflections and static figures are not counted as errors; only visible-flagged pedestrians are ground truth).
Full tables: [`docs/results/tracking_m1.md`](docs/results/tracking_m1.md).

| detector | CPU ms / frame | tracker | MOTA | IDF1 | ID switches | recall | precision |
|---|---:|---|---:|---:|---:|---:|---:|
| YOLO11n @ 640 | 112 | SORT | 29.5% | 43.2% | 104 | 32.3% | 92.5% |
| YOLO11n @ 640 | 112 | ByteTrack | 31.2% | 44.4% | 81 | 34.5% | 91.6% |
| YOLO11s @ 640 | 264 | ByteTrack | 34.5% | 49.1% | 88 | 38.6% | 90.7% |
| **YOLO11n @ 1280** | 345 | SORT | 42.6% | 55.8% | 199 | 48.4% | 89.9% |
| **YOLO11n @ 1280** | 345 | **ByteTrack** | **44.6%** | **57.7%** | 154 | 52.0% | 87.9% |
| benchmark's own Faster R-CNN detections | – | ByteTrack | 47.5% | 58.1% | 201 | 49.0% | 97.7% |

What this shows:
- **Input resolution matters more than model size.** MOT17 is 1080p and many people are under 60 px tall; at 640 px
  they shrink to ~20 px and vanish. Doubling the input lifts IDF1 by 13 points; a 2.4x bigger model at 640 lifts it
  by 5 at a similar CPU cost.
- **ByteTrack beats SORT with every detector** (+1 to +3 IDF1, fewer ID switches for YOLO): it keeps low-score
  boxes for a second matching round, which catches people as they become partly hidden.
- A COCO-only nano model at 1280 px comes within 0.4 IDF1 of the benchmark's Faster R-CNN detections. Its lower
  precision is mostly people on posters, reflections and partial bodies the ground truth leaves out.
- Recall stays near 50% for every detector because the ground truth includes heavily occluded people. Those are
  the cases where re-ID (M2, M3) has to carry the identity across the gap.
- The tracker costs 3.4 ms per frame in pure NumPy; the detector is the whole budget.
- **Hardest scenes:** MOT17-02 (crowded static street, IDF1 41%) and MOT17-10 (moving camera at night, 82 of the
  201 ID switches).

The metric code is checked against `py-motmetrics` on the same boxes (`scripts/crosscheck_motmetrics.py`):
MOTA 47.45% vs 47.46%, IDF1 57.61% vs 57.61%, identical ID switches, FP/FN within 3 out of ~28,000.

## M2: re-identification (Market-1501)

An embedding network that maps a person crop to a 2048-d (ResNet50) or 960-d (MobileNetV3) vector, trained so the
same person from different cameras lands close together. Recipe from *Bag of Tricks* (Luo et al., 2019): last stride
1, BNNeck, ID loss with label smoothing + batch-hard triplet loss, P × K = 16 × 4 batches, random erasing, 120
epochs. Trained on Kaggle (2 × T4, `notebooks/kaggle_reid.ipynb`); weights stay out of git.

Standard protocol: 3,368 query crops against 15,913 gallery crops (750 people never seen in training, plus
distractors; the 3,819 junk crops are dropped); gallery
crops of the same person from the same camera are excluded, so every match is cross-camera. All numbers are from
`eval_reid.py rescore` on the exact standard sets (24 official files named `*.jpg.jpg` are counted; skipping them,
as a naive `*.jpg` filename pattern does, leaves the sets 6 queries / 16 gallery crops short). Full table: [`docs/results/reid_m2.md`](docs/results/reid_m2.md).

| model | training | rank-1 | rank-5 | mAP | params | CPU ms / crop |
|---|---|---:|---:|---:|---:|---:|
| CLIP ViT-B/16 image encoder | none (zero-shot) | 9.9% | 21.3% | 2.7% | 86 M | – |
| ResNet50 | ImageNet only | 13.5% | 25.1% | 4.1% | 25.1 M | 116 |
| MobileNetV3-Large | Market-1501, 46 min | 92.1% | 97.7% | 79.6% | 3.7 M | **14** |
| **ResNet50** | Market-1501, 95 min | **94.6%** | **98.1%** | **86.4%** | 25.1 M | 116 |

What this shows:
- **Generic features do not re-identify people.** ImageNet and CLIP features find the right person first in only
  10–14% of queries: they encode "a person in a dark jacket", which matches hundreds of people. Metric learning on
  identities raises rank-1 seven-fold.
- The ResNet50 result matches the published *Bag of Tricks* numbers (94.1% / 85.7% without center loss,
  94.5% / 85.9% with it), so the training pipeline is sound.
- **MobileNetV3 is the CPU choice:** 2.5 points of rank-1 for an 8x speed-up (14 vs 116 ms per crop). With ~12 people
  per frame that is the difference between ~170 ms and ~1.4 s per frame. M3 uses it.
- mAP lags rank-1 because it needs *every* photo of the person ranked high, including back views and other cameras;
  rank-1 needs only one.

## M3: re-ID inside the tracker

ByteTrack follows people by box overlap and a motion model. When someone is hidden for longer than the motion
prediction stays useful, they come back with a new ID. M3 gives every track an appearance memory (a running mean of
its MobileNetV3 embeddings) and uses it in two places:
- **Appearance in matching** (the BoT-SORT cost): when a box overlaps a track, it can be claimed by appearance even
  if the motion model placed it badly.
- **Re-attach:** before a leftover box starts a new ID, the lost tracks that were last seen nearby get a chance to
  claim it by appearance alone. The Kalman state is reset, since the old motion is stale.

Embeddings of every box are cached once (`scripts/embed_dets.py`). Each variant is tuned on the first half and
reported on the second, as in M1. Full tables: [`docs/results/reid_tracking_m3.md`](docs/results/reid_tracking_m3.md).

**Do Market-1501 embeddings transfer to MOT17?** Mostly yes. Across ~4,500 same-person pairs (≥ 1 s apart) and
~134,000 different-person pairs, a same-person pair is the closer one 93% of the time (AUC 0.93; 0.91 on YOLO boxes).
Median distance is 0.18 for the same person and 0.37 for different people. Only 0.3% of different-person pairs are
closer than 0.15.

| detector | tracker | MOTA | IDF1 | ID switches | CPU cost |
|---|---|---:|---:|---:|---:|
| YOLO11n @ 1280 | ByteTrack (M1) | 44.6% | 57.7% | 154 | 345 ms (detector) |
| YOLO11n @ 1280 | + appearance in matching | 44.6% | 58.0% | 148 | |
| YOLO11n @ 1280 | + re-attach lost tracks | 44.7% | 58.7% | 118 | |
| YOLO11n @ 1280 | **+ both** | **44.7%** | **58.9%** | **113** | +162 ms re-ID, +4 ms tracker |
| benchmark Faster R-CNN | ByteTrack (M1) | 47.5% | 58.1% | 201 | |
| benchmark Faster R-CNN | + both | 47.7% | 58.1% | 164 | +196 ms re-ID |

What this shows:
- **Re-ID cuts ID switches by 18–27%**, most where motion alone fails. On the night-time moving camera (MOT17-10)
  switches drop 82 → 66 and 28 → 15; in the crowded static street (MOT17-02) they drop 27 → 12 with YOLO.
- **Re-attach does most of the work.** At 14–30 fps, boxes of the same person overlap heavily from frame to frame, so
  appearance rarely changes a match that IoU already gets right. Where appearance pays off is after a gap.
- **IDF1 moves less than ID switches (+0 to +1.2 points).** About 26,000 ground-truth boxes are never detected, and a
  few hundred switches are small next to that. Recall caps IDF1, and re-ID cannot add boxes the detector missed.
- **Small effects are noisy.** With the benchmark detections, each part alone adds 0.3 IDF1 on the second half, but the
  combination tuned on the first half ties the baseline. Differences under ~0.5 IDF1 should be treated as noise
  here; the drop in ID switches is consistent in every row.
- **Cost:** ~12 boxes per frame × 13 ms = ~160 ms per frame on CPU, about half the detector's time. The full
  YOLO11n @ 1280 + re-ID pipeline runs at ~2 fps on a laptop CPU. That is enough to index recorded video sampled at
  2 fps for search (M4–M5).

## M4 — Description search

The [full comparison](docs/results/text_search_m4.md) uses 196 generated descriptions across six query
families. The gallery contains 13,115 labeled crops of 750 people, grouped into 3,354 proxy tracks by
identity and camera. Training uses 12,936 crops of 751 separate identities. The adapter learns from
18,024 captions in a different phrasing from the main evaluation. Each query has at least three matching
test identities. Attribute labels describe a person across images, so an item can be hidden in a relevant crop.

| Text model | Crop mAP | Proxy-track mAP | Crop precision@10 | Crop hit@10 |
|---|---:|---:|---:|---:|
| CLIP B/16 | 16.2% | 20.4% | 32.1% | 70.9% |
| CLIP B/16 + adapter | 20.4% | 23.9% | 36.3% | 66.8% |
| CLIP L/14 | 14.1% | 18.0% | 27.9% | 65.8% |
| CLIP L/14 + adapter | 20.2% | 24.4% | 32.8% | 68.9% |
| SigLIP B/16 | 24.5% | 30.9% | **45.6%** | 85.7% |
| SigLIP B/16 + adapter | **26.8%** | **31.9%** | 43.9% | **88.3%** |

SigLIP with the adapter returned at least one relevant crop in the first ten for 173 of 196 descriptions.
Zero-shot SigLIP averaged more relevant crops in those ten slots. Combining both clothing colors and
a carried item remained difficult, with 13.0% crop mAP for the SigLIP adapter. Proxy tracks use ground-truth
grouping, so these metrics exclude tracking errors. The Kaggle run completed with a SigLIP configuration
warning about special token IDs outside its vocabulary. All exported vectors were finite and nonzero.

[Machine-readable results](docs/results/text_search_m4.json) include per-family scores, alternate wording
and the CLIP B/16 center-crop comparison. The evaluation saves local adapter and attribute-head weights
beside each model’s feature files under `outputs/clip/`.

### Reproduce the comparison

The [feature notebook](notebooks/kaggle_clip_features.ipynb) runs on two Kaggle T4 GPUs with internet enabled.
Save a committed run and download `p5_m4_features.zip` from its output. If the browser download stalls,
use the official [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).
Replace `OWNER/SLUG` with the portion of the notebook URL after `/code/`, omitting `/edit`.

```bash
uvx --with six kaggle auth login
uvx --with six kaggle kernels output OWNER/SLUG --file-pattern '(^|/)p5_m4_features\.zip$' -p outputs/kaggle
unzip -n outputs/kaggle/p5_m4_features.zip
mkdir -p data/market/attributes
curl -fL https://raw.githubusercontent.com/vana77/Market-1501_Attribute/master/market_attribute.mat -o data/market/attributes/market_attribute.mat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python scripts/eval_text_search.py --models openai__clip-vit-base-patch16 openai__clip-vit-large-patch14 google__siglip-base-patch16-224
```

The evaluation compares zero-shot text search, structured attribute filters and a trained text adapter.
It uses known person and camera labels to group gallery crops into proxy tracks. To evaluate just the
zero-shot B/16 model on CPU with local Market-1501 images and attributes, run `python scripts/eval_text_cpu.py`.
That benchmark selects the middle filename per test identity, giving each person equal weight.

[CPU results](docs/results/text_search_cpu.json) on 750 Market-1501 crops and 196 generated descriptions
gave **19.4% mAP**, **24.7% precision@10** and **70.4% hit@10**. The mean share of relevant images was 5.3%.
A single attribute yielded a hit in the first ten for 96.4% of queries. Combining top and bottom colors
with a carried item reduced that to 49.0%. These figures measure retrieval against identity-level labels.
They do not measure performance on noisy MOT17 tracks or the full gallery.

## M5 — Local demo

After generating the YOLO11n 1280 and MobileNetV3 caches in Usage, run these commands from the project root.
The first run needs access to the CLIP ViT-B/16 weights on Hugging Face or a populated local cache.

```bash
python scripts/build_index.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python scripts/search_app.py --benchmark
python scripts/search_app.py
```

Open [the local app](http://127.0.0.1:8080). Try **a person in a red jacket**, choose a sequence,
and narrow the time range in seconds from the start of that sequence. Zones divide the frame into
left, middle and right thirds by box center. Each result shows the first matching time and a representative thumbnail
from the middle of the track. If you ran the M4 evaluation for CLIP B/16, switch **Text model** to **CLIP + M4 adapter** to
compare the learned ranking on the same index. The app applies the adapter to all pooled vectors at startup.
CLIP B/16 remains the default because the adapter was trained on Market-1501 and its benefit on MOT17 is unmeasured.
**Find similar** ranks other tracks by MobileNetV3 appearance while preserving
the filters. **Clear** restores the gallery. Scores show cosine similarity.

The builder replays M3 tracking, requires half a second of usable observations in total, and averages
normalized CLIP embeddings from three observations per track. The ignored file `outputs/search.npz` contains
the vectors, thumbnails and observed intervals. The server listens only on loopback. It searches the
indexed MOT17 sequences and does not ingest live streams.

On an Intel Core i3-6006U with **404 tracks** across seven sequences, 30 warm searches per mode gave
the following timings. The timer covers encoding, ranking, filtering and result construction, excluding
startup, offline indexing, HTTP transfer and browser rendering.

| Query | Median | p95 |
|---|---:|---:|
| Text, “a person wearing a red jacket” | 37.47 ms | 38.98 ms |
| Same text with the M4 adapter | 38.76 ms | 41.35 ms |
| Find similar, index entry 0 | 0.50 ms | 0.67 ms |

## Responsible use

Person re-identification is surveillance technology. This project uses public research datasets recorded for that
purpose (MOT17: CC BY-NC-SA 3.0; Market-1501: research use) and stores no face or identity data beyond them. It is a
portfolio project, not a product. Deploying such a system on real people needs a legal basis, retention limits and
human review of every match.

## Usage

```bash
pip install -r requirements.txt
python scripts/fetch_mot17.py                       # 7 MOT17 training sequences, verified against the official zip
python scripts/detect.py --model yolo11n.pt --imgsz 1280   # cached person detections
python scripts/benchmark_cpu.py                      # clean CPU timing of each detector
python scripts/eval_tracking.py                      # M1 -> docs/results/tracking_m1.md
python scripts/crosscheck_motmetrics.py              # metric code vs py-motmetrics
# M2: train on Kaggle with notebooks/kaggle_reid.ipynb, put runs/ here, then
python scripts/eval_reid.py rescore --data data/market/Market-1501-v15.09.15
python scripts/eval_reid.py cpu-speed && python scripts/eval_reid.py report     # -> docs/results/reid_m2.md
# M3
python scripts/embed_dets.py --source yolo11n_1280   # cached embedding of every box
python scripts/eval_reid_tracking.py                 # -> docs/results/reid_tracking_m3.md
pytest -q
```

## License

MIT for the code. Datasets keep their own licences.
