# CCTV Person Search

[![Tests](https://github.com/AD010Si/cctv-person-search/actions/workflows/ci.yml/badge.svg)](https://github.com/AD010Si/cctv-person-search/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](.github/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-18794E)](LICENSE)

Search recorded video with a description like **“a person wearing a red jacket”** or select a track to find people with a similar appearance. The local web app ranks tracks by visual similarity and lets you narrow the results by sequence, time range, and location within the frame.

The system processes footage offline. At search time, it compares a query against stored vectors, so the detector and tracker run only during indexing.

[Try the demo](#run-the-local-demo) · [Explore the architecture](#how-it-works) · [Review benchmarks](#benchmark-results) · [Reproduce the experiments](#reproduce-the-experiments)

## Results at a glance

| Task | Result | Evaluation |
|---|---|---|
| Text search latency | **37.5 ms** median on a laptop CPU | 404 indexed tracks across seven MOT17 sequences |
| Tracking continuity | **27% fewer ID switches**, from 154 to 113 | ByteTrack with appearance matching and track recovery |
| Cross-camera re-identification | **94.6% rank-1** and **86.4% mAP** | ResNet50 on Market-1501 |
| Description retrieval | **173 of 196** queries had a relevant crop in the top 10 | SigLIP with a trained adapter on Market-1501 |

The demo uses **CLIP ViT-B/16** for text search and **MobileNetV3-Large** for appearance search. The ResNet50 and SigLIP numbers come from separate model comparisons.

## How it works

```mermaid
flowchart LR
    A[MOT17 frames] --> B[YOLO11n detections]
    B --> C[ByteTrack + MobileNetV3]
    C --> D[Track index]
    E[CLIP text query] --> F[Cosine ranking]
    G[Selected track] --> F
    D --> F
    F --> H[Filtered results]
```

1. **Detect and track.** YOLO11n detects people. A [NumPy implementation of ByteTrack](src/personsearch/tracking/bytetrack.py) uses Kalman prediction and Hungarian assignment to link boxes across frames. It gives lower-confidence detections a second matching pass.
2. **Recover lost tracks.** Each track keeps a running average of its MobileNetV3 appearance vectors. When a nearby detection resembles a lost track, the tracker can restore its ID and reset its motion estimate.
3. **Build the index.** The [index builder](scripts/build_index.py) keeps tracks with at least half a second of usable observations. It pools CLIP features from three crops per track and stores a thumbnail, an appearance vector, and the intervals spent in each frame zone.
4. **Search and review.** The [search server](scripts/search_app.py) encodes a description or reuses a selected track’s appearance vector. It ranks candidates by cosine similarity and [checks time and zone together](src/personsearch/search/index.py).

### Example search

For **“a person wearing a red jacket”**, the default CLIP model returned these candidates from the local index, with no filters applied.

| Rank | Sequence | Track | First observed | Frame zone | Cosine similarity |
|---:|---|---:|---:|---|---:|
| 1 | MOT17-02 | 1 | 0.00 s | Left | 0.319 |
| 2 | MOT17-05 | 28 | 16.93 s | Right | 0.298 |
| 3 | MOT17-02 | 39 | 9.93 s | Right | 0.298 |

Use **Find similar** on a candidate to switch from text to appearance search while keeping the filters. Each thumbnail represents the middle of a track and may differ from the first matching frame. Scores express relative similarity. A reviewer still needs to inspect each result.

## Benchmark results

Rank-1 measures how often the first result is correct. Mean average precision (mAP) rewards ranking all relevant results highly. IDF1 measures how consistently a tracker assigns the correct identities.

<details>
<summary><strong>Tracking on MOT17</strong></summary>

The evaluation covers seven training sequences and 5,316 frames. Each tracker was tuned on the first half of every sequence and scored on the second half. All rows below use the same YOLO11n detections at 1280 px.

| Tracker | IDF1 ↑ | MOTA ↑ | ID switches ↓ |
|---|---:|---:|---:|
| SORT | 55.8% | 42.6% | 199 |
| ByteTrack | 57.7% | 44.6% | 154 |
| ByteTrack + appearance matching | 58.0% | 44.6% | 148 |
| ByteTrack + lost-track recovery | 58.7% | 44.7% | 118 |
| **ByteTrack + both** | **58.9%** | **44.7%** | **113** |

**Recovering lost tracks made the largest difference.** Recovery alone prevented 36 ID switches compared with the baseline. Adding appearance matching brought the total reduction to 41. IDF1 improved by 1.2 percentage points, with detector recall still near 52%.

[Detector and tracker comparisons](docs/results/tracking_m1.md) · [Appearance ablation study](docs/results/reid_tracking_m3.md) · [Metric cross-check](scripts/crosscheck_motmetrics.py)

</details>

<details>
<summary><strong>Cross-camera retrieval on Market-1501</strong></summary>

Both networks trained for 120 epochs with label-smoothed identity loss, batch-hard triplet loss, and batches of 16 identities × 4 images. Evaluation used 3,368 queries and 15,913 gallery crops, excluding same-camera images of the query identity.

| Model | Rank-1 ↑ | mAP ↑ | CPU time per crop ↓ |
|---|---:|---:|---:|
| ResNet50, ImageNet initialization only | 13.5% | 4.1% | 115.6 ms |
| ResNet50, trained for re-identification | **94.6%** | **86.4%** | 115.6 ms |
| MobileNetV3-Large, trained for re-identification | 92.1% | 79.6% | **13.7 ms** |

The tracker uses **MobileNetV3** because it took about one eighth of the CPU time per crop while giving up 2.5 percentage points of rank-1 accuracy. That saving applies to every detected person in every frame.

[Full re-identification results](docs/results/reid_m2.md) · [Training code](scripts/train_reid.py) · [Loss functions](src/personsearch/reid/losses.py)

</details>

<details>
<summary><strong>Natural-language retrieval on Market-1501</strong></summary>

The benchmark uses 196 generated descriptions, 13,115 labeled gallery crops, and 750 held-out identities. The adapter learns from 18,024 captions for 751 separate training identities. Test descriptions use different sentence templates.

| Text model | Crop mAP ↑ | Proxy-track mAP ↑ | Precision@10 ↑ | Hit@10 ↑ |
|---|---:|---:|---:|---:|
| CLIP B/16 | 16.2% | 20.4% | 32.1% | 70.9% |
| CLIP B/16 + adapter | 20.4% | 23.9% | 36.3% | 66.8% |
| CLIP L/14 | 14.1% | 18.0% | 27.9% | 65.8% |
| CLIP L/14 + adapter | 20.2% | 24.4% | 32.8% | 68.9% |
| SigLIP B/16 | 24.5% | 30.9% | **45.6%** | 85.7% |
| SigLIP B/16 + adapter | **26.8%** | **31.9%** | 43.9% | **88.3%** |

SigLIP with the adapter found at least one relevant crop for more queries. The unmodified SigLIP model returned a higher proportion of relevant crops in the first ten. Descriptions combining upper and lower clothing colors with a carried item remained difficult, with 13.0% crop mAP for the SigLIP adapter.

**Evaluation limits.** Proxy tracks group crops by known identity and camera, creating 3,354 groups without tracking errors. Labels apply to identities, so an item can be hidden in a relevant image. These scores measure retrieval on Market-1501. Search accuracy on automatically tracked MOT17 footage remains unmeasured.

[Results by query type](docs/results/text_search_m4.md) · [Raw metrics](docs/results/text_search_m4.json) · [Query generation](src/personsearch/search/queries.py)

</details>

### Local search latency

Measured on an Intel Core i3-6006U over 30 warm searches per mode. The timer covers encoding, ranking, filtering, and result construction. It excludes index building, startup, HTTP transfer, and rendering.

| Search over 404 tracks | Median | 95th percentile |
|---|---:|---:|
| CLIP B/16 text search | 37.47 ms | 38.98 ms |
| CLIP B/16 + adapter | 38.76 ms | 41.35 ms |
| Find similar | 0.50 ms | 0.67 ms |

Offline processing costs considerably more. YOLO11n alone took 345 ms per frame at 1280 px, with re-identification adding about 162 ms per frame.

## Run the local demo

Use Python 3.12 and a Bash shell. **A fresh clone requires a trained MobileNetV3 checkpoint and the MOT17 data.** The repository excludes model weights, datasets, and generated indexes.

### 1. Install and test

```bash
git clone https://github.com/AD010Si/cctv-person-search.git
cd cctv-person-search
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

### 2. Prepare the index

Run the [re-identification notebook](notebooks/kaggle_reid.ipynb) on Kaggle with two T4 GPUs and internet access. Download `p5_m2_results.zip` to the project root. The demo needs `runs/reid_mobilenetv3/best.pt` from that archive.

```bash
unzip -n p5_m2_results.zip 'runs/*'
python scripts/fetch_mot17.py
python scripts/detect.py --model yolo11n.pt --imgsz 1280
python scripts/embed_dets.py --source yolo11n_1280
python scripts/build_index.py
```

The first run downloads detector and CLIP weights if absent. CPU indexing can take hours. Once `outputs/search.npz` exists, skip directly to the server on subsequent runs.

### 3. Start the server

```bash
python scripts/search_app.py
```

Open [localhost:8080](http://127.0.0.1:8080). Select a sequence, enter a description, and set the time range in seconds from the start of that sequence. The frame zone uses the horizontal center of the detection box. The server listens on loopback and searches prerecorded MOT17 sequences.

## Reproduce the experiments

Run these commands from the project root with the environment active. Expand a section for its inputs and commands.

<details>
<summary><strong>Tracking and appearance matching</strong> · MOT17</summary>

Start with the [demo data and caches](#2-prepare-the-index). The comparison adds two detector configurations and the public Faster R-CNN detections. The timing script expects YOLO weights under `models/`.

```bash
mkdir -p models
(cd models && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); YOLO('yolo11s.pt')")
python scripts/detect.py --model yolo11n.pt --imgsz 640
python scripts/detect.py --model yolo11s.pt --imgsz 640
python scripts/benchmark_cpu.py
python scripts/eval_tracking.py
python scripts/embed_dets.py --source public_frcnn
python scripts/eval_reid_tracking.py
python -m pip install motmetrics
python scripts/crosscheck_motmetrics.py
```

</details>

<details>
<summary><strong>Cross-camera re-identification</strong> · Market-1501</summary>

Extract both checkpoints from the [training notebook](notebooks/kaggle_reid.ipynb) as above. Place the Market-1501 dataset under `data/market/Market-1501-v15.09.15/` with its original directory structure. The [dataset reader](src/personsearch/reid/market.py) handles the 24 filenames with doubled JPEG extensions.

```bash
python scripts/eval_reid.py rescore --data data/market/Market-1501-v15.09.15
python scripts/eval_reid.py clip --data data/market/Market-1501-v15.09.15
python scripts/eval_reid.py cpu-speed
python scripts/eval_reid.py report
```

</details>

<details>
<summary><strong>Text retrieval and optional demo adapter</strong> · Market-1501</summary>

Run the [feature extraction notebook](notebooks/kaggle_clip_features.ipynb) on Kaggle with two T4 GPUs and internet access. Download `p5_m4_features.zip` to the project root. For a saved notebook version, the Kaggle CLI also supports `uvx --with six kaggle kernels output OWNER/SLUG --file-pattern 'p5_m4_features[.]zip$'`.

```bash
unzip -n p5_m4_features.zip
mkdir -p data/market/attributes
curl -fL https://raw.githubusercontent.com/vana77/Market-1501_Attribute/master/market_attribute.mat \
  -o data/market/attributes/market_attribute.mat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python scripts/eval_text_search.py --models \
  openai__clip-vit-base-patch16 openai__clip-vit-large-patch14 google__siglip-base-patch16-224
```

The evaluation saves weights beside each model’s features in `outputs/clip/`. Restart the app to enable **CLIP + M4 adapter**. The SigLIP run emitted a configuration warning about special token IDs outside its vocabulary. All exported features were finite and nonzero.

For a smaller CPU check using local Market-1501 images and attributes, run `python scripts/eval_text_cpu.py`. The [CPU subset results](docs/results/text_search_cpu.json) use one crop per test identity.

</details>

<details>
<summary><strong>Search latency</strong> · Local CPU</summary>

With the [index](#2-prepare-the-index) ready, run the benchmark on an otherwise idle machine.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python scripts/search_app.py --benchmark
```

The benchmark uses “a person wearing a red jacket” for text search and index entry 0 for appearance search. It includes the adapter when its weights are available.

</details>

## Responsible use and license

This research demo uses MOT17 and Market-1501. Appearance similarity alone cannot establish identity. Keep the index and thumbnails private, review matches manually, and use only footage you have permission to process.

The source code is available under the [MIT License](LICENSE). Datasets and pretrained weights retain their respective terms.
