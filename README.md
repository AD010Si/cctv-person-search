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
| M2 Re-ID model on Market-1501 | ⏳ training code ready, runs on Kaggle |
| M3 Re-ID inside the tracker | planned |
| M4 Natural-language search over tracks | planned |
| M5 Search app, CPU latency, demo | planned |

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
pytest -q
```

## License

MIT for the code. Datasets keep their own licences.
