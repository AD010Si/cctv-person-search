# M1: person detection + tracking on MOT17

7 training sequences (5,316 frames), COCO-pretrained detectors (never trained on MOT17). Tracker settings chosen on the **first half** of every sequence (max IDF1), reported on the **second half**. MOTChallenge preprocessing: boxes on distractors (static people, people on vehicles, reflections) are not false positives; only visible-flagged pedestrians count. Boxes under 100 px² are dropped.

| detector | tracker | settings (from first half) | MOTA | IDF1 | IDSW | FP | FN | recall | precision | detector ms/frame |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| public_frcnn | sort | det_thresh=0.6, iou_thresh=0.2, max_age=30 | 46.9% | 57.0% | 191 | 444 | 28064 | 48.1% | 98.3% | – |
| public_frcnn | bytetrack | track_thresh=0.6, new_track_thresh=0.7, match_thresh=0.8, buffer_s=2.0 | 47.5% | 58.1% | 201 | 612 | 27585 | 49.0% | 97.7% | – |
| yolo11n_1280 | sort | det_thresh=0.4, iou_thresh=0.3, max_age=30 | 42.6% | 55.8% | 199 | 2932 | 27867 | 48.4% | 89.9% | 345 |
| yolo11n_1280 | bytetrack | track_thresh=0.4, new_track_thresh=0.5, match_thresh=0.9, buffer_s=1.0 | 44.6% | 57.7% | 154 | 3878 | 25924 | 52.0% | 87.9% | 345 |
| yolo11n_640 | sort | det_thresh=0.4, iou_thresh=0.2, max_age=30 | 29.5% | 43.2% | 104 | 1411 | 36577 | 32.3% | 92.5% | 112 |
| yolo11n_640 | bytetrack | track_thresh=0.4, new_track_thresh=0.5, match_thresh=0.9, buffer_s=2.0 | 31.2% | 44.4% | 81 | 1702 | 35371 | 34.5% | 91.6% | 112 |
| yolo11s_640 | sort | det_thresh=0.4, iou_thresh=0.3, max_age=30 | 32.5% | 46.0% | 124 | 1647 | 34691 | 35.8% | 92.2% | 264 |
| yolo11s_640 | bytetrack | track_thresh=0.4, new_track_thresh=0.5, match_thresh=0.9, buffer_s=2.0 | 34.5% | 49.1% | 88 | 2128 | 33208 | 38.6% | 90.7% | 264 |

Per sequence, second half, public_frcnn + ByteTrack:

| sequence | camera | MOTA | IDF1 | IDSW | GT people |
|---|---|---:|---:|---:|---:|
| MOT17-02 | static | 30.6% | 40.8% | 20 | 53 |
| MOT17-04 | static | 48.9% | 63.2% | 12 | 69 |
| MOT17-05 | moving | 51.9% | 58.0% | 15 | 71 |
| MOT17-09 | static | 51.6% | 59.5% | 7 | 22 |
| MOT17-10 | moving | 53.6% | 54.6% | 82 | 36 |
| MOT17-11 | moving | 56.1% | 61.1% | 28 | 44 |
| MOT17-13 | moving | 56.9% | 67.7% | 37 | 44 |

Tracker cost (ByteTrack, pure NumPy): 3.41 ms per frame.
