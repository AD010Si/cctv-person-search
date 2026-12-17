# M3: re-ID inside the tracker (MOT17, mobilenetv3 trained on Market-1501)

Do Market-1501 embeddings still tell people apart on MOT17 (other cameras, other cities, often tiny and occluded)? Detections matched to ground-truth people (IoU >= 0.7); distance = (1 - cosine) / 2.

| detections | AUC same vs different person | median distance, same person (>= 1 s apart) | median distance, different people | different-people pairs closer than 0.15 |
|---|---:|---:|---:|---:|
| public_frcnn | 0.932 | 0.184 | 0.373 | 0.3% |
| yolo11n_1280 | 0.913 | 0.197 | 0.374 | 0.4% |

Tracking, second half of the 7 sequences, each variant tuned on the first half:

| detector | tracker | MOTA | IDF1 | ID switches | FP | FN | settings (from first half) |
|---|---|---:|---:|---:|---:|---:|---|
| public_frcnn | ByteTrack (M1) | 47.5% | 58.1% | 201 | 612 | 27585 | buffer_s=2.0 |
| public_frcnn | + appearance in matching | 47.5% | 58.4% | 180 | 611 | 27574 | buffer_s=4.0, appearance_thresh=0.2 |
| public_frcnn | + re-attach lost tracks | 47.6% | 58.4% | 177 | 650 | 27495 | buffer_s=4.0, reattach_thresh=0.15, reattach_radius=2.0 |
| public_frcnn | + both | 47.7% | 58.1% | 164 | 649 | 27477 | buffer_s=4.0, appearance_thresh=0.3, reattach_thresh=0.2, reattach_radius=1.0 |
| yolo11n_1280 | ByteTrack (M1) | 44.6% | 57.7% | 154 | 3878 | 25924 | buffer_s=1.0 |
| yolo11n_1280 | + appearance in matching | 44.6% | 58.0% | 148 | 3866 | 25927 | buffer_s=1.0, appearance_thresh=0.2 |
| yolo11n_1280 | + re-attach lost tracks | 44.7% | 58.7% | 118 | 4121 | 25622 | buffer_s=2.0, reattach_thresh=0.25, reattach_radius=1.0 |
| yolo11n_1280 | + both | 44.7% | 58.9% | 113 | 4130 | 25625 | buffer_s=2.0, appearance_thresh=0.2, reattach_thresh=0.25, reattach_radius=1.0 |

ID switches per sequence (second half), ByteTrack → + both:

| sequence | public_frcnn | yolo11n_1280 |
|---|---:|---:|
| MOT17-02 | 20 → 18 | 27 → 12 |
| MOT17-04 | 12 → 11 | 15 → 13 |
| MOT17-05 | 15 → 8 | 43 → 41 |
| MOT17-09 | 7 → 7 | 15 → 10 |
| MOT17-10 | 82 → 66 | 28 → 15 |
| MOT17-11 | 28 → 24 | 17 → 14 |
| MOT17-13 | 37 → 30 | 9 → 8 |

CPU cost of appearance (embedding every box scoring >= 0.4, batched, no flip):

- public_frcnn: 12.1 crops per frame × 16.2 ms = **196 ms per frame** on top of detection; tracker 3.3 → 8.8 ms.
- yolo11n_1280: 12.2 crops per frame × 13.3 ms = **162 ms per frame** on top of detection; tracker 4.2 → 8.0 ms.
