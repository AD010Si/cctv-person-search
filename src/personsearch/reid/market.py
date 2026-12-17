"""Market-1501: 1,501 people seen by 6 cameras, 32,668 detected boxes.

File names: 0002_c1s1_000451_03.jpg = person 0002, camera 1, sequence 1, frame 451, box 3.
Person -1 = junk box (ignored in evaluation), 0000 = distractor (kept in the gallery as a non-match).
A few official test files carry a doubled extension (*.jpg.jpg); they are real images and must be counted, or the
query/gallery sets come out 6/16 short of the standard 3,368/15,913.
Split: 751 people for training (12,936 boxes), 750 others for testing (3,368 queries, 19,732 gallery boxes).
"""
import os
import re
from dataclasses import dataclass

NAME = re.compile(r"^(-?\d+)_c(\d)s(\d)_(\d+)_(\d+)(?:\.jpg)+$")   # 24 test files are named *.jpg.jpg


@dataclass(frozen=True)
class Item:
    path: str
    pid: int
    cam: int


def parse_dir(d):
    out = []
    for f in sorted(os.listdir(d)):
        m = NAME.match(f)
        if m:
            out.append(Item(os.path.join(d, f), int(m.group(1)), int(m.group(2))))
    return out


def load(root):
    """train items (pids relabelled 0..750), query items, gallery items (junk -1 removed)."""
    train = [i for i in parse_dir(os.path.join(root, "bounding_box_train")) if i.pid >= 0]
    relabel = {p: k for k, p in enumerate(sorted({i.pid for i in train}))}
    train = [Item(i.path, relabel[i.pid], i.cam) for i in train]
    query = parse_dir(os.path.join(root, "query"))
    gallery = [i for i in parse_dir(os.path.join(root, "bounding_box_test")) if i.pid >= 0]
    return train, query, gallery
