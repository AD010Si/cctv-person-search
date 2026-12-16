"""Download the 7 MOT17 training sequences (one copy each) and verify them against the official zip.

MOT17 ships every sequence three times (DPM / FRCNN / SDP public detections) with identical images; we take the
FRCNN copy only (~0.9 GB instead of 5.9 GB). The official server (motchallenge.net) delivered ~20 KB/s here, so
the frames come from a Hugging Face mirror as one tar per sequence (trackbench/mot17; thousands of single-file
downloads were throttled). The 21 small text files (gt, det, seqinfo: 2 MB) come from the official zip itself, via
HTTP range requests. Every file is then checked against the CRC32 stored in the official zip's central directory (read from
motchallenge.net with HTTP range requests, a few MB), so the copy is byte-identical to the official one.

    python scripts/fetch_mot17.py            # -> data/MOT17/train/MOT17-XX-FRCNN/{img1,gt,det,seqinfo.ini}
"""
import os
import sys
import tarfile
import zlib

from huggingface_hub import hf_hub_download
from remotezip import RemoteZip

OFFICIAL = "https://motchallenge.net/data/MOT17.zip"
FRAMES = "trackbench/mot17"
SEQS = ["02", "04", "05", "09", "10", "11", "13"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "MOT17")


def crc(path):
    c = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(block, c)
    return c & 0xFFFFFFFF


def main():
    with RemoteZip(OFFICIAL, headers={"User-Agent": "Mozilla/5.0"}) as z:
        for k in SEQS:
            for f in ("seqinfo.ini", "gt/gt.txt", "det/det.txt"):
                dst = os.path.join(OUT, "train", f"MOT17-{k}-FRCNN", f)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as out:
                    out.write(z.read(f"MOT17/train/MOT17-{k}-FRCNN/{f}"))
    for k in SEQS:
        img = os.path.join(OUT, "train", f"MOT17-{k}-FRCNN", "img1")
        if os.path.isdir(img) and len(os.listdir(img)) > 0:
            continue
        tar = hf_hub_download(FRAMES, f"frames/MOT17-{k}.tar", repo_type="dataset")
        os.makedirs(img, exist_ok=True)
        with tarfile.open(tar) as t:
            for m in t.getmembers():
                if m.isfile():
                    with t.extractfile(m) as src, open(os.path.join(img, os.path.basename(m.name)), "wb") as dst:
                        dst.write(src.read())
        os.remove(os.path.realpath(tar))                    # keep only the extracted frames
        print(f"MOT17-{k}: {len(os.listdir(img))} frames", flush=True)
    with RemoteZip(OFFICIAL, headers={"User-Agent": "Mozilla/5.0"}) as z:
        official = {i.filename[len("MOT17/"):]: (i.CRC, i.file_size) for i in z.infolist()
                    if "/train/" in i.filename and "-FRCNN/" in i.filename and not i.filename.endswith("/")}
    bad = [n for n, (c, size) in official.items()
           if not os.path.exists(os.path.join(OUT, n)) or os.path.getsize(os.path.join(OUT, n)) != size
           or crc(os.path.join(OUT, n)) != c]
    print(f"{len(official)} files checked against the official zip, {len(bad)} missing or different")
    for n in bad[:20]:
        print("  ", n)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
