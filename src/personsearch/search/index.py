"""Rank tracks and return the first observed interval matching both filters."""
import math

import numpy as np


def rank(records, scores, camera="", zone="", start=0, end=None, exclude=None):
    if not math.isfinite(start) or start < 0 or (end is not None and (not math.isfinite(end) or end < start)):
        raise ValueError("Enter a valid time range in seconds.")
    results = []
    for i in np.argsort(-scores, kind="stable").tolist():
        record = records[i]
        if i == exclude or (camera and camera != record["camera"]):
            continue
        for a, b, z in record["spans"]:
            if (zone and zone != z) or b < start or (end is not None and a > end):
                continue
            results.append(dict(id=i, camera=record["camera"], track=record["track"],
                                score=float(scores[i]), zone=z, time=max(start, a)))
            break
    return results
