import torch
import torch.nn.functional as F


def batch_hard_triplet(feat, pids, margin=0.3):
    """For each anchor: its farthest positive and nearest negative in the batch (Hermans et al., 2017).
    feat: (B, D) un-normalised features (as in BoT), Euclidean distance."""
    d = torch.cdist(feat, feat)
    same = pids[:, None] == pids[None, :]
    hardest_pos = (d * same).max(1).values
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def smoothed_ce(logits, target, eps=0.1):
    """Cross-entropy with label smoothing: the true class gets 1 - eps + eps/C, others eps/C."""
    return F.cross_entropy(logits, target, label_smoothing=eps)
