"""P x K sampling: every batch holds P people with K images each, so the triplet loss always has positives."""
import random
from collections import defaultdict

from torch.utils.data import Sampler


class PKSampler(Sampler):
    def __init__(self, pids, p=16, k=4, seed=0):
        self.by_pid = defaultdict(list)
        for i, pid in enumerate(pids):
            self.by_pid[pid].append(i)
        self.p, self.k, self.seed, self.epoch = p, k, seed, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        chunks = {}
        for pid, idx in self.by_pid.items():
            idx = list(idx)
            if len(idx) < self.k:                      # few images: sample with replacement
                idx += rng.choices(idx, k=self.k - len(idx))
            rng.shuffle(idx)
            chunks[pid] = [idx[j:j + self.k] for j in range(0, len(idx) - self.k + 1, self.k)]
        avail = [pid for pid in chunks if chunks[pid]]
        while len(avail) >= self.p:
            for pid in rng.sample(avail, self.p):
                yield from chunks[pid].pop()
                if not chunks[pid]:
                    avail.remove(pid)

    def __len__(self):
        n = sum(max(len(v), self.k) // self.k for v in self.by_pid.values())
        return (n // self.p) * self.p * self.k
