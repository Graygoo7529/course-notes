"""The two published files use dense zero-based train IDs and unit implicit feedback."""

from pathlib import Path

import numpy as np
import torch

from src.lightgcn import adjacency


def read_pairs(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if rows.shape[1] != 3 or not np.all(rows[:, 2] == 1) or rows.min() < 0:
        raise ValueError(f"expected nonnegative IDs and feedback=1: {path}")
    return rows[:, :2].copy()


class Dataset:
    def __init__(self, path: Path, device: str):
        self.path, self.device = path, device
        self.train = read_pairs(path / "train.txt")
        users, items = self.train.max(axis=0) + 1
        self.shape = (int(users), int(items))
        self.mask = np.zeros(self.shape, dtype=bool)
        self.mask[tuple(self.train.T)] = True
        if self.mask.sum() != len(self.train) or not (self.mask.any(0).all() and self.mask.any(1).all()):
            raise ValueError("expected unique pairs and contiguous train IDs")
        if (self.mask.sum(1) > self.shape[1] - 20).any():
            raise ValueError("need at least 20 unseen candidates per user")
        self.graph = adjacency(self.train, self.shape, device)
        self.seen = torch.as_tensor(self.mask, device=device)
        self.stats = {"users": self.shape[0], "items": self.shape[1], "train": len(self.train)}
        self.valid = self.targets("valid")

    def targets(self, split: str) -> torch.Tensor:
        rows = read_pairs(self.path / f"{split}.txt")
        warm = rows[(rows < self.shape).all(axis=1)]
        mask = np.zeros(self.shape, dtype=bool)
        mask[tuple(warm.T)] = True
        if not len(warm) or mask.sum() != len(warm) or (self.mask & mask).any():
            raise ValueError(f"empty, duplicate or train-overlapping targets in {split}")
        result = torch.as_tensor(mask, device=self.device)
        if split == "test" and (result & self.valid).any():
            raise ValueError("validation and test targets overlap")
        self.stats.update({
            f"{split}_rows": len(rows), f"{split}_warm": len(warm),
            f"{split}_users": int(mask.any(1).sum()),
        })
        return result

    def epoch(self, rng: np.random.Generator) -> torch.Tensor:
        # Rejection sampling from the item catalog is uniform over unseen items.
        users, items = self.train[rng.permutation(len(self.train))].T
        neg = rng.integers(self.shape[1], size=len(users))
        while (bad := self.mask[users, neg]).any():
            neg[bad] = rng.integers(self.shape[1], size=int(bad.sum()))
        batch = np.stack((users, items + self.shape[0], neg + self.shape[0]), axis=1)
        return torch.as_tensor(batch, device=self.device)
