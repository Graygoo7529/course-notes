"""按人物身份 ID 与子数据集分层（Stratified Subject-Disjoint）构建零泄漏划分清单。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class SubjectPair:
    subject_id: str
    subset: str
    photo_relpath: str
    sketch_relpath: str


@dataclass(frozen=True)
class SplitManifest:
    dataset_name: str
    seed: int
    train: tuple[SubjectPair, ...]
    val: tuple[SubjectPair, ...]
    test: tuple[SubjectPair, ...]

    def save_json(self, path: Path) -> None:
        verify_no_leakage(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_name": self.dataset_name,
            "seed": self.seed,
            "counts": {
                "train": len(self.train),
                "val": len(self.val),
                "test": len(self.test),
                "total": len(self.train) + len(self.val) + len(self.test),
            },
            "train": [asdict(item) for item in self.train],
            "val": [asdict(item) for item in self.val],
            "test": [asdict(item) for item in self.test],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> SplitManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        manifest = cls(
            dataset_name=str(raw["dataset_name"]),
            seed=int(raw["seed"]),
            train=tuple(SubjectPair(**item) for item in raw["train"]),
            val=tuple(SubjectPair(**item) for item in raw["val"]),
            test=tuple(SubjectPair(**item) for item in raw["test"]),
        )
        verify_no_leakage(manifest)
        return manifest


def verify_no_leakage(manifest: SplitManifest) -> None:
    """校验人物身份与图像路径在 train / val / test 之间严格两两不相交。"""
    if not manifest.train or not manifest.val or not manifest.test:
        raise ValueError("train / val / test 任一划分均不能为空")

    train_ids = {p.subject_id for p in manifest.train}
    val_ids = {p.subject_id for p in manifest.val}
    test_ids = {p.subject_id for p in manifest.test}

    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise ValueError("检测到跨数据集划分的人物身份泄漏 (Subject ID Overlap)")

    all_photos = [p.photo_relpath for p in (*manifest.train, *manifest.val, *manifest.test)]
    all_sketches = [p.sketch_relpath for p in (*manifest.train, *manifest.val, *manifest.test)]
    if len(set(all_photos)) != len(all_photos) or len(set(all_sketches)) != len(all_sketches):
        raise ValueError("检测到重复引用的照片或素描文件路径")


def build_subject_splits(
    pairs: list[SubjectPair],
    dataset_name: str = "cufs",
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 2026,
) -> SplitManifest:
    """按 subset 分层、以 subject_id 为不可切分原子单位生成确定性划分。"""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("划分比例之和必须为 1.0")

    by_subset_subject: dict[str, dict[str, list[SubjectPair]]] = defaultdict(lambda: defaultdict(list))
    for item in pairs:
        by_subset_subject[item.subset][item.subject_id].append(item)

    rng = np.random.default_rng(seed)
    train_list: list[SubjectPair] = []
    val_list: list[SubjectPair] = []
    test_list: list[SubjectPair] = []

    for subset in sorted(by_subset_subject):
        subject_map = by_subset_subject[subset]
        subject_ids = sorted(subject_map)
        n_subjects = len(subject_ids)
        if n_subjects < 3:
            raise ValueError(f"子集 {subset} 的独立人物数 ({n_subjects}) 少于 3，无法划分三集合")

        perm = rng.permutation(n_subjects)
        shuffled_ids = [subject_ids[int(i)] for i in perm]

        n_val = max(1, round(n_subjects * val_ratio))
        n_test = max(1, round(n_subjects * test_ratio))
        n_train = n_subjects - n_val - n_test
        if n_train < 1:
            raise ValueError(f"子集 {subset} 训练人物数不足 1，请检查比例设置")

        for sid in shuffled_ids[:n_train]:
            train_list.extend(subject_map[sid])
        for sid in shuffled_ids[n_train : n_train + n_val]:
            val_list.extend(subject_map[sid])
        for sid in shuffled_ids[n_train + n_val :]:
            test_list.extend(subject_map[sid])

    manifest = SplitManifest(
        dataset_name=dataset_name,
        seed=seed,
        train=tuple(train_list),
        val=tuple(val_list),
        test=tuple(test_list),
    )
    verify_no_leakage(manifest)
    return manifest
