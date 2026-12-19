"""校验两套感知权重并完成前向检查。只在显式 --download 时下载。"""

import argparse
from pathlib import Path

import torch

from face_sketch.evaluation.perceptual import Perceptual, fid, prepare


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    root = Path("checkpoints/metrics")
    torch.set_num_threads(4)
    prepare(root, download=args.download)
    model = Perceptual(root, "cpu")
    samples = torch.rand(2, 1, 256, 204, generator=torch.Generator().manual_seed(42))
    fv = model.features(samples)
    same = fid(fv, fv)
    if (model.distance(samples, samples).max() > 1e-6 or model.distance(samples, samples.flip(0)).min() <= 0
            or same is None or abs(same) > 1e-7):
        raise RuntimeError("感知指标自检失败")
    print("Verified LPIPS-Alex v0.1 and FID pool3", fv.shape)
