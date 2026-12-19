"""同一监督检查点、批次和更新数，比较继续监督、加对抗、再加判别器特征匹配。"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import CuhkPairs
from face_sketch.experiment import load_generator, load_split, validate
from scripts.train import Trainer


def run(init: Path, out: Path, epochs: int) -> None:
    if epochs < 1:
        raise ValueError("至少训练一轮")
    cfg = load_experiment_config(Path("configs/default.toml"))
    split, digest = load_split(cfg)
    init_sha = sha256(init.read_bytes()).hexdigest()
    device = torch.device("cuda")
    t = cfg.train
    out.mkdir(parents=True, exist_ok=False)
    reference = None
    for name, route, fm in (("supervised", "unet", 0), ("adv", "gan", 0), ("adv_fm", "gan", cfg.gan.lambda_fm)):
        torch.manual_seed(t.seed)
        # 重新创建数据集，重置其内部裁剪与翻转随机数，而不只重置打乱顺序。
        train = CuhkPairs(cfg, split.train, augment=True)
        batches = DataLoader(train, batch_size=t.batch_size, shuffle=True,
                             generator=torch.Generator().manual_seed(t.seed))
        val = DataLoader(CuhkPairs(cfg, split.val, augment=False), batch_size=t.batch_size)
        model = Trainer(replace(cfg, gan=replace(cfg.gan, lambda_fm=fm)), route, device)
        model.net.load_state_dict(load_generator(init, cfg, digest, "unet").state_dict())
        history = []
        stream = sha256()
        start = perf_counter()
        for epoch in range(1, epochs+1):
            scale = min(1., (epochs+1-epoch)/(epochs+1-epochs//2))
            model.optim.param_groups[0]["lr"] = t.lr_g*scale
            if model.disc is not None:
                model.optim_d.param_groups[0]["lr"] = t.lr_d*scale
            model.net.train()
            totals: dict[str, float] = {}
            for x, y in batches:
                stream.update(x.numpy().tobytes())
                stream.update(y.numpy().tobytes())
                for k, v in model.step(x, y).items():
                    totals[k] = totals.get(k, 0.) + v*len(x)/len(train)
            metrics = validate(model.net, val, device)
            history.append(dict(epoch=epoch, losses=totals, val=metrics, seconds=perf_counter()-start))
            log = dict(name=name, seed=t.seed, route=route, lambda_fm=fm, init=init_sha, split=digest,
                       batch_sha=stream.hexdigest(), steps=epoch*len(batches), history=history)
            (out/f"{name}.json").write_text(json.dumps(log, indent=2, allow_nan=False), "utf-8")
            if epoch in (1, epochs//2, epochs):
                print(name, epoch, metrics, flush=True)
        if reference is not None and reference != stream.hexdigest():
            raise ValueError("三组的实际输入张量不一致，不作配对比较")
        reference = stream.hexdigest()
        # 仅保留固定末轮生成器供重载；不覆盖首轮实验按 SSIM 选择的模型。
        torch.save(dict(epoch=epochs, route=route, size=cfg.data.image_size, norm_type=cfg.model.norm_type,
                        split_sha256=digest, generator=model.net.state_dict()), out/f"{name}.pt")
        del model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--init", type=Path, required=True, help="监督 U-Net 的 best.pt")
    cli.add_argument("--out", type=Path, required=True, help="新的对照输出目录")
    cli.add_argument("--epochs", type=int, default=24)
    run(**vars(cli.parse_args()))
