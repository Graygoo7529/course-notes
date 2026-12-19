"""E7：同一批人物、模板和初始化，比较无文本、FiLM、条件对抗和错配负例。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from portrait_studio.assets import SPLIT_HASH
from portrait_studio.hairstyle import HairIntent, parse_hair
from portrait_studio.stroke_io import verify
from portrait_studio.structure import PatchCritic, StructureNet, adversarial, fields, structure_loss
from portrait_studio.validation import PAIRS_HASH, TRAIN_HASH
if __package__:
    from .structure_text import GROUPS, HELD, MODELS, SEEN, STUDY
else:
    from structure_text import GROUPS, HELD, MODELS, SEEN, STUDY


def controls_for(goal: HairIntent) -> tuple[float, float, float]:
    return float(goal.length == "下巴"), goal.wave_pct/100, float(goal.below_ears)


def goals() -> list[tuple[float, float, float]]:
    return [controls_for(parse_hair(text)) for text in STUDY.values()]


def fit_readout(x: Tensor, y: Tensor, *, dual: bool = False) -> dict[str, Tensor]:
    center, offset = x.mean(0), y.mean(0)
    x = x-center
    weights = torch.linalg.solve(x@x.T+0.01*torch.eye(len(x), device=x.device), y-offset)
    if dual:  # 保持原始 FiLM 实验的乘法顺序；独立导出的读出层不需保存训练句向量。
        return dict(center=center, offset=offset, weights=weights, basis=x.T)
    return dict(center=center, offset=offset, weights=x.T@weights)


def readout(params: dict[str, Tensor], vectors: Tensor) -> Tensor:
    centered = vectors-params["center"]
    if "basis" in params:
        centered = centered@params["basis"]
    return (centered@params["weights"]+params["offset"]).clamp(0, 1)


def expand_controls(values: Tensor) -> Tensor:
    """三个因子均映射至 [-1, 1]，轮流填入 FiLM 的 512 个通道。"""
    return (2*values-1)[..., torch.arange(512, device=values.device) % 3]


def factors(vectors: dict[str, Tensor]) -> dict[str, Tensor]:
    """只用训练六类标签拟合岭回归。模型推理用连续值，不在测评原句上运行解析器。"""
    x = vectors["train"][:, SEEN].flatten(0, 1)
    y = x.new_tensor(goals())[SEEN].repeat(len(vectors["train"]), 1)
    params = fit_readout(x, y, dual=True)
    return {k: expand_controls(readout(params, v)) for k, v in vectors.items()}


def load_maps(data: Path, device: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    manifest = json.loads((data/"data.json").read_bytes())
    if (manifest["split"] != SPLIT_HASH or manifest["classes"] != list(STUDY)
            or manifest["train"]["source"] != TRAIN_HASH or manifest["val"]["source"] != PAIRS_HASH
            or set(manifest["train"]["subjects"]) & set(manifest["val"]["subjects"])):
        raise ValueError("人物划分或目标类别与协议不符")
    arrays = []
    for key in ("train", "val"):
        path = data/f"{key}.npz"
        verify(path, manifest[key]["sha256"])
        with np.load(path) as z:
            arrays.extend(torch.tensor(z[k], device=device) for k in ("inputs", "targets"))
    return arrays[0], arrays[1], arrays[2], arrays[3]


def load_text(text: Path, encoder: str, device: str, *, factorized: bool = False,
              custom: np.ndarray | None = None) -> dict[str, Tensor]:
    prompts = json.loads((text/"text.json").read_bytes())
    if (prompts["prompts"] != GROUPS or prompts["classes"] != list(STUDY) or prompts["held"] != HELD
            or prompts["models"][encoder]["source"] != list(MODELS[encoder])):
        raise ValueError("编码器或文本与协议不符")
    path = text/f"{encoder}.npz"
    verify(path, prompts["models"][encoder]["sha256"])
    with np.load(path) as z:
        vectors = {k: torch.tensor(z[k], device=device) for k in GROUPS}
    if custom is not None:
        vectors["custom"] = torch.tensor(custom, device=device)
    if factorized:
        vectors = factors(vectors)
    else:
        center = vectors["train"][:, SEEN].mean((0, 1))
        vectors = {k: torch.nn.functional.normalize(v-center, dim=-1)*512**0.5 for k, v in vectors.items()}
    return vectors


def batches(seed: int, steps: int, people: int, templates: int) -> np.ndarray:
    """每步同一人 × 同一句式的全部已见结构，错配在这一行内循环，不混人物。"""
    rng = np.random.default_rng(seed)
    return np.column_stack((rng.integers(people, size=steps), rng.integers(templates, size=steps),
                            rng.integers(1, len(SEEN), size=steps)))


@torch.no_grad()
def predict(model: StructureNet, canvas: Tensor, text: Tensor) -> Tensor:
    """所有人物 × 同一行文本，分人推理，避免根据批内其他候选作决定。"""
    return torch.stack([fields(model(c.expand(len(text), -1, -1, -1), text)) for c in canvas])


def metrics(pred: Tensor, truth: Tensor) -> dict[str, Tensor]:
    """按人、按句计算覆盖率 IoU、真发区向量误差，以及最近的教师方案。"""
    a, b = pred[:, :, 0] >= 0.5, truth[:, :, 0] >= 0.5
    iou = (a & b).sum((-1, -2))/(a | b).sum((-1, -2)).clamp_min(1)
    reliable = (truth[:, :, 1:].norm(dim=2) >= 0.75) & (pred[:, :, 0] >= 0.5)
    cos = torch.nn.functional.cosine_similarity(truth[:, :, 1:], pred[:, :, 1:], dim=2)
    error = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))/2
    count = reliable.sum((-1, -2))
    angle = (error*reliable).sum((-1, -2))/count.clamp_min(1)
    angle = angle.masked_fill(count == 0, torch.nan)
    # 方向误差只在可靠交集上统计，另报覆盖，避免漏选得利。
    coverage = reliable.sum((-1, -2))/(truth[:, :, 1:].norm(dim=2) >= 0.75).sum((-1, -2)).clamp_min(1)
    nearest = torch.cdist(pred.flatten(2), truth.flatten(2)).argmin(-1)
    match = nearest == torch.arange(len(STUDY), device=truth.device)
    return {"iou": iou, "angle": angle, "coverage": coverage, "match": match.float(), "nearest": nearest}


@torch.no_grad()
def evaluate(model: StructureNet, x: Tensor, truth: Tensor, text: dict[str, Tensor], path: Path) -> dict:
    held = list(STUDY).index(HELD)
    scores = {}
    groups = {"canonical": text["train"][:1], "fresh": text["fresh"], "negation": text["negation"],
              "swapped": text["train"][:1].clone(), "zero": torch.zeros_like(text["train"][:1])}
    groups["swapped"][:, SEEN] = groups["canonical"][:, SEEN].roll(1, dims=1)
    saved = {}
    for name, prompts in groups.items():
        rows = []
        for index, row in enumerate(prompts):
            pred = predict(model, x, row)
            if index == 0 and name in ("canonical", "fresh", "negation"):
                saved[name] = pred.cpu().numpy().astype(np.float16)
            rows.append(metrics(pred, truth))
        summary = {}
        for key in rows[0]:
            v = torch.stack([r[key] for r in rows])
            saved[f"{name}_{key}"] = v.cpu().numpy()
            if key != "nearest":
                for prefix, values in (("", v[:, :, SEEN]), ("held_", v[:, :, held])):
                    valid = torch.isfinite(values)
                    summary[prefix+key] = values[valid].mean().item() if valid.any() else None
                    if key == "angle":
                        summary[prefix+"no_direction"] = int((~valid).sum())
        scores[name] = summary
    np.savez_compressed(path, **saved)
    return scores


def fit(mode: str, seed: int, order: np.ndarray, train: Tensor, target: Tensor,
        val: Tensor, truth: Tensor, vectors: dict[str, Tensor], out: Path) -> dict:
    torch.manual_seed(seed)
    device = train.device
    model = StructureNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    critic = PatchCritic(train.shape[1]+3, text=True).to(device)
    d_opt = torch.optim.Adam(critic.parameters(), lr=0.0005, betas=(0.5, 0.99))
    if mode == "G0":
        vectors = {k: torch.zeros_like(v) for k, v in vectors.items()}
    curve = []
    start = perf_counter()
    for step, (person, template, shift) in enumerate(order.tolist(), 1):
        if step == 3*len(order)//4:
            opt.param_groups[0]["lr"] *= 0.25
        canvas = train[person].expand(len(SEEN), -1, -1, -1)
        text = vectors["train"][template, SEEN]
        y = target[person, SEEN]
        logits = model(canvas, text)
        loss = structure_loss(logits, y)
        adv = disc = loss.new_zeros(())
        if mode in ("G2", "G3"):
            wrong = text.roll(shift, 0) if mode == "G3" else None
            adv, disc = adversarial(critic, d_opt, canvas, y, fields(logits), text, wrong)
        opt.zero_grad(set_to_none=True)
        (loss + 0.05*adv).backward()
        opt.step()
        if step % 200 == 0 or step == len(order):
            curve.append(dict(step=step, supervised=loss.item(), adv=adv.item(), disc=disc.item()))
            if not np.isfinite(list(curve[-1].values())).all():
                raise FloatingPointError("损失非有限")
            print(mode, seed, step, round(loss.item(), 5), flush=True)
    seconds = perf_counter()-start
    name = f"{mode}-{seed}"
    path = out/f"{name}.pt"
    torch.save(model.state_dict(), path)
    restored = StructureNet().to(device)
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    sentence = vectors["train"][0]
    torch.testing.assert_close(predict(restored.eval(), val[:1], sentence), predict(model.eval(), val[:1], sentence),
                               atol=0, rtol=0)
    scores = evaluate(restored, val, truth, vectors, out/f"{name}.npz")
    print(name, {k: round(v["match"], 3) for k, v in scores.items()}, flush=True)
    return dict(mode=mode, seed=seed, curve=curve, seconds=seconds, metrics=scores,
                sha256=sha256(path.read_bytes()).hexdigest(), batch_sha256=sha256(order.tobytes()).hexdigest())


def run(data: Path, text: Path, out: Path, encoder: str, steps: int, seeds: list[int], device: str,
        factorized: bool = False) -> None:
    if steps < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("步骤或种子无效")
    train, target, val, truth = load_maps(data, device)
    vectors = load_text(text, encoder, device, factorized=factorized)
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.deterministic = True
    report: dict = dict(encoder=encoder, factorized=factorized, steps=steps, seeds=seeds, held=HELD, classes=list(STUDY),
                        data_sha256=sha256((data/"data.json").read_bytes()).hexdigest(),
                        text_sha256=sha256((text/"text.json").read_bytes()).hexdigest(),
                        torch=str(torch.__version__), parameters=sum(p.numel() for p in StructureNet().parameters()), runs=[])
    for seed in seeds:
        order = batches(seed, steps, len(train), len(vectors["train"]))
        for mode in ("G0", "G1", "G2", "G3"):
            report["runs"].append(fit(mode, seed, order, train, target, val, truth, vectors, out))
            (out/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "text", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--encoder", choices=list(MODELS), default="gte")
    cli.add_argument("--factorized", action="store_true", help="先回归三个连续设计因子，再注入 FiLM")
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
