"""E3：从灰度块预测可编辑短线。仅学习实验需要 PyTorch。"""

import math
from typing import Literal

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("StrokeNet 需要 PyTorch，请使用 uv run --extra stroke python ...") from exc

from .stroke_data import CELL, GRID, OPACITY, SIDE


def training_modes(response: bool) -> tuple[str, ...]:
    modes = ("base", "double", "edit")
    return (*modes, "response") if response else modes


def _origins() -> Tensor:
    grid = torch.arange(GRID, dtype=torch.float32) * CELL
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    return torch.stack((x, y), -1).unsqueeze(2)


class StrokeNet(nn.Module):
    """[B,64,64] → [B,8,8,2,7]，每槽 (中心 x,y, cos2θ,sin2θ, 长度, 宽度, 存在概率)。"""

    def __init__(self) -> None:
        super().__init__()
        layers = []
        channels = 2
        for out in (16, 32, 64):
            layers.extend([
                nn.Conv2d(channels, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.SiLU(),
                nn.Conv2d(out, out, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(out), nn.SiLU(),
            ])
            channels = out
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Conv2d(64, 2*7, 1)
        with torch.no_grad():
            assert self.head.bias is not None
            self.head.bias[6::7] = -3  # 初始大部分格为空
        self.register_buffer("origin", _origins())

    def forward(self, gray: Tensor, mask: Tensor | None = None) -> Tensor:
        valid = torch.ones_like(gray) if mask is None else mask.to(gray)
        features = self.encoder(torch.stack(((1-gray)*valid, valid), dim=1))
        raw = self.head(features).permute(0, 2, 3, 1).reshape(-1, GRID, GRID, 2, 7)
        xy = self.origin + CELL*raw[..., :2].sigmoid()
        cs = raw[..., 2:4]
        # 近零向量没有可辨方向，先退回水平，避免 atan2(0, 0) 的梯度。
        default = torch.stack((torch.ones_like(cs[..., 0]), torch.zeros_like(cs[..., 0])), -1)
        direction = F.normalize(torch.where(cs.square().sum(-1, keepdim=True) < 1e-8, default, cs), dim=-1)
        length = 5 + 11*raw[..., 4:5].sigmoid()
        width = 1 + 4*raw[..., 5:6].sigmoid()
        return torch.cat((xy, direction, length, width, raw[..., 6:].sigmoid()), -1)


def raster(slots: Tensor, factor: float = 1.0, *, opacity: Tensor | None = None) -> Tensor:
    """可微软选择；与 drawing.render 同样按像素中心、线段圆端和半高全宽计算。"""
    x, y, c, s, length, width, p = slots.reshape(len(slots), -1, 7, 1, 1).unbind(2)
    axis = torch.arange(SIDE, device=slots.device, dtype=slots.dtype) + 0.5
    dx, dy = axis - x, axis[:, None] - y
    # 合成标签的空槽全为零，不能用零宽度参与除法。
    theta = torch.atan2(s, torch.where((s == 0) & (c == 0), 1.0, c)) * 0.5
    u, v = theta.cos(), theta.sin()
    # 投影落在线段外时，还要计入沿切向超出端点的距离。
    beyond = ((dx*u + dy*v).abs() - length/2).relu()
    d2 = (dx*v - dy*u).square() + beyond.square()
    alpha = OPACITY if opacity is None else opacity.reshape_as(p)
    ink = alpha*p*torch.exp(d2 * (-4*math.log(2) / (width.clamp_min(1e-6)*factor).square()))
    return torch.log1p(-ink).sum(dim=1).exp()


def slot_loss(pred: Tensor, target: Tensor) -> Tensor:
    """每格两种一一匹配取较小代价。空槽只监督存在性，不把零坐标当真值。"""
    def cost(truth: Tensor) -> Tensor:
        present = truth[..., 6]
        position = ((pred[..., :2] - truth[..., :2])/4).square().sum(-1)
        angle = 1 - (pred[..., 2:4]*truth[..., 2:4]).sum(-1)
        size = ((pred[..., 4]-truth[..., 4])/5).square() + ((pred[..., 5]-truth[..., 5])/2).square()
        bce = F.binary_cross_entropy(pred[..., 6], present, reduction="none")
        return (present*(position + angle + size) + 0.25*bce).sum(-1)

    best = torch.minimum(cost(target), cost(target.flip(-2)))
    return best.sum() / target[..., 6].sum().clamp_min(1)


def objective(pred: Tensor, truth: Tensor, original: Tensor,
              *, factor: float = 1.0, edited: Tensor | None = None, response: bool = False) -> Tensor:
    """附加监督分别比较成图误差 e_k 或变化量误差 e_k-e_1。两次渲染都保留梯度。"""
    if response and edited is None:
        raise ValueError("变化量监督需要成对的编辑真值")
    error = raster(pred) - original
    gradient = (error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()) / 2
    image = error.abs().mean() + 0.5*gradient
    if edited is not None:
        edit_error = raster(pred, factor) - edited
        image = image + (edit_error-error if response else edit_error).abs().mean()
    return slot_loss(pred, truth) + 10*image


def refine(slots: Tensor, gray: Tensor, steps: int = 240) -> Tensor:
    """逐图拟合，仅看原图。固定槽和启用状态，只更新几何；在任何改宽操作之前运行。"""
    return fit_layer(slots, gray, steps)[0]


TONE_GRID = 4
InkMode = Literal["fixed", "learn", "soft", "budget"]


def tone_controls(gray: Tensor, *, mean: bool = False) -> Tensor:
    """黑笔只能压暗。每块亮端比均值更可能接近未落笔时的纸色。"""
    size = SIDE // TONE_GRID
    tiles = gray.unfold(1, size, size).unfold(2, size, size).flatten(-2)
    return tiles.mean(-1) if mean else tiles.quantile(0.90, dim=-1)


def expand_tone(controls: Tensor) -> Tensor:
    return F.interpolate(controls[:, None], size=SIDE, mode="bilinear", align_corners=False)[:, 0]


def normalize_ink(gray: Tensor, controls: Tensor) -> Tensor:
    """仅给旧网络看近似白底、标准墨量的图；后续拟合仍对照原图。"""
    darkness = (1 - gray/expand_tone(controls).clamp_min(0.1)).clamp(0, 1)
    contrast = darkness.flatten(1).quantile(0.95, dim=1).clamp(0.25, OPACITY)
    return 1 - (darkness*(OPACITY/contrast[:, None, None])).clamp(0, 1)


def _keep_budget(geometry: Tensor, opacity: Tensor, count: Tensor) -> Tensor:
    """按高斯短线的墨量积分排序，每块保留给定笔数。未扣重叠和裁边。"""
    length, width = geometry[..., 3], geometry[..., 4]
    spread = math.sqrt(math.pi/(4*math.log(2)))*width
    mass = opacity*spread*(length + spread)
    order = mass.flatten(1).argsort(dim=1, descending=True, stable=True)
    rank = order.argsort(dim=1)
    return (rank < count[:, None]).reshape_as(opacity).to(opacity)


@torch.enable_grad()
def fit_layer(slots: Tensor, gray: Tensor, steps: int = 240, *, base: Tensor | None = None,
              learn_base: bool = False, ink: InkMode = "fixed") -> tuple[Tensor, Tensor, Tensor]:
    """返回硬选笔层、全尺寸底色和每槽不透明度。可学习底色只有 4×4 个自由度。"""
    grid_shape = (len(gray), TONE_GRID, TONE_GRID)
    if base is not None and base.shape not in (gray.shape, grid_shape):
        raise ValueError("底色需与原图对齐或每块提供 4×4 个控制值")
    if learn_base and (base is None or base.shape != grid_shape):
        raise ValueError("可学习底层需要每块 4×4 个初值，不能逐像素拟合")
    if ink not in ("fixed", "learn", "soft", "budget"):
        raise ValueError("未知墨量模式")
    if steps < 1 or (ink == "budget" and steps < 2):
        raise ValueError("拟合步数不足")
    active = (slots[..., 6] >= 0.5).to(slots)
    count = active.flatten(1).sum(1)
    tone = torch.ones_like(gray) if base is None else base.detach().clone()
    opacity = torch.full_like(active, OPACITY)
    if ink in ("soft", "budget"):
        # 初始墨量与训练的软渲染一致；不同时拟合概率和不透明度。
        active = torch.ones_like(active)
        opacity = OPACITY*slots[..., 6].detach()
    trainable = []
    if learn_base:
        trainable.append(tone.requires_grad_())
    if ink != "fixed":
        trainable.append(opacity.requires_grad_())

    def paper() -> Tensor:
        if tone.shape == gray.shape:
            return tone
        return expand_tone(tone)

    theta = 0.5*torch.atan2(slots[..., 3], slots[..., 2])
    initial = torch.cat((slots[..., :2], theta[..., None], slots[..., 4:6]), -1)
    geometry = nn.Parameter(initial.detach().clone())
    origin = _origins().to(slots)

    def decoded() -> Tensor:
        x, y, angle, length, width = geometry.unbind(-1)
        return torch.stack((x, y, (2*angle).cos(), (2*angle).sin(), length, width, active), -1)

    optimizer = torch.optim.Adam([geometry], lr=0.08)
    if trainable:
        optimizer.add_param_group({"params": trainable, "lr": 0.02})
    for step in range(steps):
        if ink == "budget" and step == steps//2:
            with torch.no_grad():
                active = _keep_budget(geometry, opacity, count)
                opacity.clamp_(min=0.05)
        if step == 3*steps//4:
            for group in optimizer.param_groups:
                group["lr"] *= 0.25
        prediction = paper() * raster(decoded(), opacity=opacity)
        loss = (prediction - gray.detach()).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            geometry[..., :2].clamp_(origin, origin + CELL - 1e-5)
            geometry[..., 3].clamp_(5, 16)
            geometry[..., 4].clamp_(1, 5)
            if learn_base:
                tone.clamp_(0, 1)
            if ink != "fixed":
                constrained = ink == "learn" or (ink == "budget" and step >= steps//2)
                opacity.clamp_(0.05 if constrained else 0, 0.95)
    if ink == "soft":
        active = (opacity.detach() >= 0.05).to(slots)
    return decoded().detach(), paper().detach(), opacity.detach()
