"""E7：从画面与冻结中文向量预测侧发覆盖率和无向切线，不修改作品。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _block(channels: int, width: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, width, 3, stride, 1, bias=False), nn.GroupNorm(4, width), nn.SiLU(),
        nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.GroupNorm(4, width), nn.SiLU(),
    )


class FiLM(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.affine = nn.Linear(512, 2*width)

    def forward(self, x: Tensor, text: Tensor) -> Tensor:
        scale, shift = self.affine(text).chunk(2, dim=1)
        return x*(1+scale[..., None, None]) + shift[..., None, None]


class StructureNet(nn.Module):
    """[B,9,H,W] + [B,512] → [B,3,H,W]。三个尺度注入相同句子的条件。"""
    def __init__(self):
        super().__init__()
        self.first = _block(9, 12)
        self.down = _block(12, 24, 2)
        self.deep = nn.Sequential(_block(24, 48, 2), _block(48, 48))
        self.up = _block(72, 24)
        self.end = _block(36, 12)
        self.film = nn.ModuleList([FiLM(48), FiLM(24), FiLM(12)])
        self.head = nn.Conv2d(12, 3, 1)

    def forward(self, canvas: Tensor, text: Tensor) -> Tensor:
        x = self.first(canvas)
        y = self.down(x)
        z = self.film[0](self.deep(y), text)
        y = self.up(torch.cat((F.interpolate(z, size=y.shape[-2:], mode="bilinear"), y), dim=1))
        y = self.film[1](y, text)
        x = self.end(torch.cat((F.interpolate(y, size=x.shape[-2:], mode="bilinear"), x), dim=1))
        return self.head(self.film[2](x, text))


def fields(logits: Tensor) -> Tensor:
    """将切线乘覆盖率，使判别器看不到未着墨区域里任意的方向值。"""
    coverage = logits[:, :1].sigmoid()
    return torch.cat((coverage, coverage*logits[:, 1:].tanh()), dim=1)


def structure_loss(logits: Tensor, target: Tensor) -> Tensor:
    mask = target[:, :1]
    bce = F.binary_cross_entropy_with_logits(logits[:, :1], mask)
    # 监督覆盖区内的双角向量；在边缘使用真覆盖率，不允许降低预测覆盖率逃避方向监督。
    error = logits[:, 1:].tanh()*mask - target[:, 1:]
    return bce + 0.5*error.square().sum()/mask.sum().clamp_min(1)


class PatchCritic(nn.Module):
    """局部最小二乘判别器。可选投影条件使同一张图能与不同文本配对。"""
    def __init__(self, channels: int, *, text: bool = False):
        super().__init__()
        layers = []
        for width in (16, 32, 64):
            layers.extend([nn.Conv2d(channels, width, 4, 2, 1), nn.LeakyReLU(0.2)])
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.score = nn.Conv2d(64, 1, 3, padding=1)
        self.project = nn.Linear(512, 64, bias=False) if text else None

    def forward(self, pair: Tensor, text: Tensor | None = None) -> Tensor:
        x = self.encoder(pair)
        score = self.score(x)
        if self.project is not None:
            if text is None:
                raise ValueError("条件判别器缺少文本向量")
            score = score + (x*self.project(text)[..., None, None]).sum(1, keepdim=True)/8
        return score


def adversarial(critic: PatchCritic, optimizer: torch.optim.Optimizer, source: Tensor,
                real: Tensor, fake: Tensor, text: Tensor | None = None,
                mismatch: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """更新判别器一次；返回冻结判别器后可回传到生成器的损失。"""
    critic.requires_grad_(True)
    truth = torch.cat((source, real), dim=1)
    candidate = torch.cat((source, fake), dim=1)
    negative = critic(candidate.detach(), text).square().mean()
    if mismatch is not None:
        negative = (negative + critic(truth, mismatch).square().mean())/2
    loss_d = ((critic(truth, text)-1).square().mean()+negative)/2
    optimizer.zero_grad(set_to_none=True)
    loss_d.backward()
    optimizer.step()
    critic.requires_grad_(False)
    return (critic(candidate, text)-1).square().mean()/2, loss_d.detach()
