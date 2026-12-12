"""多尺度 U-Net 结构特征损失与判别器中间层特征匹配损失 (Feature Matching Loss)。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFeatureLoss(nn.Module):
    """基于冻结 U-Net（如人脸语义解析 U-Net 或结构 U-Net）的多尺度特征空间 L1 损失。

    相比通用物体分类 VGG，对称 U-Net 的编码—解码特征同时保留面部拓扑语义与像素级轮廓坐标，
    并允许 1~2 像素的手绘弹性微偏移而避免像素级双倍重罚。
    """

    def __init__(
        self,
        extractor: Callable[[torch.Tensor], Sequence[torch.Tensor]],
        layer_weights: Sequence[float] | None = None,
        expect_rgb_input: bool = True,
    ) -> None:
        super().__init__()
        self.extractor = extractor
        self.layer_weights = tuple(layer_weights) if layer_weights is not None else None
        self.expect_rgb_input = expect_rgb_input

    def _adapt_input(self, sketch: torch.Tensor) -> torch.Tensor:
        if self.expect_rgb_input and sketch.shape[1] == 1:
            return sketch.expand(-1, 3, -1, -1)
        return sketch

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feats = self.extractor(self._adapt_input(pred))
        with torch.no_grad():
            target_feats = [f.detach() for f in self.extractor(self._adapt_input(target))]

        if len(pred_feats) != len(target_feats) or not pred_feats:
            raise ValueError("特征提取器返回的多尺度特征层数为空或不匹配")

        weights = self.layer_weights if self.layer_weights is not None else tuple(1.0 for _ in pred_feats)
        if len(weights) != len(pred_feats):
            raise ValueError("layer_weights 长度必须与提取的特征层数一致")

        total = pred.new_zeros(())
        for w, fp, ft in zip(weights, pred_feats, target_feats, strict=True):
            total = total + float(w) * F.l1_loss(fp, ft)
        return total


def discriminator_feature_matching_loss(
    real_features: Sequence[torch.Tensor],
    fake_features: Sequence[torch.Tensor],
) -> torch.Tensor:
    """提取条件判别器中间各层的激活差异，为生成器提供贴合当前素描集分布的平滑梯度。"""
    if len(real_features) != len(fake_features) or not real_features:
        raise ValueError("判别器真假中间特征层数为空或不一致")
    total = fake_features[0].new_zeros(())
    for fr, ff in zip(real_features, fake_features, strict=True):
        total = total + F.l1_loss(ff, fr.detach())
    return total / float(len(real_features))
