"""验证四个演进算子架构契约、零偏 LoRA 初始化、复合损失梯度与配对历史缓冲池。"""

from __future__ import annotations

import unittest
import torch
import torch.nn as nn

from face_sketch.losses import (
    AdversarialLoss,
    GradientStructureLoss,
    ImageReplayBuffer,
    MultiScaleFeatureLoss,
    discriminator_feature_matching_loss,
)
from face_sketch.models import (
    ConditionalPatchGAN,
    GatedUNetGenerator,
    LatentFusionSchedule,
    LoRALinear,
    ResFCNGenerator,
    inject_lora_into_linear_layers,
)


class ModelsAndLossesTest(unittest.TestCase):
    def test_res_fcn_and_gated_unet_ablation_switch(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        fcn = ResFCNGenerator(base_channels=16, num_downs=2, num_blocks=2)
        out_fcn = fcn(x)
        self.assertEqual(tuple(out_fcn.shape), (2, 1, 64, 64))

        unet_plain = GatedUNetGenerator(base_channels=16, num_downs=3, use_attention_gate=False)
        out_plain, feats_plain, gates_plain = unet_plain.forward_with_intermediates(x)
        self.assertEqual(tuple(out_plain.shape), (2, 1, 64, 64))
        self.assertEqual(len(gates_plain), 0)
        self.assertEqual(len(feats_plain), 4)

        unet_gated = GatedUNetGenerator(base_channels=16, num_downs=3, use_attention_gate=True)
        out_gated, feats_gated, gates_gated = unet_gated.forward_with_intermediates(x)
        self.assertEqual(tuple(out_gated.shape), (2, 1, 64, 64))
        self.assertEqual(len(gates_gated), 3)
        self.assertEqual(len(feats_gated), 4)
        for g in gates_gated:
            self.assertTrue(bool((g >= 0.0).all() and (g <= 1.0).all()))

    def test_patchgan_70x70_receptive_field_and_30x30_grid(self) -> None:
        self.assertEqual(ConditionalPatchGAN.compute_receptive_field(n_layers=3), 70)
        disc = ConditionalPatchGAN(ndf=16, n_layers=3, use_spectral_norm=True)
        photo = torch.randn(2, 3, 256, 256)
        sketch = torch.randn(2, 1, 256, 256)
        res = disc(photo, sketch)
        self.assertEqual(tuple(res.logits.shape), (2, 1, 30, 30))
        self.assertEqual(len(res.features), 4)

    def test_feature_gradient_and_adversarial_losses_backprop(self) -> None:
        x = torch.randn(2, 3, 64, 64)
        y = torch.randn(2, 1, 64, 64).clamp(-1.0, 1.0)

        gen = GatedUNetGenerator(base_channels=16, num_downs=2, use_attention_gate=True)
        frozen_feat_unet = GatedUNetGenerator(base_channels=8, num_downs=2, use_attention_gate=False).eval()
        for p in frozen_feat_unet.parameters():
            p.requires_grad_(False)
        disc = ConditionalPatchGAN(ndf=16, n_layers=2, use_spectral_norm=True)

        pred = gen(x)
        feat_loss_fn = MultiScaleFeatureLoss(frozen_feat_unet.extract_multiscale_features)
        grad_loss_fn = GradientStructureLoss()

        d_real = disc(x, y)
        d_fake = disc(x, pred)
        fm_loss = discriminator_feature_matching_loss(d_real.features, d_fake.features)

        for mode in ("lsgan", "bce", "hinge"):
            adv = AdversarialLoss(mode)
            d_loss = adv.discriminator_loss(d_real.logits, d_fake.logits.detach())
            g_loss = adv.generator_loss(d_fake.logits) + feat_loss_fn(pred, y) + grad_loss_fn(pred, y) + fm_loss
            self.assertTrue(bool(torch.isfinite(d_loss)))
            self.assertTrue(bool(torch.isfinite(g_loss)))

        g_total = AdversarialLoss("lsgan").generator_loss(d_fake.logits) + feat_loss_fn(pred, y) + fm_loss
        g_total.backward()
        has_grad = any(p.grad is not None and bool(torch.any(p.grad != 0)) for p in gen.parameters())
        self.assertTrue(has_grad)

    def test_paired_replay_buffer_never_mismatches_photo_and_sketch(self) -> None:
        buf = ImageReplayBuffer(max_size=4, seed=42)
        for step in range(10):
            val = float(step + 1)
            photos = torch.full((2, 3, 8, 8), val)
            sketches = torch.full((2, 1, 8, 8), -val)
            q_photos, q_sketches = buf.query(photos, sketches)
            # 无论是否从历史缓冲池替换，配对条件照片与假素描的数值符号必须严格互为相反数
            self.assertTrue(torch.allclose(q_photos[:, 0:1], -q_sketches))

    def test_lora_zero_shift_init_and_latent_fusion_schedule(self) -> None:
        linear = nn.Linear(32, 48)
        x = torch.randn(3, 32)
        expected = linear(x).detach()

        lora = LoRALinear(linear, rank=4, alpha=8.0)
        # B=0 零偏初始化必须保证第 0 步输出与原冻结层逐元素完全相等
        self.assertTrue(torch.allclose(lora(x), expected, atol=1e-6))
        self.assertLess(lora.compression_ratio(), 0.25)

        container = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
        container_dict = nn.ModuleDict({"attn_q": nn.Linear(16, 16), "other": container})
        count = inject_lora_into_linear_layers(container_dict, target_suffixes=("attn_q",), rank=4, alpha=4.0)
        self.assertEqual(count, 1)

        sched = LatentFusionSchedule(num_train_timesteps=1000)
        self.assertGreater(sched.snr(sched.start_timestep(0.25)), sched.snr(sched.start_timestep(0.65)))


if __name__ == "__main__":
    unittest.main()
