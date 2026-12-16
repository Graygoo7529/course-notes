"""在 CPU 小网络上检验风格 LoRA 的重载，不需要底座、图像或 GPU。"""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import torch

from face_sketch.diffusion import warm_start


@unittest.skipUnless(all(find_spec(m) for m in ("peft", "diffusers", "safetensors")), "需要 diffusion 依赖")
class WarmStartTest(unittest.TestCase):
    def setUp(self) -> None:
        from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig, get_peft_model_state_dict
        from safetensors.torch import save_file

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.settings = {"style": "fs2k-1", "rank": 2, "revision": "test"}
        run = {**self.settings, "steps": 400, "total_steps": 800, "seed": 2027}
        (self.folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
        (self.folder / "train_keys.txt").write_text("a\nb\n", encoding="utf-8")
        self.net = UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(8,), norm_num_groups=4, attention_head_dim=2, cross_attention_dim=8,
            down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
        )
        self.net.requires_grad_(False)
        self.net.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q"]))
        state = get_peft_model_state_dict(self.net)
        self.expected = {k: torch.full_like(t, 0.25) for k, t in state.items()}
        converted = convert_state_dict_to_diffusers(self.expected)
        self.path = self.folder / "pytorch_lora_weights.safetensors"
        save_file({f"unet.{k}": t for k, t in converted.items()}, str(self.path))

    def test_load_every_projection_and_keep_total_steps(self) -> None:
        from peft import get_peft_model_state_dict

        base = self.net.conv_in.weight.detach().clone()
        parent = warm_start(self.net, self.folder, self.settings, ["a", "b"])
        self.assertEqual(parent["total_steps"], 800)
        self.assertEqual(parent["seed"], 2027)
        torch.testing.assert_close(get_peft_model_state_dict(self.net), self.expected)
        torch.testing.assert_close(self.net.conv_in.weight, base)

    def test_reject_wrong_data_and_damaged_adapter(self) -> None:
        from safetensors.torch import load_file, save_file

        with self.assertRaisesRegex(ValueError, "style"):
            warm_start(self.net, self.folder, {**self.settings, "style": "fs2k-2"}, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "清单"):
            warm_start(self.net, self.folder, self.settings, ["b", "a"])
        state = load_file(str(self.path))
        state = {k: v.clone() for k, v in state.items()}
        next(iter(state.values())).fill_(torch.nan)
        save_file(state, str(self.path))
        with self.assertRaisesRegex(ValueError, "数值"):
            warm_start(self.net, self.folder, self.settings, ["a", "b"])
