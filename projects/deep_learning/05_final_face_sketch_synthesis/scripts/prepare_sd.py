"""按固定公开版本只下载 fp16 safetensors 和运行所需配置，不下载 pickle 权重。"""

from pathlib import Path

from huggingface_hub import snapshot_download

from face_sketch.config import load_experiment_config
from face_sketch.diffusion import REVISION, WEIGHTS, verify_weights


def main() -> None:
    cfg = load_experiment_config(Path("configs/default.toml")).diffusion
    snapshot_download(
        cfg.base_model_id, revision=REVISION, local_dir=cfg.local_model_dir, token=False,
        allow_patterns=["*.json", "*.txt", *WEIGHTS.keys()],
    )
    verify_weights(cfg.local_model_dir)
    print("Verified", cfg.base_model_id, REVISION)


if __name__ == "__main__":
    main()
