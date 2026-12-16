"""只用本地 SD 1.5 文生图，合成水彩与彩漫参考稿；不读取 CUHK 照片。"""

import json
from pathlib import Path

from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
import torch

from face_sketch.config import load_experiment_config
from face_sketch.diffusion import PORTRAIT_SIZE, REVISION, load_pipeline
from face_sketch.media import COLOR_MEDIA, image_digest, reference_dir


SUBJECTS = (
    "a young adult woman with long black hair", "a young adult man with short dark hair",
    "an East Asian woman with a bob haircut", "a smiling middle aged man with wavy hair",
    "a middle aged woman with curly hair", "an East Asian man with short black hair",
    "a young adult woman wearing glasses", "a young adult man with messy brown hair",
    "a young adult woman with bangs", "a smiling man with short hair and glasses",
    "a woman with dark skin and braided hair", "a young adult man with curly hair",
    "a smiling East Asian woman with dark hair", "a middle aged man with a beard",
    "a woman with short auburn hair", "a young adult man with straight dark hair",
)
TEMPLATES = {
    "watercolor": (
        "delicate watercolor portrait painting of {}, translucent pigments, loose wet on wet washes, "
        "pale blue shadows and warm peach skin, white paper, lost edges, paint splashes",
        "expressive watercolor painting of {}, transparent washes of turquoise and coral, "
        "loose brushstrokes, watercolor splatters on textured white paper",
    ),
    "comic": (
        "vintage pop art comic book illustration of {}, bold black ink outlines, graphic cel shading, "
        "flat saturated colors, halftone printing, vibrant yellow and red background",
        "color comic book cover art of {}, thick black ink contours, crisp flat colors, "
        "dramatic cel shadows, vivid cyan and golden yellow, screen printed halftone dots",
    ),
}
NEGATIVE = ("photo, photograph, grayscale, text, letters, signature, logo, watermark, "
            "duplicate, crowd, full body, frame, collage, deformed face")


@torch.inference_mode()
def main() -> None:
    cfg = load_experiment_config(Path("configs/default.toml"))
    root = reference_dir(cfg)
    root.mkdir(parents=True, exist_ok=False)
    pipe = StableDiffusionPipeline.from_pipe(load_pipeline(cfg.diffusion))
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    w, h = PORTRAIT_SIZE
    steps, guidance = 24, 8.0
    for style in COLOR_MEDIA:
        folder = root / style
        folder.mkdir()
        entries = []
        for i, template in enumerate(TEMPLATES[style]):
            for j in range(0, len(SUBJECTS), 4):
                prompts = [template.format(s) + ", head and shoulders, front view, detailed face"
                           for s in SUBJECTS[j:j + 4]]
                seeds = [7810 + i * len(SUBJECTS) + j + k for k in range(len(prompts))]
                result = pipe(prompt=prompts, negative_prompt=[NEGATIVE] * len(prompts),
                              generator=[torch.Generator(device="cuda").manual_seed(seed) for seed in seeds],
                              height=h, width=w, num_inference_steps=steps, guidance_scale=guidance)
                for k, (seed, prompt) in enumerate(zip(seeds, prompts, strict=True)):
                    entry = {"seed": seed, "prompt": prompt}
                    if result.nsfw_content_detected[k]:
                        entry["filtered"] = True
                    else:
                        path = folder / f"{seed}.png"
                        result.images[k].save(path)
                        entry["sha256"] = image_digest(path)
                    entries.append(entry)
                print(style, len(entries), "attempted", flush=True)
        manifest = {"revision": REVISION, "style": style, "source": "sd15-text-to-image",
                    "scheduler": type(pipe.scheduler).__name__, "size": [w, h], "steps": steps,
                    "guidance_scale": guidance, "negative_prompt": NEGATIVE, "images": entries}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
