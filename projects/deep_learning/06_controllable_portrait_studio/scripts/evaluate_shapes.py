"""E6：四张指定验证素描。手画允许范围，比较同一局部重绘有无几何起稿，不写回作品。"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from portrait_studio.drawing import write_region
from portrait_studio.studio import Studio


@dataclass(frozen=True)
class Guide:
    digest: str
    # 原稿两侧鬓角的 x、发顶 y、分缝 x、下巴 y。只用于这四幅底稿。
    left: int
    right: int
    crown: int
    part: int
    chin: int


GUIDES = {
    "m-061-01": Guide("8ed84c9607dc3e458b8727ba6adf0c000ce0c9f34181dff74f94c0cb131c128e", 70, 310, 68, 258, 426),
    "m-046-01": Guide("d670385ca31e77bcbd6745ac29135cab5ee35c573eb11a70f71da49087dd785c", 61, 311, 46, 153, 419),
    "m-090-01": Guide("9c2847131d2cf0f16fe5cd79579865832e9014f2eead2b761a2f402bdbf7e6ca", 54, 319, 40, 205, 420),
    "f-042-01": Guide("5e1e952053b5deb2561ade565443d3511822df5a96f9f52da72ba41a675aa57c", 67, 308, 77, 200, 421),
}
PROMPTS = {
    "length": "pencil sketch portrait of an adult with long flowing dark hair hanging past both ears to the jawline, smooth bob haircut, shaded graphite strands on white paper",
    "wave": "pencil sketch portrait of an adult with dark curly hair, voluminous wavy locks, large curls and rippling waves over the crown, graphite on white paper",
}
SEEDS = (42, 1024)
STRENGTH = 0.62


def construction(studio: Studio, guide: Guide, goal: str) -> tuple[np.ndarray, np.ndarray]:
    """发尾沿脸侧下垂；波浪沿分缝两侧的弧线摆动。引导稿不是扩散结果。"""
    import cv2

    c = studio.canvas
    original = c.base
    allowed = Image.new("1", (384, 480))
    pen = ImageDraw.Draw(allowed)
    top, part = guide.crown, guide.part
    sketch = original.copy()
    rng = np.random.default_rng(2026)
    for sign, temple in [(-1, guide.left), (1, guide.right)]:
        outer = temple + sign*49
        inner = temple - sign*17
        if goal == "length":
            pen.polygon([(outer, 134), (temple, top+5), (inner-sign*41, top+5),
                         (inner-sign*14, 138), (inner, 189), (inner, 260),
                         (inner-sign*8, guide.chin+18), (outer, guide.chin+18),
                         (outer+sign*14, 317)], fill=1)
        else:
            pen.polygon([(part, top-35), (temple, top-1), (outer, 140), (outer, 236),
                         (inner, 224), (inner, 156), (part, top+51)], fill=1)
        # 从外向内铺发束，不让同一条正弦波纹平铺整幅画。
        for i in range(16):
            u = i/15
            t = np.linspace(0, 1, 96)
            if goal == "length":
                end = guide.chin - 14 - 17*u + rng.uniform(-23, 24)
                start = top+17+57*u
                y = start + t*(end-start)
                x = temple + sign*(30-37*u-72*(1-t)**8 + 8*np.sin(4.7*t+u))
                x += sign*(5*np.sin(t*8+4*u) + rng.uniform(-7, 8)*t)
            else:
                a = t*np.pi*0.51
                x = part + (temple-part + sign*(22-36*u))*np.sin(a)
                y = top - 6 + 46*u + (207-top-41*u)*(1-np.cos(a))
                ripple = (9+6*u)*np.sin(5.3*np.pi*t + 3*u + sign)*np.sin(t*np.pi)**0.5
                y += ripple*np.cos(a)
                x += sign*ripple*np.sin(a)
            # 先用宽线交代发束，再补窄而不等长的亮面，末梢不画成齐平的截面。
            tone = int(rng.integers(43, 92))
            for width, shade, offset in [(15, tone, 0), (6, tone+16, -1), (2, tone+45, -3), (1, 39, 3)]:
                shift = offset+1.6*np.sin(t*5+i)
                path = np.column_stack((x+shift if goal == "length" else x,
                                        y if goal == "length" else y+shift))
                points = np.rint(path).astype(np.int32)
                cut = 0 if width > 2 else int(rng.integers(5, 22))
                cv2.polylines(sketch, [points[cut:len(points)-width//2]], False, (shade,)*3, width, cv2.LINE_AA)
    mask = np.array(allowed) & ~c.lock
    mask |= c.hair & ~c.lock & (np.indices(mask.shape)[0] < 215)
    return mask, write_region(original, sketch, mask, c.lock)


def composite(base: np.ndarray, generated: np.ndarray, mask: np.ndarray, lock: np.ndarray) -> np.ndarray:
    import cv2

    writable = mask & ~lock
    alpha = np.minimum(cv2.distanceTransform(writable.astype("uint8"), cv2.DIST_L2, 5)/9, 1)[..., None]
    merged = np.rint((1-alpha)*base+alpha*generated).astype(np.uint8)
    return write_region(base, merged, mask, lock)


def load_inpaint(baseline: Path):
    from diffusers import StableDiffusionInpaintPipeline
    from portrait_studio import media

    pipe = StableDiffusionInpaintPipeline.from_pipe(media.load_pipeline(baseline))
    if pipe.safety_checker is None or pipe.unet.config.in_channels != 4:
        raise ValueError("需要带安全检查的 4 通道 SD 1.5")
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_lora()
    pipe.set_adapters(["fs2k-1"], adapter_weights=[media.WEIGHT])
    return pipe


def inpaint(pipe, initial: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray | None:
    import torch
    from portrait_studio import media

    result = pipe(image=Image.fromarray(initial), mask_image=Image.fromarray(mask).convert("L"),
                  prompt=prompt, negative_prompt=media.NEGATIVE, height=480, width=384,
                  strength=STRENGTH, num_inference_steps=media.STEPS, guidance_scale=media.GUIDANCE,
                  generator=torch.Generator(device=pipe.device).manual_seed(seed))
    if not result.nsfw_content_detected or len(result.nsfw_content_detected) != 1:
        raise ValueError("缺少过滤状态")
    if result.nsfw_content_detected[0]:
        return None
    return np.array(result.images[0])


def run(root: Path, baseline: Path, out: Path) -> None:
    from portrait_studio import media

    out.mkdir(parents=True, exist_ok=False)
    pipe = load_inpaint(baseline)
    rows = []
    for frame, guide in GUIDES.items():
        studio = Studio(root/frame/"pencil")
        c = studio.canvas
        if (sha256((studio.root/"base.png").read_bytes()).hexdigest() != guide.digest
                or c.source["split"] != "val" or c.source["frame_id"] != frame):
            raise ValueError("手工坐标仅适用于登记的 V0")
        for goal, prompt in PROMPTS.items():
            folder = out/frame/goal
            folder.mkdir(parents=True)
            mask, sketch = construction(studio, guide, goal)
            Image.fromarray(mask).save(folder/"mask.png")
            Image.fromarray(sketch).save(folder/"guide.png")
            for seed in SEEDS:
                for method, initial in [("plain", c.base), ("guided", sketch)]:
                    start = perf_counter()
                    result = inpaint(pipe, initial, mask, prompt, seed)
                    row = dict(frame=frame, goal=goal, seed=seed, method=method, seconds=perf_counter()-start,
                               filtered=result is None)
                    if result is not None:
                        image = composite(c.base, result, mask, c.lock)
                        change = (image != c.base).any(2)
                        if change[~mask | c.lock].any():
                            raise ValueError("局部重绘越界")
                        row.update(inside=int(change.sum()), outside=int(change[~mask].sum()),
                                   protected=int(change[c.lock].sum()))
                        Image.fromarray(image).save(folder/f"{method}-{seed}.png")
                    rows.append(row)
            print(frame, goal, [r["filtered"] for r in rows[-4:]], flush=True)
            report = dict(strength=STRENGTH, prompts=PROMPTS, adapter=media.ADAPTERS["fs2k-1"],
                          weight=media.WEIGHT, revision=media.REVISION, negative=media.NEGATIVE,
                          steps=media.STEPS, cfg=media.GUIDANCE, rows=rows)
            (out/"run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.baseline, args.out)
