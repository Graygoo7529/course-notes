"""本地人像创作。paint 生成新作，say 只预览局部修改，confirm 才提交。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .application import Workshop, advise, capabilities, preview
from .assets import Canvas, read_mask, synthetic, validation_frame
from .commands import compile_request
from .feedback import feedback
from .planning import Plan
from .studio import Studio


def demo(studio: Studio, *, bold: bool = False) -> dict:
    """固定的人工脚本；每一步均走和独立命令相同的预览和确认流程。"""
    images = [studio.current_image()]
    steps = []
    if bold:
        actions = [("build", 70), ("add", 240), ("width", 1.8), ("pressure", 0.4)]
        labels = ["Base", "70 strokes", "310 strokes", "Width x 1.80", "Ink x 0.40"]
    else:
        actions = [("build", 160), ("add", 20), ("width", 0.65)]
        labels = ["Base", "160 strokes", "+20 strokes", "Width x 0.65"]
    for base, (action, value) in enumerate(actions):
        candidate = studio.preview(Plan(base, action, value))
        studio.confirm(candidate["id"])
        steps.append(candidate)
        images.append(studio.current_image())
    reopened = Studio(studio.root)
    if not np.array_equal(reopened.current_image(), images[-1]):
        raise ValueError("末版重开失败")
    reopened.undo()
    if not np.array_equal(reopened.current_image(), images[-2]):
        raise ValueError("撤销未恢复父版本")
    reopened.checkout(len(actions))
    w, h = studio.canvas.hair.shape[1], studio.canvas.hair.shape[0]
    board = Image.new("RGB", ((w+8)*len(images), h+40), "#f5f4ef")
    draw = ImageDraw.Draw(board)
    for i, (label, pixels) in enumerate(zip(labels, images, strict=True)):
        draw.text((i*(w+8)+8, 6), label, fill="#172a37", font_size=17)
        board.paste(Image.fromarray(pixels), (i*(w+8)+4, 36))
    board.save(studio.root / "comparison.png")
    return {"frame": studio.canvas.source["frame_id"], "capacity": len(studio.bank),
            "steps": steps, "restored": len(actions), "undo_verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m portrait_studio", description=__doc__)
    parser.add_argument("project", type=Path, help="作品目录")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("styles", help="列出画法、可覆盖的起稿选项与颜料，不打开作品")
    design = commands.add_parser("design", help="只提出一份整体设计，不创建或修改作品")
    design.add_argument("--previous", help="上次已核对的规范设计指令；只覆盖本次明确指定的参数")
    provider = design.add_mutually_exclusive_group()
    provider.add_argument("--models", type=Path, help="需要理解氛围时，显式指定本地 Qwen 与 BGE 目录")
    provider.add_argument("--cloud", choices=("openai", "gemini", "deepseek"),
                          help="同意将本句氛围要求与画法目录交给指定付费文字服务；请勿输入私人信息")
    design.add_argument("--decision", choices=("openai", "gemini", "jev"),
                        help="另行同意将氛围原句交给所选决策服务做独立核对，可能计费")
    design.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    design.add_argument("text")
    assess = commands.add_parser("feedback", help="测量已确认画面的背景颜色，并只读试画局部建议")
    assess.add_argument("--base", type=int, required=True)
    for name, help_text in (("paint", "按中文配方生成新作"), ("sketch", "只看媒介起稿，不加载扩散或创建作品")):
        paint = commands.add_parser(name, help=help_text+"，需要 media 和 CUDA")
        source = paint.add_mutually_exclusive_group(required=True)
        source.add_argument("--subject")
        source.add_argument("--photo", type=Path, help="本地单人 JPG、PNG 或 WebP，需要已校验的 YuNet")
        paint.add_argument("--baseline", type=Path, required=True)
        paint.add_argument("--parser", type=Path, required=True)
        if name == "paint":
            paint.add_argument("--protect-structure", action="store_true", help="无眼镜素描的双强度眼周融合，需两次精修")
        paint.add_argument("text", help="例如：暮色水彩，靛蓝配杏黄，颜色淡一点，突出人物")
    for name in ("init", "demo"):
        create = commands.add_parser(name, help="新建作品" if name == "init" else "新建并自动执行三步示例")
        create.add_argument("--baseline", type=Path, help="显式指定 05 根目录；默认独立合成样例")
        create.add_argument("--hair", type=Path, help="起稿前手工修正的 0/255 发区 PNG")
        create.add_argument("--lock", type=Path, help="额外保护区 PNG，白色为保护")
        create.add_argument("--seed", type=int, default=2026)
        if name == "demo":
            create.add_argument("--bold", action="store_true", help="强对照：稀排、密排、粗墨、浅墨")
    edit = commands.add_parser("preview", help="预览发丝操作，保存 preview.png 与 diff.png")
    edit.add_argument("--base", type=int, required=True)
    edit.add_argument("action", choices=("build", "add", "width", "pressure", "reshape"))
    edit.add_argument("value", type=float, help="笔数，或相对当前版本的倍率")
    edit.add_argument("--target", default="hair.overlay", help="仅 hair.overlay 支持精确改笔")
    text = commands.add_parser("say", help="受限中文预览，确认前仅修改候选")
    text.add_argument("--base", type=int, required=True)
    text.add_argument("text", help="例如：头发再加20笔，别变粗")
    guide = commands.add_parser("guide", help="试画并解释可见变化；拒绝时仅推荐实测可行的替代方案")
    guide.add_argument("--base", type=int, required=True)
    guide.add_argument("text")
    commands.add_parser("capabilities", help="只读检查当前图层和可试的中文气泡")
    proposal = commands.add_parser("suggest", help="只读：建议规范说法，不修改工程或生成预览")
    mode = proposal.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", type=int, help="当前确认版本")
    mode.add_argument("--new", action="store_true", help="只分析新作要求，不打开工程")
    proposal.add_argument("--online", action="store_true",
                          help="规则不懂时允许将本句与抽象图层状态发送到 OpenAI，可能计费")
    proposal.add_argument("text")
    for name in ("confirm", "cancel"):
        commands.add_parser(name).add_argument("id", help="预览返回的候选 ID")
    commands.add_parser("undo")
    commands.add_parser("checkout").add_argument("revision", type=int)
    commands.add_parser("status")
    args = parser.parse_args()
    try:
        if args.command == "styles":
            result = Workshop.styles()
        elif args.command == "design":
            try:
                result = Workshop.propose(args.text, previous=args.previous, models=args.models, device=args.device,
                                          cloud=args.cloud, decision=args.decision)
            except ModuleNotFoundError as exc:
                if exc.name not in ("torch", "transformers"):
                    raise
                parser.error("本地氛围规划需要 uv run --locked --extra media python ...")
        elif args.command in ("paint", "sketch"):
            if args.project.exists():
                raise FileExistsError("请使用新的输出目录")
            try:
                from .paint import validate_new
                validate_new(compile_request(args.text, 0))
                app = Workshop(args.project.parent, baseline=args.baseline, parser=args.parser)
                frame = app.prepare(photo=args.photo, subject=args.subject)
                if args.command == "sketch":
                    result, draft = app.sketch(frame, args.text)
                    args.project.mkdir(parents=True, exist_ok=False)
                    draft.save(args.project/"initial.png")
                    result["image"] = "initial.png"
                else:
                    result = app.create(args.project.name, frame, args.text, protect_structure=args.protect_structure)
            except ModuleNotFoundError as exc:
                if exc.name not in ("torch", "cv2", "diffusers"):
                    raise
                parser.error("起稿需要 Windows x64、CUDA 及 uv run --extra media python ...")
        elif args.command == "suggest":
            result = advise(None if args.new else Studio(args.project), 0 if args.new else args.base,
                            args.text, online=args.online)
        elif args.command in ("init", "demo"):
            c = validation_frame(args.baseline) if args.baseline else synthetic()
            hair = read_mask(args.hair) if args.hair else c.hair
            lock = c.lock.copy()
            if args.lock:
                extra = read_mask(args.lock)
                if extra.shape != lock.shape:
                    raise ValueError("额外保护区尺寸不符")
                lock |= extra
            minimum = 1
            if args.command == "demo":
                minimum = 310 if args.bold else 180
            studio = Studio.create(args.project, Canvas(c.base, hair, lock, c.source), args.seed,
                                   min_strokes=minimum)
            result = demo(studio, bold=args.bold) if args.command == "demo" else studio.status()
        else:
            studio = Studio(args.project)
            match args.command:
                case "preview":
                    result = studio.preview(Plan(args.base, args.action, args.value, args.target))
                case "say":
                    result = studio.preview_text(args.text, args.base)
                case "guide":
                    result = preview(studio, args.base, args.text)
                case "capabilities":
                    result = capabilities(studio)
                case "feedback":
                    result = feedback(studio, args.base)
                case "confirm":
                    result = {"confirmed": studio.confirm(args.id), "current": studio.status()["current"]}
                case "cancel":
                    studio.cancel(args.id)
                    result = {"cancelled": args.id}
                case "undo":
                    result = {"current": studio.undo()}
                case "checkout":
                    result = {"current": studio.checkout(args.revision)}
                case _:
                    result = studio.status()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
