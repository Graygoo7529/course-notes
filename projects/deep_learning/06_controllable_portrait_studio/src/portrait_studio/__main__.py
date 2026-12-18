"""本地人像创作。paint 生成新作，say 只预览局部修改，confirm 才提交。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .assets import Canvas, read_mask, synthetic, validation_frame
from .commands import compile_request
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
    paint = commands.add_parser("paint", help="按中文配方从验证照片独立起稿，需要 media 和 CUDA")
    paint.add_argument("--subject", required=True)
    paint.add_argument("--baseline", type=Path, required=True)
    paint.add_argument("--parser", type=Path, required=True)
    paint.add_argument("text", help="例如：画一张层次水彩，背景偏暖一点，头发画80笔")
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
        if args.command == "paint":
            try:
                from .paint import paint_one
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                parser.error("paint 需要 Windows x64、CUDA 及 uv run --extra media python ...")
            result = paint_one(args.baseline, args.parser, args.subject, args.project, compile_request(args.text, 0))
        elif args.command == "suggest":
            from .language import Context, Query, suggest
            current_finish = "none"
            if args.new:
                query = Query(args.text, Context(True, 0, 480), 0)
            else:
                studio = Studio(args.project)
                status = studio.status()
                if status["current"] != args.base:
                    raise ValueError("计划过时，请基于当前版本重新分析")
                layer = status["versions"][args.base]
                current_finish = layer.get("finish", "none")
                bg = studio.canvas.background
                context = Context(False, layer["count"], status["capacity"],
                                  has_background=bg is not None and bool((bg & ~studio.canvas.lock).any()),
                                  eyes_protected=studio.eyes_protected(),
                                  background_changed=layer.get("background", "reset") != "reset",
                                  width=layer["width_scale"], pressure=layer["pressure_scale"])
                query = Query(args.text, context, args.base)
            result = suggest(query, online=args.online, current_finish=current_finish)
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
                case "confirm":
                    result = {"confirmed": studio.confirm(args.id)}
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
