"""单写者的离线作品包。底图、裁剪区与笔库只建一次；版本只改变图层参数和指针。"""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from .assets import Canvas, read_mask
from .commands import Request, compile_request
from .drawing import Stroke, backdrop, hair_candidates, render, write_region
from .finish import design, paint_finish
from .hairstyle import Landmarks
from .planning import Layer, Plan, Refusal, apply


def _save_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


class Studio:
    """本地串行命令；同一工程不支持多进程并发写。每次修改前重新读取已确认的指针。"""

    @classmethod
    def create(cls, root: Path, canvas: Canvas, seed: int = 2026, *, min_strokes: int = 1,
               bank: tuple[Stroke, ...] | None = None) -> "Studio":
        if root.exists():
            raise FileExistsError(f"请使用新目录：{root}")
        # 预测笔谱本身是作品资产。重开与改宽不能靠种子重新猜一组笔。
        generated = bank is None
        if bank is None:
            bank = hair_candidates(canvas.base, canvas.hair & ~canvas.lock, seed)
        elif (len({s.id for s in bank}) != len(bank) or any(
                not s.id or len(s.points) < 2 or not np.isfinite(s.points).all()
                or not np.isfinite(s.width) or s.width <= 0 or not 0 < s.opacity <= 1 for s in bank)):
            raise ValueError("笔谱编号、路径、线宽或不透明度无效")
        if not bank and min_strokes:
            raise ValueError("选区中没有可靠走向，未生成候选")
        if len(bank) < min_strokes:
            raise ValueError(f"选区仅有 {len(bank)} 个候选，示例需要 {min_strokes} 个；请改用 init 手动指定笔数")
        root.mkdir(parents=True)
        for name, image in (("base.png", canvas.base), ("hair.png", canvas.hair), ("lock.png", canvas.lock)):
            Image.fromarray(image).save(root / name)
        _save_json(root / "bank.json", {"seed": seed if generated else None, "strokes": [asdict(s) for s in bank]})
        files = ["base.png", "hair.png", "lock.png", "bank.json"]
        if canvas.background is not None:
            Image.fromarray(canvas.background).save(root / "background.png")
            files.append("background.png")
        if canvas.paper_candidate is not None:
            Image.fromarray(canvas.paper_candidate).save(root / "paper-candidate.png")
            files.append("paper-candidate.png")
        first = {"parent": None, "layer": asdict(Layer()), "pixels": sha256(canvas.base.tobytes()).hexdigest()}
        _save_json(root / "project.json", {
            "format": 2 if canvas.background is not None else 1,
            "source": canvas.source, "assets": {f: _digest(root / f) for f in files},
            "current": 0, "versions": [first], "pending": None,
        })
        return cls(root)

    def __init__(self, root: Path):
        self.root = root
        self.index = root / "project.json"
        state = self._state()
        files = ["base.png", "hair.png", "lock.png", "bank.json"]
        if state["format"] == 2:
            files.append("background.png")
        if "paper-candidate.png" in state["assets"]:
            files.append("paper-candidate.png")
        for name in files:
            if state["assets"][name] != _digest(root / name):
                raise ValueError(f"作品资产校验失败：{name}")
        with Image.open(root / "base.png") as image:
            bg = read_mask(root / "background.png") if state["format"] == 2 else None
            extra = read_mask(root / "paper-candidate.png") if "paper-candidate.png" in files else None
            self.canvas = Canvas(np.array(image), read_mask(root / "hair.png"),
                                 read_mask(root / "lock.png"), state["source"], bg, extra)
        self.highlight = {"watercolor": (0.25, 0.62, 0.70), "comic": (1.0, 0.72, 0.20)}.get(
            self.canvas.source.get("medium"))
        bank = json.loads((root / "bank.json").read_text(encoding="utf-8"))
        self.bank = tuple(Stroke(s["id"], tuple((x, y) for x, y in s["points"]), s["width"], s["opacity"])
                          for s in bank["strokes"])

    def _state(self) -> dict:
        state = json.loads(self.index.read_text(encoding="utf-8"))
        if state["format"] not in (1, 2):
            raise ValueError("无法打开该版本的作品包")
        return state

    def status(self) -> dict:
        state = self._state()
        current = state["current"]
        return {"frame": self.canvas.source["frame_id"], "capacity": len(self.bank),
                "current": current, "image": f"v{current}.png" if current else "base.png",
                "pending": state["pending"],
                "versions": [{"revision": i, "parent": v["parent"], **v["layer"]}
                             for i, v in enumerate(state["versions"])]}

    def _paper(self, reviewed: bool) -> np.ndarray:
        c = self.canvas
        if c.background is None or (reviewed and c.paper_candidate is None):
            raise Refusal("missing_region", "没有可核对的背景选区")
        mask = c.background & ~c.lock
        if reviewed and c.paper_candidate is not None:
            mask |= c.paper_candidate
        return mask

    def paper_review(self, base: int) -> tuple[str, Image.Image]:
        """绿色为当前允许区，橙色只作提议。凭据绑定此版像素、选区与用途。"""
        state = self._state()
        if type(base) is not int or base != state["current"]:
            raise Refusal("stale_revision", "作品版本已改变，请重新核对范围")
        if state["versions"][base]["layer"].get("background", "reset") != "reset":
            raise Refusal("existing_background", "先恢复底稿背景，再核对补充范围")
        mask = self._paper(True)
        extra = self.canvas.paper_candidate
        assert extra is not None
        pixels = self._restore(state["versions"][base])
        overlay = pixels.copy()
        for region, color in ((mask & ~extra, [40, 210, 155]), (extra, [254, 148, 34])):
            overlay[region] = 0.30*pixels[region] + 0.70*np.array(color)
        digest = sha256(f"quiet:{self.root.name}:{base}:".encode())
        for data in (pixels, mask, extra):
            digest.update(data.tobytes())
        return digest.hexdigest(), Image.fromarray(overlay)

    def _render(self, layer: Layer, *, require_visible: bool = False) -> np.ndarray:
        c = self.canvas
        base = c.base
        if layer.finish != "none":
            recipe = design(layer.finish, layer.strength, c.source.get("medium", "pencil"))
            sidehair = Landmarks(**c.source["sidehair"]) if "sidehair" in c.source else None
            base = paint_finish(base, c.hair & ~c.lock, recipe, sidehair=sidehair)
        if layer.background != "reset":
            reviewed = layer.background == "quiet_reviewed"
            base = backdrop(base, self._paper(reviewed), "quiet" if reviewed else layer.background)
        return render(base, layer.active(self.bank), writable=c.hair & ~c.lock,
                      require_visible=require_visible, highlight=self.highlight)

    def _restore(self, version: dict) -> np.ndarray:
        pixels = self._render(Layer(**version["layer"]))
        if sha256(pixels.tobytes()).hexdigest() != version["pixels"]:
            raise ValueError("图层重渲染与保存记录不一致")
        return pixels

    def current_image(self) -> np.ndarray:
        state = self._state()
        return self._restore(state["versions"][state["current"]])

    def eyes_protected(self) -> bool:
        source = self.canvas.source.get("region_source")
        if source == "learned-sidehair":
            source = self.canvas.source.get("lock_source")
        known = ("manual", "photo-mix-intersection-v1", "photo-mix-background-v2", "redraw-parser", "redraw-guide")
        return source in known and bool(self.canvas.lock.any())

    def preview_text(self, text: str, base: int) -> dict:
        return self.preview_request(compile_request(text, base))

    def preview(self, plan: Plan) -> dict:
        return self.preview_request(Request(None, (plan,), False))

    def preview_request(self, request: Request, *, review_id: str | None = None) -> dict:
        """一个请求产生一个候选；逐项检查成功后才写入，防止混合明暗操作互相抵消。"""
        state = self._state()
        if review_id is not None:
            if (request.operations != (Plan(state["current"], "quiet", 1, "background"),)
                    or not request.protect_eyes or self.paper_review(state["current"])[0] != review_id):
                raise Refusal("stale_region", "请重新核对范围，仅可用于本次背景减纹理")
        pending, after, change = self._evaluate(request, state, reviewed=review_id is not None)
        pending["id"] = uuid4().hex
        Image.fromarray(after).save(self.root / "preview.png")
        Image.fromarray(change).save(self.root / "diff.png")
        state["pending"] = pending
        _save_json(self.index, state)
        return pending

    def inspect_request(self, request: Request) -> dict:
        """完整试画但不分配候选 ID，不替换作品中待确认的预览。"""
        return self.trial(request)[0]

    def trial(self, request: Request) -> tuple[dict, np.ndarray]:
        """把同一次检查得到的像素交给本地评审，不从共享的 preview.png 猜测。"""
        record, pixels, _ = self._evaluate(request, self._state())
        return record, pixels

    def _evaluate(self, request: Request, state: dict, *, reviewed: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
        if request.style:
            raise Refusal("new_artwork", "整体画风需用 paint 从原照片另建作品，不覆盖当前版本")
        if not request.operations:
            raise ValueError("没有局部操作")
        if request.protect_eyes and not self.eyes_protected():
            raise Refusal("missing_region", "没有可核对的眉眼保护区，请先确认选区")
        old = state["versions"][state["current"]]
        before = self._restore(old)
        after = before
        layer = Layer(**old["layer"])
        c = self.canvas
        allowed = np.zeros_like(c.hair)
        for plan in request.operations:
            if type(plan.base_revision) is not int or plan.base_revision != state["current"]:
                raise Refusal("stale_revision", "计划过时，请基于当前版本重新预览")
            restoring = layer.background == "quiet_reviewed" and plan.action == "reset"
            layer = apply(plan, layer, len(self.bank))
            if reviewed:
                layer = replace(layer, background="quiet_reviewed")
            background = plan.target == "background"
            region = self._paper(reviewed or restoring) if background else c.hair
            if region is None or not (region & ~c.lock).any():
                raise Refusal("missing_region", "当前作品缺少可靠的目标选区")
            allowed |= region
            candidate = self._render(layer, require_visible=True)
            step = write_region(after, candidate, region, c.lock)
            if not np.array_equal(candidate, step):
                raise Refusal("outside_region", "候选越界，未写入作品")
            if np.array_equal(after, step):
                raise Refusal("no_change", "候选没有可见改动，未写入作品")
            if plan.target == "hair.overlay":
                darken = (plan.action in ("add", "build") or plan.value > 1) != (self.highlight is not None)
                if np.any(step > after if darken else step < after):
                    raise ValueError("实际明暗变化不符合本次笔层操作")
            after = step
        change = np.any(after != before, axis=2)
        checks = {
            "inside": int((change & allowed & ~c.lock).sum()),
            "outside": int((change & ~allowed).sum()), "protected": int((change & c.lock).sum()),
        }
        if checks["outside"] or checks["protected"] or not checks["inside"]:
            raise ValueError("候选越界或没有可见改动，未写入作品")
        plans = [asdict(p) for p in request.operations]
        pending = {
            "parent": state["current"], "operations": plans,
            "protect_eyes": request.protect_eyes,
            "layer": asdict(layer), "checks": checks, "pixels": sha256(after.tobytes()).hexdigest(),
        }
        if len(plans) == 1:
            pending["plan"] = plans[0]  # 兼容原单指令接口
        if layer.finish != "none":
            pending["design"] = asdict(design(layer.finish, layer.strength, c.source.get("medium", "pencil")))
        return pending, after, change

    @staticmethod
    def _pending(state: dict, token: str) -> dict:
        pending = state["pending"]
        if not pending or pending["id"] != token or pending["parent"] != state["current"]:
            raise Refusal("stale_candidate", "候选已过时或取消，请重新预览")
        return pending

    def _finish(self, state: dict, current: int) -> None:
        was_pending = state["pending"] is not None
        state.update(current=current, pending=None)
        _save_json(self.index, state)
        if was_pending:
            for name in ("preview.png", "diff.png"):
                try:
                    (self.root / name).unlink(missing_ok=True)
                except PermissionError:
                    # Windows 预览工具可能仍占用图片；已提交的版本以 project.json 为准。
                    pass

    def confirm(self, token: str) -> int:
        state = self._state()
        for i, version in enumerate(state["versions"][1:], start=1):
            if version["id"] == token:
                return i  # 重试不重复加笔，也不移动已经撤销的指针。
        pending = self._pending(state, token)
        image = self._restore(pending)
        with Image.open(self.root / "preview.png") as preview:
            if not np.array_equal(np.asarray(preview), image):
                raise ValueError("预览已变化，请重新预览后确认")
        revision = len(state["versions"])
        Image.fromarray(image).save(self.root / f"v{revision}.png")
        state["versions"].append(pending)
        self._finish(state, revision)
        return revision

    def cancel(self, token: str) -> None:
        state = self._state()
        self._pending(state, token)
        self._finish(state, state["current"])

    def checkout(self, revision: int) -> int:
        state = self._state()
        if type(revision) is not int or not 0 <= revision < len(state["versions"]):
            raise ValueError("不存在该版本")
        self._restore(state["versions"][revision])
        self._finish(state, revision)
        return revision

    def undo(self) -> int:
        state = self._state()
        parent = state["versions"][state["current"]]["parent"]
        if parent is None:
            raise ValueError("已经是底稿")
        return self.checkout(parent)
