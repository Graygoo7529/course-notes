"""本机单进程画室。定格、试画、确认分开，已保存作品不依赖 GPU。"""

from dataclasses import asdict
from pathlib import Path
import re
from threading import Lock
from typing import TYPE_CHECKING

from PIL import Image

from .art import catalog, label
from .commands import Request, compile_request
from .feedback import feedback
from .intent import propose as plan_intent
from .language import Context, Query, suggest
from .planning import Refusal
from .studio import Studio

if TYPE_CHECKING:
    from .paint import Painter, Prepared


def context(studio: Studio, base: int) -> tuple[Context, str]:
    status = studio.status()
    if type(base) is not int or status["current"] != base:
        raise Refusal("stale_revision", "计划过时，请基于当前版本重新分析")
    layer = status["versions"][base]
    bg = studio.canvas.background
    return Context(False, layer["count"], status["capacity"],
                   has_background=bg is not None and bool((bg & ~studio.canvas.lock).any()),
                   eyes_protected=studio.eyes_protected(),
                   background_changed=layer.get("background", "reset") != "reset",
                   width=layer["width_scale"], pressure=layer["pressure_scale"]), layer.get("finish", "none")


def advise(studio: Studio | None, base: int, text: str, *, online: bool = False) -> dict:
    ctx, finish = context(studio, base) if studio else (Context(True, 0, 480), "none")
    proposal = suggest(Query(text, ctx, base), online=online, current_finish=finish)
    if not studio:
        request = compile_request(proposal["command"], base)
        proposal.update(design=explain(request), review=review(request))
    return proposal


def _tested(studio: Studio, base: int, choices: list[str]) -> list[str]:
    """气泡是独立指令；逐条从已确认版试画，不写入候选。"""
    valid = []
    for text in choices:
        try:
            studio.inspect_request(compile_request(text, base))
        except ValueError:
            continue
        valid.append(text)
    return valid


def capabilities(studio: Studio) -> dict:
    status = studio.status()
    base = status["current"]
    ctx, finish = context(studio, base)
    hair = bool((studio.canvas.hair & ~studio.canvas.lock).any())
    remaining = ctx.capacity-ctx.count
    choices = []
    if hair:
        choices.append("头发更有层次" if finish != "depth" else "去掉发束效果")
        if remaining:
            choices.append(("头发再加" if ctx.count else "头发画")+f"{min(20, remaining)}笔")
        if ctx.count:
            choices.append("把这些发丝画细35%，位置和间距不变")
    if ctx.has_background:
        choices.append("恢复原背景" if ctx.background_changed else "背景留白")
    source = studio.canvas.source
    return {"current": base, "frame": status["frame"], "style": source.get("style"),
            "direction": source.get("direction"), "eyes_protected": ctx.eyes_protected,
            "can_review_paper": (studio.canvas.paper_candidate is not None and ctx.eyes_protected
                                 and not ctx.background_changed),
            "protect_structure": "eye_strength" in source, "can_undo": status["versions"][base]["parent"] is not None,
            "background": ctx.has_background, "hair": hair, "strokes": ctx.count, "remaining": remaining,
            "pending_id": status["pending"]["id"] if status["pending"] else None,
            "suggestions": _tested(studio, base, choices)}


def explain(request: Request) -> list[str]:
    notes = []
    if request.style:
        notes.append("从定格原帧生成新作，局部保护从新底稿开始生效。")
    if d := request.direction:
        if d.palette:
            color = {"warm": "橙红暖色", "cool": "青蓝冷色"}.get(d.palette, d.palette)
            area = "水彩纸面与人物暗部" if request.style in ("wash", "watercolor") else "漫画背景色块"
            notes.append(f"起稿时在{area}使用{color}。")
        if d.paper:
            notes.append("收拢背景色块，扩大纸白。" if d.paper == "open" else "将背景底色铺到画面边缘。")
        if d.texture:
            notes.append(f"起稿纹理：{label('texture', d.texture)}。")
        if d.chroma:
            notes.append("全画降低色彩浓度。" if d.chroma == "muted" else "全画提高色彩浓度。")
        if d.contrast:
            notes.append("压低人物明暗反差。" if d.contrast == "soft" else "拉开人物明暗反差。")
        if d.detail:
            notes.append("柔化人物细节。" if d.detail == "soft" else "强调人物局部边缘。")
        if d.focus:
            notes.append("用纸白淡化背景来突出人物，不改变取景范围。" if d.focus == "portrait"
                         else "保留原有背景强度。")
    for plan in request.operations:
        if plan.target == "hair.finish":
            goal = {"depth": "重排发束明暗与反光", "fullness": "在已有发区补暗，不改变轮廓",
                    "shine": "增加发束高光", "glaze": "水彩罩染", "cel": "漫画分色",
                    "gold": "增加金色反光", "graphite": "铅笔排线", "clear": "移除材质"}[plan.action]
            notes.append("头发材质："+goal+"。")
        elif plan.target == "background":
            action = {"white": "留白", "blue": "铺浅蓝色", "mint": "铺薄荷绿", "mint_wash": "轻染薄荷绿", "warm": "加暖色",
                      "cool": "加冷色", "dots": "铺漫画网点", "quiet": "保留底色、减弱纹理",
                      "reset": "恢复底稿"}[plan.action]
            notes.append(f"只在可写背景内{action}，不扩大选区。")
        else:
            notes.append("新增笔层："+{"build": f"建立 {plan.value} 笔", "add": f"追加 {plan.value} 笔",
                         "width": f"线宽 ×{plan.value:g}，路径不动",
                         "pressure": f"墨量 ×{plan.value:g}"}[plan.action]+"。")
    return notes


def review(request: Request) -> list[str]:
    """给用户的核对题，不是模型已作出的视觉判断。"""
    questions = ["眼形、嘴角和表情是否符合预期？"]
    if d := request.direction:
        if d.palette or d.chroma:
            questions.append("配色与浓淡是否合适，肤色是否受到了不希望的影响？")
        if d.paper or d.focus:
            questions.append("纸白和背景色块是否衬托人物，发际是否有残边？")
        if d.contrast or d.detail:
            questions.append("人物暗部还有层次吗，五官细节是否合适？")
        if d.texture:
            questions.append("起稿的纹理是否保留到成图里？")
    return questions


def preview(studio: Studio, base: int, text: str, *, review_id: str | None = None) -> dict:
    """区分语义拒绝和可见性拒绝。保留旧候选，绝不自动替用户执行其他方案。"""
    try:
        request = compile_request(text, base)
    except ValueError as exc:
        return {"status": "clarify", "message": str(exc), "suggestions": []}
    try:
        candidate = studio.preview_request(request, review_id=review_id)
    except Refusal as exc:
        choices = []
        if (exc.reason == "tonal_range" and len(request.operations) == 1
                and request.operations[0].action == "fullness"):
            if request.operations[0].value == 2:
                choices.append("头发稍微浓密")
            choices.append("头发更有层次")
            suffix = "，背景不变" + ("，眼睛不要动" if request.protect_eyes else "")
            choices = _tested(studio, base, [name+suffix for name in choices])
        return {"status": "refused", "reason": exc.reason, "message": str(exc),
                "design": explain(request), "suggestions": choices}
    design = ["仅本次减弱绿色和已核对橙色范围里的纹理，不授权其他修改。"] if review_id else explain(request)
    return {"status": "preview", "design": design, "candidate": candidate,
            "message": f"选区内变化 {candidate['checks']['inside']} 像素，锁区与区外未变。等待确认。"}


class Workshop:
    """持有一帧与一个懒加载 Painter。应用调用使用作品名，不接受任意作品路径。"""

    styles = staticmethod(catalog)

    @staticmethod
    def propose(text: str, *, previous: str | None = None, models: Path | None = None,
                device: str = "cuda", cloud: str | None = None, decision: str | None = None) -> dict:
        """只读设计；未确认的说法不直接传给画笔、扩散模型或文件系统。"""
        if decision is not None:
            from .decisions import MODELS
            if decision not in MODELS:
                raise ValueError("请核对决策模型选项")
        if cloud is not None:
            from .adviser import consult
            if models is not None:
                raise ValueError("一次只能选一种顾问，不自动切换到在线服务")
            proposal = consult(text, cloud, previous)
        else:
            proposal = plan_intent(text, previous=previous, models=models, device=device)
        if proposal["status"] == "proposal":
            request = compile_request(proposal["command"], 0)
            proposal.update(design=explain(request), review=review(request))
            if decision is not None and previous is None and proposal["source"] != "rules":
                from .decisions import audit
                proposal["audit"] = audit(text, decision, proposal["command"])
        return proposal

    def __init__(self, root: Path, *, baseline: Path | None = None, parser: Path | None = None):
        self.root = root.resolve()
        self.baseline, self.parser = baseline, parser
        self._painter: Painter | None = None
        self._frame: Prepared | None = None
        self._lock = Lock()

    def _path(self, name: str) -> Path:
        if not re.fullmatch(r"[\w-]{1,80}", name):
            raise ValueError("作品名仅允许文字、数字、下划线与短横线")
        path = self.root/name
        if path.resolve() != path:
            raise ValueError("作品不能是链接")
        return path

    def prepare(self, *, photo: Path | bytes | None = None, subject: str | None = None) -> str:
        from .capture import capture
        from .paint import Painter
        from .validation import validation_pairs

        with self._lock:
            self._frame = None
            if not self.baseline or not self.parser or (photo is None) == (subject is None):
                raise ValueError("请配置本地模型，并只选一张照片或一位验证人物")
            if photo is not None:
                source = capture(photo)
            else:
                source = next((p for p in validation_pairs(self.baseline) if p.subject == subject), None)
                if source is None:
                    raise ValueError("仅接受登记过的验证人物")
            if self._painter is None:
                self._painter = Painter(self.baseline, self.parser)
            self._frame = self._painter.prepare(source)
            return self._frame.source["frame_id"]

    def release_frame(self) -> None:
        """离开取景时丢弃照片、解析与初稿，保留已加载的模型。"""
        with self._lock:
            self._frame = None

    def frame_image(self, frame: str) -> Image.Image:
        with self._lock:
            return self._current(frame).photo.copy()

    def _current(self, frame: str) -> "Prepared":
        if not self._frame or self._frame.source["frame_id"] != frame:
            raise Refusal("stale_frame", "画面已更换，请重新定格")
        return self._frame

    def sketch(self, frame: str, text: str) -> tuple[dict, Image.Image]:
        with self._lock:
            request = compile_request(text, 0)
            _, image = self._current(frame).compose(request)
            return {"frame": frame, "plan": asdict(request), "design": explain(request),
                    "review": review(request)}, image.copy()

    def create(self, name: str, frame: str, text: str, *, protect_structure: bool = False) -> dict:
        with self._lock:
            prepared = self._current(frame)
            assert self._painter is not None
            request = compile_request(text, 0)
            result = self._painter.paint(prepared, request, self._path(name), protect_structure=protect_structure)
            return {**result, "design": explain(request), "review": [] if result["filtered"] else review(request),
                    "artwork": None if result["filtered"] else name}

    def inspect(self, name: str) -> dict:
        with self._lock:
            return capabilities(Studio(self._path(name)))

    def feedback(self, name: str, base: int) -> dict:
        with self._lock:
            return feedback(Studio(self._path(name)), base)

    def image(self, name: str, *, candidate: str | None = None, diff: bool = False) -> Image.Image:
        with self._lock:
            studio = Studio(self._path(name))
            if candidate is None and not diff:
                return Image.fromarray(studio.current_image())
            pending = studio.status()["pending"]
            if not pending or candidate != pending["id"]:
                raise Refusal("stale_candidate", "候选已过时或取消，请重新预览")
            with Image.open(studio.root/("diff.png" if diff else "preview.png")) as image:
                return image.copy()

    def paper_review(self, name: str, base: int) -> tuple[str, Image.Image]:
        with self._lock:
            return Studio(self._path(name)).paper_review(base)

    def preview(self, name: str, base: int, text: str, *, review_id: str | None = None) -> dict:
        with self._lock:
            return preview(Studio(self._path(name)), base, text, review_id=review_id)

    def confirm(self, name: str, token: str) -> dict:
        with self._lock:
            studio = Studio(self._path(name))
            return {"confirmed": studio.confirm(token), "current": studio.status()["current"]}

    def cancel(self, name: str, token: str) -> None:
        with self._lock:
            Studio(self._path(name)).cancel(token)

    def undo(self, name: str, base: int) -> int:
        with self._lock:
            studio = Studio(self._path(name))
            context(studio, base)
            return studio.undo()
