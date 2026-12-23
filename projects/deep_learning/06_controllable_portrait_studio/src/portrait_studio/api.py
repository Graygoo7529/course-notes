"""纸上 · 本机单用户画室。仅回环、单进程，照片只在内存中定格，作品由 Workshop 持久化。"""

import argparse
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import re
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .adviser import MODELS as ADVISERS
from .application import Workshop
from .atelier import Atelier, _compose_custom_initial
from .commands import compile_request
from .decisions import MODELS as DECISIONS
from .intent import fields, read_intent
from .language import configured, load_local_env
from .planning import Refusal
from .suggestions import build_suggestions
from .text_models import MODELS as ENCODERS, QWEN


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Token = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Design(Input):
    text: str = Field(min_length=1, max_length=240)
    previous: Token | None = None
    adviser: str = "rules"
    decision: str = "off"
    share_text: bool = False


class AtelierDesignInput(Input):
    text: str = Field(min_length=1, max_length=240)
    previous: Token | None = None
    adviser: str = "rules"
    decision: str = "off"


class Frame(Input):
    frame: Token


class Sketch(Frame):
    design: Token


class Paint(Sketch):
    sketch: Token
    protect_structure: bool = False


class AtelierCreateInput(Frame):
    design_id: Token


class Version(Input):
    base: int = Field(ge=0)


class Edit(Version):
    text: str = Field(min_length=1, max_length=240)
    review_id: Token | None = None


class AtelierActInput(Version):
    text: str = Field(min_length=1, max_length=240)
    adviser: str = "rules"


class Candidate(Input):
    candidate: Token


class SuggestionInput(Input):
    mode: Literal["create", "edit"] = "create"
    artwork: Token | None = None
    design_id: Token | None = None
    history: list[str] = Field(default_factory=list, max_length=12)
    adviser: str = "rules"
    turn: int = Field(default=0, ge=0, le=10000)
    use_llm: bool = False


def png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def inline(image: Image.Image) -> str:
    return "data:image/png;base64," + b64encode(png(image)).decode("ascii")


def error(status: int, reason: str, message: str) -> JSONResponse:
    return JSONResponse({"status": "error", "reason": reason, "message": message}, status_code=status)


def create_app(workshop: Workshop, *, models: Path | None = None, port: int = 8765, serve_web: bool = False) -> FastAPI:
    load_local_env()
    app = FastAPI(title="纸上 · 单人画室", version="1", docs_url=None, redoc_url=None)
    atelier = Atelier(workshop, models=models)
    busy = Lock()
    # 只保留最近一次设计、定格和起稿。随机票据使同一照片重新定格后也不能复用旧请求。
    design_id = frame_id = sketch_id = None
    command = frame = ""
    paper_ticket = None

    @app.middleware("http")
    async def local(request: Request, call_next):
        headers = request.headers
        allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        req_host = headers.get("host", "")
        if req_host not in allowed_hosts or headers.get("origin", "http://" + req_host) != "http://" + req_host:
            return error(403, "local_only", "请从本机画室访问")
        if serve_web and request.method in ("GET", "HEAD") and request.url.path.startswith("/studio/"):
            static_resp = await call_next(request)
            static_resp.headers["Cache-Control"] = "no-cache"
            return static_resp
        if headers.get("x-portrait-studio") != "1":
            return error(403, "local_only", "请从本机画室访问")
        if request.method == "POST":
            photo = request.url.path == "/v1/frames"
            length = headers.get("content-length", "")
            if (not re.fullmatch(r"\d{1,8}", length) or "transfer-encoding" in headers
                    or int(length) > (12 * 1024 * 1024 if photo else 8192)):
                return error(413, "body_size", "需要已知长度的单张照片或短指令")
            kind = headers.get("content-type", "").partition(";")[0]
            if kind not in (("image/jpeg", "image/png", "image/webp") if photo else ("application/json",)):
                return error(415, "body_type", "请核对请求类型")
        if not busy.acquire(blocking=False):
            return error(409, "busy", "画室正在处理上一项请求，请稍候")
        try:
            response = await call_next(request)
        finally:
            busy.release()
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return error(422, "invalid_input", "请核对请求字段、版本或编号")

    @app.exception_handler(Refusal)
    async def conflict(request, exc):
        return error(409, exc.reason, str(exc))

    @app.exception_handler(ValueError)
    async def rejected(request, exc):
        return error(422, "invalid_request", str(exc))

    @app.exception_handler(FileNotFoundError)
    async def missing(request, exc):
        return error(404, "not_found", "作品或本地模型文件不存在")

    @app.exception_handler(OSError)
    @app.exception_handler(Image.DecompressionBombError)
    async def bad_image(request, exc):
        return error(422, "image_or_asset", "未能读取图片或作品，请核对文件")

    @app.exception_handler(ModuleNotFoundError)
    @app.exception_handler(RuntimeError)
    async def unavailable(request, exc):
        return error(503, "unavailable", "请检查本地模型、可选依赖或所选服务。未自动重试。")

    def routes() -> dict:
        qwen = models is not None and all((models / m.split("/")[-1] / "model.safetensors").is_file()
                                          for m in (QWEN, ENCODERS["bge"][0]))
        return {
            "advisers": {
                "rules": {"model": "本地规则", "available": True},
                "qwen": {"model": "Qwen3-0.6B + BGE", "available": qwen},
                **{k: {"model": m, "available": configured(k)} for k, m in ADVISERS.items()},
            },
            "decisions": {
                "off": {"model": "关闭", "available": True},
                **{k: {"model": m, "available": configured(k)} for k, m in DECISIONS.items()},
            },
        }

    @app.get("/v1/options")
    def options():
        return {**routes(), "styles": workshop.styles(), "atelier": atelier.catalog_options()}

    @app.get("/v1/sample")
    def sample_portrait(index: int = 0):
        data = atelier.sample_portrait_bytes(index)
        if data is None:
            raise FileNotFoundError("未找到本机示例人像")
        media_type = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
        return Response(data, media_type=media_type)

    @app.post("/v1/atelier/design")
    def atelier_design(data: AtelierDesignInput):
        choices = routes()
        if data.adviser not in choices["advisers"] or data.decision not in choices["decisions"]:
            raise ValueError("未知的模型选项")
        return atelier.design(
            data.text, previous_id=data.previous,
            adviser=data.adviser, decision=data.decision,
        )

    @app.post("/v1/atelier/draft")
    def atelier_draft(data: AtelierCreateInput):
        if data.frame != frame_id:
            raise Refusal("stale_frame", "请先定格人像")
        spec = atelier.get_design(data.design_id)
        if spec is None:
            raise Refusal("stale_design", "请先选定画风")
        with workshop._lock:
            prepared = workshop._current(frame)
            draft_img = _compose_custom_initial(prepared.photo, prepared.draft, prepared.labels, spec)
        return {"draft": inline(draft_img), "title": spec.title}

    @app.post("/v1/atelier/create")
    def atelier_create(data: AtelierCreateInput):
        if data.frame != frame_id:
            raise Refusal("stale_frame", "请先定格人像")
        return atelier.create_from_prepared(frame, data.design_id)

    @app.post("/v1/suggestions")
    def suggestions(data: SuggestionInput):
        return build_suggestions(
            atelier,
            mode=data.mode,
            artwork=data.artwork,
            design_id=data.design_id,
            history=data.history,
            adviser=data.adviser,
            turn=data.turn,
            use_llm=data.use_llm,
        )

    @app.get("/v1/atelier/works")
    def atelier_works():
        return {"works": atelier.list_works()}

    @app.get("/v1/atelier/works/{name}")
    def atelier_inspect(name: Token):
        return atelier.inspect_work(name)

    @app.get("/v1/atelier/works/{name}/layer")
    def atelier_layer(name: Token, kind: Literal["current", "candidate", "aligned"] = "current",
                      candidate: Token | None = None):
        return Response(png(atelier.layer_image(name, kind=kind, candidate=candidate)), media_type="image/png")

    @app.post("/v1/atelier/works/{name}/act")
    def atelier_act(name: Token, data: AtelierActInput):
        return atelier.act(name, data.base, data.text, adviser=data.adviser)

    @app.post("/v1/designs")
    def design(data: Design):
        nonlocal command, design_id, sketch_id
        if data.previous is not None and data.previous != design_id:
            raise Refusal("stale_design", "上一份设计已失效")
        choices = routes()
        if data.adviser not in choices["advisers"] or data.decision not in choices["decisions"]:
            raise ValueError("未知的顾问或核对服务")
        previous = command if data.previous else None
        sketch_id = None
        if previous is not None or data.adviser == "rules":
            result = workshop.propose(data.text, previous=previous)
        else:
            try:
                _, _, mood = read_intent(data.text, False)
            except ValueError as exc:
                return {"status": "clarify", "message": str(exc)}
            if not mood:
                result = workshop.propose(data.text)
            else:
                cloud = data.adviser if data.adviser in ADVISERS else None
                check = data.decision if data.decision != "off" else None
                if (cloud or check) and not data.share_text:
                    return error(403, "consent", "发送本句给所选外部文字服务前需要明确同意")
                if not (choices["advisers"][data.adviser]["available"] and choices["decisions"][data.decision]["available"]):
                    return error(503, "not_configured", "请先配置所选模型或改用本地规则")
                result = workshop.propose(data.text, models=models if data.adviser == "qwen" else None,
                                          cloud=cloud, decision=check)
        if result["status"] == "proposal":
            fields(compile_request(result["command"], 0))
            design_id, command = uuid4().hex, result["command"]
            result["design_id"] = design_id
        return result

    @app.post("/v1/frames")
    def freeze(photo: Annotated[bytes, Body(media_type="image/jpeg")]):
        nonlocal frame_id, frame, sketch_id
        frame_id = sketch_id = None
        frame = workshop.prepare(photo=photo)
        frame_id = uuid4().hex
        return {"frame": frame_id, "aligned": inline(workshop.frame_image(frame))}

    def current(data: Frame):
        if data.frame != frame_id:
            raise Refusal("stale_frame", "请重新定格")
        if isinstance(data, Sketch) and data.design != design_id:
            raise Refusal("stale_design", "请核对最新设计")

    @app.post("/v1/release")
    def release(data: Frame):
        nonlocal frame_id, sketch_id
        current(data)
        workshop.release_frame()
        frame_id = sketch_id = None
        return {"released": True}

    @app.post("/v1/sketch")
    def sketch(data: Sketch):
        nonlocal sketch_id
        current(data)
        info, draft = workshop.sketch(frame, command)
        sketch_id = uuid4().hex
        return {"sketch": sketch_id, "image": inline(draft), "design": info["design"], "review": info["review"]}

    @app.post("/v1/paint")
    def paint(data: Paint):
        nonlocal sketch_id
        current(data)
        if data.sketch != sketch_id:
            raise Refusal("stale_sketch", "起稿已使用或失效，请重新查看")
        name, sketch_id = sketch_id, None
        result = workshop.create(name, frame, command, protect_structure=data.protect_structure)
        result.pop("frame", None)
        return result

    @app.get("/v1/works")
    def works():
        return {"works": sorted(d.name for d in workshop.root.glob("*") if re.fullmatch("[0-9a-f]{32}", d.name)
                                and d.resolve() == d and (d / "project.json").is_file())}

    @app.get("/v1/works/{name}")
    def inspect(name: Token):
        info = workshop.inspect(name)
        info.pop("frame", None)
        return info

    @app.get("/v1/works/{name}/image")
    def image(name: Token, candidate: Token | None = None, diff: bool = False):
        return Response(png(workshop.image(name, candidate=candidate, diff=diff)), media_type="image/png")

    @app.post("/v1/works/{name}/feedback")
    def feedback(name: Token, data: Version):
        return workshop.feedback(name, data.base)

    @app.post("/v1/works/{name}/paper")
    def paper(name: Token, data: Version):
        nonlocal paper_ticket
        if workshop.inspect(name)["pending_id"]:
            raise Refusal("pending", "请先确认或取消已有预览")
        digest, overlay = workshop.paper_review(name, data.base)
        nonce = uuid4().hex
        paper_ticket = (name, data.base, nonce, digest)
        return {"review_id": nonce, "overlay": inline(overlay),
                "message": "绿色是原范围，橙色只供核对；同意后仅本次一起减弱纹理。"}

    @app.post("/v1/works/{name}/preview")
    def preview(name: Token, data: Edit):
        nonlocal paper_ticket
        if workshop.inspect(name)["pending_id"]:
            raise Refusal("pending", "请先确认或取消已有预览")
        ticket, paper_ticket = paper_ticket, None
        digest = None
        if data.review_id is not None:
            if ticket is None or ticket[:3] != (name, data.base, data.review_id):
                raise Refusal("stale_region", "请重新核对本次补充选区")
            digest = ticket[3]
        return workshop.preview(name, data.base, data.text, review_id=digest)

    @app.post("/v1/works/{name}/confirm")
    def confirm(name: Token, data: Candidate):
        return atelier.confirm_any(name, data.candidate)

    @app.post("/v1/works/{name}/cancel")
    def cancel(name: Token, data: Candidate):
        return atelier.cancel_any(name, data.candidate)

    @app.post("/v1/works/{name}/undo")
    def undo(name: Token, data: Version):
        nonlocal paper_ticket
        paper_ticket = None
        return atelier.undo_any(name, data.base)

    if serve_web:
        # 只挂载前端资源，绝不把含有 outputs、权重和本地配置的项目根目录挂到站点。
        web_candidate = Path("web") if Path("web").is_dir() else Path(__file__).resolve().parents[2] / "web"
        web = web_candidate.resolve(strict=True)
        if web == workshop.root or workshop.root.is_relative_to(web):
            raise ValueError("作品目录不能放入静态站点")
        app.mount("/studio", StaticFiles(directory=web, html=True))
    return app


if __name__ == "__main__":
    import uvicorn

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("outputs/studio"))
    cli.add_argument("--baseline", type=Path, default=Path("../05_final_face_sketch_synthesis"))
    cli.add_argument("--parser", type=Path, default=Path("../04_unet_face_cartoon/models/unet/model.pth"))
    cli.add_argument("--models", type=Path, default=Path("checkpoints"))
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--web", action="store_true", help="同源挂载 ./web 到 /studio/")
    args = cli.parse_args()
    workshop = Workshop(args.root, baseline=args.baseline, parser=args.parser)
    uvicorn.run(create_app(workshop, models=args.models, port=args.port, serve_web=args.web),
                host="127.0.0.1", port=args.port,
                workers=1, proxy_headers=False, access_log=False)
