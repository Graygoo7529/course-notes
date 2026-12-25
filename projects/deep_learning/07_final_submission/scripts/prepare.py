"""从相邻的 05/06 生成本地交付副本，不修改研究工程，不运行模型。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = {
    "05": ROOT.parent / "05_final_face_sketch_synthesis",
    "06": ROOT.parent / "06_controllable_portrait_studio",
}
SPLIT_SHA = "bb4c6b83ae64edce773a4ace28eb448e13ccd031e57968bc6855509ed5e47517"
CONFIG_SHA = "c31c566e4be1593951ebe0c02c8cb885da65a34db7cb3b3f6c198e40fa902250"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def finish(out: Path, dest: Path) -> None:
    # Windows 索引程序有时短暂持有刚写出的目录；不覆盖已有副本，也不降级为半成品复制。
    for delay in (0.1, 0.3, 0.6):
        try:
            out.rename(dest)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or dest.exists():
                raise
            time.sleep(delay)
    out.rename(dest)


def check_split(base: Path) -> dict[str, list[str]]:
    manifest = base / "data/splits/cuhk_subject_splits.json"
    for path, expected in [(manifest, SPLIT_SHA), (base / "configs/default.toml", CONFIG_SHA)]:
        if hashlib.sha256(path.read_text("utf-8").encode()).hexdigest() != expected:
            raise ValueError(f"与报告版本不符：{path.name}")
    split = json.loads(manifest.read_bytes())
    rows = [(key, r["subject_id"], r["photo_relpath"], r["sketch_relpath"])
            for key in ("train", "val", "test") for r in split[key]]
    with manifest.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        if list(csv.reader(stream)) != [["split", "subject_id", "photo", "sketch"], *map(list, rows)]:
            raise ValueError("JSON 和 CSV 划分或顺序不一致")
    if len({r[1] for r in rows}) != 188 or [len(split[k]) for k in ("train", "val", "test")] != [131, 19, 38]:
        raise ValueError("划分人数或身份互斥检查失败")
    return {k: [r["subject_id"] for r in split[k]] for k in ("train", "val", "test")}


def export_code(out: Path) -> None:
    for key, project in PROJECTS.items():
        target = out / "code" / key
        # 静态挂载点只收应用入口与所需资源，不把 web 下的临时文件一起带走。
        web = {"web/index.html", "web/studio.css", "web/studio.js", "web/api.js", "web/camera.js", "web/renderer.js"}
        files = subprocess.check_output(
            ["git", "ls-files", "-z", "--", "src", "scripts", "tests", *(sorted(web) if key == "06" else [])],
            cwd=project,
        ).decode().split("\0")
        if key == "06" and not web.issubset(files):
            raise ValueError("画室前端资源未完整登记")
        for name in files:
            if name in web or Path(name).suffix in {".py", ".html"} or name in {
                "scripts/language_cases.json", "scripts/language_check.json"
            }:
                copy(project / name, target / name)
        for name in (".python-version", "pyproject.toml", "uv.lock", ".gitignore"):
            copy(project / name, target / name)
        if key == "05":
            for name in ("configs/default.toml", "data/splits/cuhk_subject_splits.json",
                         "data/splits/cuhk_subject_splits.csv"):
                copy(project / name, target / name)
        else:
            copy(project / "probe.py", target / "probe.py")
        copy(ROOT / "guides" / f"{key}.md", target / "README.md")
        extras = ["diffusion", "metrics"] if key == "05" else ["api", "media"]
        result = subprocess.check_output([
            "uv", "export", "--locked", "--no-dev", "--no-emit-project",
            "--emit-index-url", "--no-header", "--extra", extras[0], "--extra", extras[1],
        ], cwd=target)
        if re.search(rb"file:|https?://[^/\s]+@|[A-Za-z]:\\", result):
            raise ValueError("依赖清单含本机路径或认证信息")
        (target / "requirements.txt").write_bytes(result)
    check_split(out / "code/05")


def export_weights(out: Path) -> None:
    for line in (ROOT / "weights.sha256").read_text("ascii").splitlines():
        expected, name = line.split()
        key, relative = name.split("/", 1)
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or path.suffix not in {".pt", ".safetensors"}:
            raise ValueError(name)
        saved = out / "weights" / name
        copy(PROJECTS[key] / path, saved)
        if digest(saved) != expected:
            raise ValueError(f"权重版本不符：{name}")
        folder = path.parent
        metadata = ["run.json", "train_keys.txt"] if path.suffix == ".safetensors" else ["run.json"]
        for meta in metadata:
            copy(PROJECTS[key] / folder / meta, saved.parent / meta)
        if folder.parent.name == "media":
            manifest = Path("data/processed/sd15-portraits") / folder.name / "manifest.json"
            copy(PROJECTS[key] / manifest, out / "weights" / key / manifest)
            record = json.loads((saved.parent / "run.json").read_bytes())
            if digest(out / "weights" / key / manifest) != record["manifest_sha256"]:
                raise ValueError(f"合成稿清单不符：{name}")
    train = json.loads((out / "code/05/data/splits/cuhk_subject_splits.json").read_bytes())["train"]
    keys = out / "weights/05/outputs/repro-21/lora/train_keys.txt"
    if keys.read_text("utf-8").splitlines() != [r["subject_id"] for r in train]:
        raise ValueError("主实验 LoRA 训练清单与划分不符")


def export_evidence(out: Path) -> None:
    base = PROJECTS["05"] / "outputs"
    studio = PROJECTS["06"] / "outputs"
    copy(ROOT.parent / "04_unet_face_cartoon/samples.json", out / "data/public-samples.json")
    for name in ("freeze.json", "protocol.md", "matrix/summary.json",
                 "scored/summary.json", "scored/cases.csv", "scored/diversity.csv"):
        copy(base / "test-38" / name, out / "evidence/test-38" / name)
    copy(ROOT / "test-38.sha256", out / "evidence/test-38.sha256")
    for name in ("validation/summary.json", "scored/summary.json", "scored/cases.csv",
                 "scored/diversity.csv", "header-check.csv"):
        copy(base / "repro-21" / name, out / "evidence/repro-21" / name)
    for route in ("cnn", "unet-gn", "gan-gn", "lora"):
        for name in ("run.json", "history.csv"):
            copy(base / "repro-21" / route / name, out / "evidence/repro-21" / route / name)
    for name in ("supervised.json", "adv.json", "adv_fm.json"):
        copy(base / "gan-ablation-18" / name, out / "evidence/gan-ablation-18" / name)
    copy(base / "cuhk_audit.json", out / "evidence/cuhk_audit.json")
    for name in ("e3-validation/metrics.json", "e3-tone-final/metrics.json", "compose-val/report.json",
                 "m345-val/run.json", "m345-edits/checks.json", "experiments/structure-bge-19/run.json",
                 "experiments/factor-bge-19/run.json", "experiments/brush-19/run.json",
                 "experiments/real-flow-20/run.json", "experiments/finish-1/cases.csv",
                 "experiments/finish-1/run.json", "experiments/glaze-29/checks.json",
                 "experiments/s1-delta-eval/metrics.json",
                 "experiments/profile-final/metrics.json", "experiments/review-18/metrics.json",
                 "experiments/review-18/review.json", "experiments/semantic-16-dev/run.json",
                 "experiments/semantic-16-other/run.json",
                 "experiments/learned-19/run.json", "experiments/learned-qwen-19/run.json",
                 "experiments/edits-20/run.json", "experiments/22-val/report.json",
                 "experiments/22-verified-val/checks.json",
                 "experiments/23-val/report.json", "experiments/24-replay-val/report.json",
                 "experiments/25-wide-val/report.json",
                 "experiments/26-band/report.json", "experiments/26-paper-val/report.json",
                 "experiments/26-paper-public/report.json", "experiments/28-paper-prior.json"):
        copy(studio / name, out / "evidence/studio" / name)
    scores = json.loads((studio / "experiments/design-20/scores.json").read_bytes())["scores"]
    (out / "evidence/studio/experiments/20-plans.json").write_text(
        json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    export_language(studio / "experiments", out / "evidence/studio/experiments")


def export_language(exps: Path, dest: Path) -> None:
    # 仅导出自拟开发句、规范化设计及核验字段；不复制顾问解释、对话、服务用量或账户信息。
    plans = json.loads((exps / "25-openai-scored/report.json").read_bytes())
    audit = json.loads((exps / "25-decision-scored/report.json").read_bytes())
    gallery = json.loads((exps / "25-art/report.json").read_bytes())
    if plans["provider"] != "openai" or {r["model"] for r in plans["usage"]} != {"gpt-6.3-astra"}:
        raise ValueError("整画顾问与论文记录不符")
    language = {
        "adviser": plans["usage"][0]["model"],
        "decision": audit["usage"]["model"],
        "plans": [{"group": r["group"], "text": r["text"], "expected": r.get("expected"),
                   "design": r["raw"], "palette": r["answer"]["pair"], "clarify": r["answer"]["command"] == "追问",
                   "command": r["result"].get("command")} for r in plans["rows"]],
        "audit": [{"text": r["text"], "opinion": r["opinion"]} for r in audit["rows"]],
        "examples": [{k: r.get(k) for k in ("frame", "text", "command", "filtered", "sha256")}
                     for r in gallery["rows"] if r["provider"] == "openai"],
    }
    (dest / "25-language.json").write_text(json.dumps(language, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(name: str, weights: bool, portraits: bool) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
        raise ValueError("仅用英文字母、数字、中划线和下划线命名副本")
    dest = ROOT / "local" / name
    if dest.exists():
        raise FileExistsError(f"请使用新名称，已有副本不覆盖：{dest}")
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "draft"
        export_code(out)
        copy(ROOT / "weights.sha256", out / "weights.sha256")
        copy(ROOT / "guides/交付说明.md", out / "README.md")
        copy(ROOT / "guides/数据与预处理.md", out / "data/README.md")
        copy(ROOT / "guides/权重与许可.md", out / "WEIGHTS.md")
        copy(ROOT / "scripts/verify.py", out / "verify.py")
        if weights:
            export_weights(out)
        if portraits:
            from scripts.figures import render
            from scripts.verify import check_evidence

            export_evidence(out)
            for file in ("报告.md", "architecture.svg", "fusion.svg", "print.css"):
                copy(ROOT / "report" / file, out / "report" / file)
            copy(ROOT / "demo/答辩.md", out / "demo/答辩.md")
            ids = check_split(out / "code/05")
            check_evidence(out, ids["val"], ids["test"])
            render(out, PROJECTS["05"] / "outputs", PROJECTS["06"] / "outputs/experiments", ids["test"])
        hashes = [f"{digest(p)}  {p.relative_to(out).as_posix()}\n"
                  for p in sorted(out.rglob("*")) if p.is_file()]
        (out / "SHA256SUMS").write_text("".join(hashes), encoding="utf-8", newline="\n")
        finish(out, dest)
    if portraits:
        for fig in (dest / "report/figures").glob("*.png"):
            copy(fig, ROOT / "report/figures" / fig.name)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="local/ 下的新目录名")
    cli.add_argument("--weights", action="store_true", help="附上指定自训权重与加载元数据")
    cli.add_argument("--portraits", action="store_true", help="本机授权使用：含训练、验证与独立测试人像、论文与明细")
    args = cli.parse_args()
    print(prepare(args.name, args.weights, args.portraits))
