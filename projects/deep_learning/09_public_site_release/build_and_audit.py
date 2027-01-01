"""组装并严格审计站点公开版 Bundle（版权来源、隐私脱敏、引用闭环与 MySite 体积约束）。"""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent
ARTICLE = ROOT / "article"
BUNDLE = ROOT / "local/bundle"
ASSETS = BUNDLE / "assets"
MANIFEST_JSON = ROOT / "local/figures_manifest.json"

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("个人姓名或学号", re.compile(r"陆子龙|26113050291|姓名[（(]学号|作者：待填写")),
    ("选课代码或考核抬头", re.compile(r"EIE60022|课程综合考核|研究生课程论文|仅供课程评阅")),
    ("CUHK 受试人物编号外露", re.compile(r"\b(?:m|f|m1|f1)-\d{3}-01\b")),
    ("网关私有模型代号", re.compile(r"GPT-6\.3\s*Astra|GPT-6\s*Luna", re.I)),
    ("课程提交包内部路径", re.compile(r"提交副本的|weights\.sha256|03_工程与实验复现|demo/")),
    ("本机绝对路径或密钥", re.compile(r"file:///|[A-Za-z]:[\\/]+Users[\\/]+|\bsk-[A-Za-z0-9_-]{20,}", re.I)),
    ("文档禁止原生 HTML 标签", re.compile(r"<(?:video|source|img|iframe|div|span|details)\b", re.I)),
    ("站点不支持的 GitHub Alert 或脚注", re.compile(r"^\s*>\s*\[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]|\[\^\w+\]", re.M)),
]

EXPECTED_ASSET_COUNT = 21  # 1 顶栏视频 + 2 矢量 SVG + 18 WebP 图版


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def build_and_audit() -> dict:
    if not ASSETS.is_dir() or not MANIFEST_JSON.is_file():
        raise FileNotFoundError("请先运行 render_public_figures.py 生成 local/bundle/assets/ 与 figures_manifest.json")

    shutil.copyfile(ARTICLE / "manifest.toml", BUNDLE / "manifest.toml")
    shutil.copyfile(ARTICLE / "index.md", BUNDLE / "index.md")

    manifest_toml = (BUNDLE / "manifest.toml").read_text("utf-8")
    index_md = (BUNDLE / "index.md").read_text("utf-8")

    # 1. 检查 manifest.toml 与 YAML Frontmatter
    m_slug = re.fullmatch(r'slug\s*=\s*"([a-z0-9]+(?:-[a-z0-9]+)*)"\s*', manifest_toml)
    if not m_slug:
        raise ValueError("manifest.toml 必须仅包含合法 kebab-case slug")
    slug = m_slug.group(1)

    if not index_md.startswith("---\n"):
        raise ValueError("index.md 缺少 YAML Frontmatter")
    end_fm = index_md.find("\n---\n", 4)
    if end_fm < 0:
        raise ValueError("index.md YAML Frontmatter 未闭合")
    frontmatter = index_md[4:end_fm]
    for req_key in ("title:", "summary:", "category:", "date:"):
        if req_key not in frontmatter:
            raise ValueError(f"Frontmatter 缺少必填字段 {req_key}")

    # 2. 隐私、版权标识、网关代号与站点语法禁忌扫描
    for label, pat in FORBIDDEN_PATTERNS:
        hit = pat.search(index_md)
        if hit:
            raise ValueError(f"正文审计未通过 [{label}]：匹配到 {hit.group(0)!r}")

    # 3. 顶栏视频独占段落检查
    body = index_md[end_fm + 5 :].lstrip()
    paragraphs = body.split("\n\n")
    first_para = paragraphs[0].strip()
    if not re.fullmatch(r"!\[[^\]]+\]\(\./assets/[a-z][a-z0-9-]*\.(?:mp4|webm)\)", first_para):
        raise ValueError(f"文档首段必须为独占段落的同包视频引用，当前首段为：{first_para[:80]!r}")

    # 4. 引用闭环与文件名规范检查
    referenced = re.findall(r"!\[[^\]]*\]\(\./assets/([^)]+)\)", index_md)
    if len(referenced) != EXPECTED_ASSET_COUNT or len(set(referenced)) != EXPECTED_ASSET_COUNT:
        raise ValueError(f"期望唯一引用 {EXPECTED_ASSET_COUNT} 件同包媒体，实际引用 {len(referenced)} 件（去重 {len(set(referenced))} 件）")

    actual_files = sorted(p.name for p in ASSETS.iterdir() if p.is_file())
    if set(referenced) != set(actual_files):
        missing = sorted(set(referenced) - set(actual_files))
        orphans = sorted(set(actual_files) - set(referenced))
        raise ValueError(f"媒体引用与 assets/ 目录不一致：缺失={missing}，孤儿={orphans}")

    # 5. 图号与表号连续性核对（图 1..20，表 1..19）
    fig_captions = [int(x) for x in re.findall(r"^\*\*图 (\d+)　", index_md, re.M)]
    tbl_captions = [int(x) for x in re.findall(r"^\*\*表 (\d+)　", index_md, re.M)]
    if fig_captions != list(range(1, 21)):
        raise ValueError(f"图注编号须严格为 1..20，实际为：{fig_captions}")
    if tbl_captions != list(range(1, 20)):
        raise ValueError(f"表注编号须严格为 1..19，实际为：{tbl_captions}")

    # 6. MySite 单件与整包体积上限核对
    if (BUNDLE / "index.md").stat().st_size > 1024 * 1024:
        raise ValueError("index.md 超过 1 MiB 上限")

    specs = []
    total_bytes = (BUNDLE / "manifest.toml").stat().st_size + (BUNDLE / "index.md").stat().st_size
    for name in actual_files:
        path = ASSETS / name
        if not re.fullmatch(r"[a-z][a-z0-9-]*\.(?:mp4|webm|webp|svg|png|jpg|gif)", name):
            raise ValueError(f"附件命名不符合站点 kebab-case 规范：{name}")
        size = path.stat().st_size
        is_video = path.suffix in {".mp4", ".webm"}
        limit = (20 if is_video else 2) * 1024 * 1024
        if not 0 < size <= limit:
            raise ValueError(f"附件超过单件大小上限 ({limit // 1024**2} MiB)：{name} ({size} bytes)")
        total_bytes += size
        specs.append({
            "name": name,
            "bytes": size,
            "mib": round(size / 1024**2, 3),
            "sha256": sha256_of(path),
        })

    if total_bytes > 32 * 1024 * 1024:
        raise ValueError(f"整包超过站点 32 MiB 上限：{total_bytes / 1024**2:.2f} MiB")

    fig_meta = json.loads(MANIFEST_JSON.read_bytes())
    if fig_meta.get("cuhk_images_read") != 0:
        raise ValueError("图版生成记录未通过零 CUHK 图像读取检查")
    generated = {item["file"]: item for item in fig_meta["assets"]}
    if {name: item["sha256"] for name, item in generated.items()} != {s["name"]: s["sha256"] for s in specs}:
        raise ValueError("打包媒体与图版生成记录不一致，请核对 local/bundle/assets/")
    edge = generated["fig-20-glaze-taper.webp"].get("edge_check")
    if not edge or edge["outer_changed"] != 0 or not edge["tapered_mae"] < edge["standard_mae"]:
        raise ValueError("图 20 缺少有效的内缘收色对照，请重新运行 render_public_figures.py")

    report = {
        "slug": slug,
        "category": "research",
        "markdown_bytes": (BUNDLE / "index.md").stat().st_size,
        "markdown_sha256": sha256_of(BUNDLE / "index.md"),
        "asset_count": len(specs),
        "figure_count": len(fig_captions),
        "table_count": len(tbl_captions),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / 1024**2, 3),
        "assets": specs,
    }
    (ROOT / "local/bundle_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[审计通过] slug={slug} | 正文 {report['markdown_bytes'] / 1024:.1f} KiB | "
        f"图 1–20、表 1–19 连续 | 媒体 {len(specs)} 件 | 整包 {report['total_mib']} MiB / 32 MiB"
    )
    return report


if __name__ == "__main__":
    build_and_audit()
