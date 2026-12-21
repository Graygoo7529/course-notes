"""在交付副本根目录执行。只需 Python 3.12 标准库，不加载人像、模型或 GPU。"""

import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verify_files(root: Path, manifest: Path) -> int:
    lines = manifest.read_text("utf-8").splitlines()
    require(bool(lines), f"空清单：{manifest.name}")
    for line in lines:
        expected, name = line.split("  ", 1)
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root.resolve()), f"清单路径越界：{name}")
        with path.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == expected, f"摘要不一致：{name}")
    return len(lines)


def check_validation(evidence: Path, val: list[str]) -> None:
    scores = evidence / "repro-21/scored"
    summary = json.loads((scores / "summary.json").read_bytes())
    with (scores / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(summary["split"] == "val" and summary["seed"] == 42, "不是验证主表")
    require(len(rows) == 304 and sum(r["filtered"] == "True" for r in rows) == 11, "验证分母不符")
    matrix = {(r["id"], r["route"], r["seed"]): r for r in rows}
    schedule = [(name, "") for name in ("cnn", "unet", "gan")]
    schedule += [(name, str(s)) for name in ("sd", "lora", "fusion") for s in (42, 1024, 2026, 3407)]
    schedule.append(("fusion_equal", "42"))
    require(set(matrix) == {(i, m, s) for i in val for m, s in schedule}, "存在漏项、重复或错组")
    primary = [(m, s) for m, s in schedule if s in ("", "42")]
    common = [i for i in val if all(matrix[i, m, s]["filtered"] == "False" for m, s in primary)]
    require(len(common) == 18 and common == summary["with_control"]["common_ids"], "共同集不符")
    for route, seed in primary:
        values = {}
        for metric in ("mae", "psnr", "ssim", "lpips", "white", "style_gap"):
            actual = mean(float(matrix[i, route, seed][metric]) for i in common)
            saved = summary["with_control"]["common"][route][metric]
            require(abs(actual - saved) < 1e-7, f"{route} {metric} 汇总不符")
            values[metric] = actual
        print(f"{route:14} SSIM {values['ssim']:.4f}  LPIPS {values['lpips']:.4f}")


def check_tables(root: Path) -> None:
    """数值从未舍入的源记录一次取整，避免从研究笔记转录时二次舍入。"""
    text = (root / "report/报告.md").read_text("utf-8")
    evidence = root / "evidence"
    exps = evidence / "studio/experiments"

    def compare(number: int, expected: list[list[str]]) -> None:
        section = text.split(f"**表 {number}　", 1)[1].split("\n\n")[1]
        actual = [[v.strip() for v in line.strip("|").split("|")[1:]]
                  for line in section.splitlines()[2:]]
        require(actual == expected, f"表 {number} 与实验记录不符：应为 {expected}")

    main = json.loads((evidence / "repro-21/scored/summary.json").read_bytes())["with_control"]
    quality = []
    for name in ("cnn", "unet", "gan", "sd", "lora", "fusion", "fusion_equal"):
        v = main["common"][name]
        quality.append([str(main["available"][name]["n"]), f"{v['mae']:.5f}", f"{v['psnr']:.2f}",
                        f"{v['ssim']:.4f}", f"{v['lpips']:.4f}", f"{v['fid']:.2f}", f"{v['white']:.2%}"])
    compare(4, quality)
    rows = json.loads((exps / "26-band/report.json").read_bytes())["rows"]
    eyes = [r["results"] for r in rows if r["seed"] == 42 and r["results"]["fused"]]
    require(len(eyes) == 18, "眼周主种子分母不符")
    compare(8, [[f"{mean(r[k][m] for r in eyes):.2f}" for m in ("mae", "detail", "glasses")]
                for k in ("normal", "gentle", "narrow", "wide", "fused")])
    paper = json.loads((exps / "28-paper-prior.json").read_bytes())["summary"]
    background = []
    for mode in ("aligned", "shifted", "no_texture_check"):
        values = []
        for pattern in ("poster", "rays"):
            v = paper[pattern][mode]
            values.extend([f"{v['extra_pixels']:,}", f"{v['mean_coverage']:.2%}"])
        background.append(values)
    compare(9, background)
    print("报告表 4、8、9 与源记录一致")


def main(root: Path) -> None:
    print("文件摘要通过：", verify_files(root, root / "SHA256SUMS"))
    if (root / "weights").exists():
        print("登记权重通过：", verify_files(root / "weights", root / "weights.sha256"))
    else:
        print("本副本不含权重")
    data = json.loads((root / "code/05/data/splits/cuhk_subject_splits.json").read_bytes())
    groups = [[r["subject_id"] for r in data[k]] for k in ("train", "val", "test")]
    require(list(map(len, groups)) == [131, 19, 38] and len(set().union(*groups)) == 188, "身份划分异常")
    print("身份互斥：131 / 19 / 38")
    if (root / "evidence").exists():
        check_validation(root / "evidence", groups[1])
        check_tables(root)


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
