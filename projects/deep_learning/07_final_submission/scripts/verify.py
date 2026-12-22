"""在交付副本根目录执行。只需 Python 3.12 标准库，不加载人像、模型或 GPU。"""

import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean, median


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


ROUTES = ("cnn", "unet", "gan", "sd", "lora", "fusion", "fusion_equal")
SEEDS = (42, 1024, 2026, 3407)


def check_matrix(run: Path, split: str, ids: list[str]) -> dict:
    scores = run / "scored"
    summary = json.loads((scores / "summary.json").read_bytes())
    with (scores / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    source = run / ("matrix" if split == "test" else "validation") / "summary.json"
    require(sha256(source.read_bytes()).hexdigest() == summary["source_sha256"], "生成与计分记录不匹配")
    require(summary["split"] == split and summary["seed"] == 42 and summary["seeds"] == list(SEEDS),
            "划分或种子不符")
    matrix = {(r["id"], r["route"], r["seed"]): r for r in rows}
    schedule = [(name, "") for name in ROUTES[:3]]
    schedule += [(name, str(s)) for name in ROUTES[3:6] for s in SEEDS]
    schedule.append(("fusion_equal", "42"))
    require(len(matrix) == len(rows) and set(matrix) == {(i, m, s) for i in ids for m, s in schedule},
            "存在漏项、重复或错组")
    filtered = sum(r["filtered"] == "True" for r in rows)
    require(filtered == (30 if split == "test" else 11), "过滤分母不符")
    primary = [(m, s) for m, s in schedule if s in ("", "42")]

    def cohort(trials: list[tuple[str, str]]) -> list[str]:
        return [i for i in ids if all(matrix[i, m, s]["filtered"] == "False" for m, s in trials)]

    common = cohort(primary)
    require(cohort(primary[:-1]) == summary["common_ids"], "六路交集不符")
    require(common == summary["with_control"]["common_ids"] == summary["effects_ids"], "对照交集不符")
    complete = cohort(schedule[3:-1])
    require(complete == summary["diversity"]["common_ids"], "四种子交集不符")
    require((len(common), len(complete)) == ((33, 17) if split == "test" else (18, 12)), "报告分母不符")
    for route, seed in primary:
        require(len(cohort([(route, seed)])) == summary["with_control"]["available"][route]["n"],
                f"{route} 可用人数不符")
        for metric in ("mae", "psnr", "ssim", "lpips", "white", "style_gap"):
            actual = mean(float(matrix[i, route, seed][metric]) for i in common)
            saved = summary["with_control"]["common"][route][metric]
            require(abs(actual - saved) < 1e-7, f"{route} {metric} 汇总不符")
    print(f"{split}: {len(rows)} 次，过滤 {filtered} 次，七路 {len(common)} 人，四种子 {len(complete)} 人")
    return summary


def check_evidence(root: Path, val: list[str], test: list[str]) -> None:
    """数值从未舍入的源记录一次取整，避免从研究笔记转录时二次舍入。"""
    text = (root / "report/报告.md").read_text("utf-8")
    evidence = root / "evidence"
    exps = evidence / "studio/experiments"
    run = evidence / "test-38"
    verify_files(run, evidence / "test-38.sha256")
    freeze = json.loads((run / "freeze.json").read_bytes())
    protocol = (run / "protocol.md").read_text("utf-8")
    require(sha256(protocol.encode()).hexdigest() == freeze["protocol_sha256"], "测试协议与开测前不同")
    require(freeze["test_ids"] == test, "测试名单或顺序不符")
    for path, key in (("weights.sha256", "registry_sha256"), ("code/05/uv.lock", "lock_sha256"),
                      ("code/05/configs/default.toml", "config_sha256"),
                      ("code/05/data/splits/cuhk_subject_splits.json", "split_sha256")):
        require(sha256((root / path).read_text("utf-8").encode()).hexdigest() == freeze[key],
                f"交付文件与封存记录不符：{path}")
    validation = check_matrix(evidence / "repro-21", "val", val)
    result = check_matrix(run, "test", test)
    require(freeze["weights"] == validation["weights"] == result["weights"], "权重版本不符")
    require(result["train_sha256"] == validation["train_sha256"], "训练风格参照发生变化")

    def compare(number: int, expected: list[list[str]]) -> None:
        section = text.split(f"**表 {number}　", 1)[1].split("\n\n")[1]
        actual = [[v.strip() for v in line.strip("|").split("|")[1:]]
                  for line in section.splitlines()[2:]]
        require(actual == expected, f"表 {number} 与实验记录不符：应为 {expected}")

    for table, summary in ((5, validation), (6, result)):
        main = summary["with_control"]
        require(summary["common_ids"] == main["common_ids"], "交集不同，不能合并主表和对照")
        quality = []
        for name in ROUTES:
            v = main["common"][name]
            quality.append([str(main["available"][name]["n"]), f"{v['mae']:.5f}", f"{v['psnr']:.2f}",
                            f"{v['ssim']:.4f}", f"{v['lpips']:.4f}", f"{v['fid']:.2f}", f"{v['white']:.2%}"])
        compare(table, quality)
    effects = []
    for key in ("gan-unet", "lora-sd", "fusion-gan", "fusion_equal-lora", "fusion_equal-fusion"):
        pair = result["effects"][key]
        values = [f"{pair[m]['mean']:+.6f}（{pair[m]['wins']}）" for m in ("ssim", "lpips")]
        limits = ", ".join(f"{v:+.4f}" for v in pair["lpips"]["interval"])
        effects.append([v.replace("-", "−") for v in [*values, f"[{limits}]"]])
    compare(7, effects)
    diversity, timing = [], []
    for name in ROUTES:
        t = result["timing"][name]
        timing.append([str(t["n"]), *[f"{t[k]:.2f}" for k in ("mean_ms", "p50_ms", "p95_ms")]])
        if name in ROUTES[3:6]:
            v = result["diversity"][name]["common"]
            diversity.append([f"{t['filtered']}/{t['n']}", f"{v['mae']:.5f}", f"{v['lpips']:.5f}",
                              f"{v['style_spread']:.5f}", f"{result['common'][name]['style_gap']:.4f}"])
    compare(8, diversity)
    compare(9, timing)
    media = json.loads((evidence / "studio/m345-edits/checks.json").read_bytes())["effects"]
    factors = []
    for key in ("watercolor", "comic"):
        group = media[key]
        factors.append([f"{group['accepted']}/{group['cells']}", *[
            f"{v['delta_foreground_span']:+.2f}（{v['pairs']}/{v['people']}）"
            for v in (group["initial"], group["prompt"], group["adapter"])]])
    compare(10, factors)
    check_language(exps)
    check_design(exps, compare)
    check_glaze(exps, val, text)
    check_strokes(exps, compare)
    rows = json.loads((exps / "26-band/report.json").read_bytes())["rows"]
    eyes = [r["results"] for r in rows if r["seed"] == 42 and r["results"]["fused"]]
    require(len(eyes) == 18, "眼周主种子分母不符")
    compare(18, [[f"{mean(r[k][m] for r in eyes):.2f}" for m in ("mae", "detail", "glasses")]
                 for k in ("normal", "gentle", "narrow", "wide", "fused")])
    paper = json.loads((exps / "28-paper-prior.json").read_bytes())["summary"]
    background = []
    for mode in ("aligned", "shifted", "no_texture_check"):
        values = []
        for pattern in ("poster", "rays"):
            v = paper[pattern][mode]
            values.extend([f"{v['extra_pixels']:,}", f"{v['mean_coverage']:.2%}"])
        background.append(values)
    compare(19, background)
    print("报告表 5 至 19 与源记录一致")


def check_language(exps: Path) -> None:
    """按原句连接两个独立任务。色板选择、整画设计和可否提案的口径不能互换。"""
    data = json.loads((exps / "25-language.json").read_bytes())
    require((data["adviser"], data["decision"]) == ("gpt-6.3-astra", "gpt-6-luna"), "文字实验模型不符")
    plans = {r["text"]: r for r in data["plans"]}
    audit = {r["text"]: r["opinion"] for r in data["audit"]}
    require(len(data["plans"]) == len(plans) == 45 and len(data["audit"]) == len(audit) == 39
            and set(audit) == {t for t, r in plans.items() if r["group"] != "change"}
            and all(len(v) == 8 for v in audit.values()), "提案与独立读句题目不符")
    groups = {k: [r for r in plans.values() if r["group"] == k] for k in ("mood", "required", "change", "stop")}
    require([len(rows) for rows in groups.values()] == [18, 12, 6, 8], "开发题分母不符")
    require(all(r["palette"] == r["expected"] for r in groups["mood"])
            and all(r["design"] and r["expected"].items() <= r["design"].items() for r in groups["required"])
            and sum(r["design"] == r["expected"] for r in groups["change"]) == 5
            and all(r["clarify"] for r in groups["stop"]), "整画设计计分不符")
    require(sum(audit[r["text"]]["scope"] == "提案" for r in groups["mood"] + groups["required"]) == 29
            and sum(audit[r["text"]]["scope"] == "追问" for r in groups["stop"]) == 7, "独立读句计分不符")
    examples = data["examples"]
    texts = {r["text"] for r in examples}
    require(len(examples) == 12 and len(texts) == 6 and texts <= plans.keys()
            and {(r["text"], r["frame"]) for r in examples} == {(t, f) for t in texts for f in ("f1-014-01", "m-061-01")}
            and sum(r["filtered"] for r in examples) == 3
            and all(r["command"] == plans[r["text"]]["command"]
                    and r["filtered"] == (r["sha256"] is None) for r in examples), "图 12 提案与成图不符")


def check_design(exps: Path, compare) -> None:
    media = json.loads((exps / "23-val/report.json").read_bytes())
    looks = [r for r in media["rows"] if r["key"].startswith("look-")]
    require(media["source"] == "val" and len(looks) == 152 and sum(not r["filtered"] for r in looks) == 131
            and sum(r.get("can_draw", False) for r in looks) == 122, "八配方的出图与试画数不符")
    focus = [r["focus"] for r in media["changes"].values() if "focus" in r]
    require(len(focus) == 5 and [round(mean(col), 2) for col in zip(*focus, strict=True)] == [102.01, 93.53],
            "突出人物的背景亮度对照不符")
    for key, count, rho in (("grain", 6, .138), ("dry", 4, .189), ("rays", 5, .918)):
        values = [v[key] for v in media["changes"].values() if key in v]
        require(len(values) == count and round(mean(values), 3) == rho, f"图 14 纹理对照不符：{key}")

    study = json.loads((exps / "review-18/metrics.json").read_bytes())
    groups = []
    for group, n in (("previous", 4), ("other", 10)):
        pairs = [cases for cases in study[group]["cases"].values() if cases]
        require(len(pairs) == n and all(len(r) == 2 for r in pairs), "几何草稿完整配对数不符")
        groups.append({k: mean(mean(r[k] for r in person) for person in pairs)
                       for k in study[group]["means"]})
    compare(11, [[" / ".join(f"{g[k]:.2f}" for k in keys) for g in groups] for keys in (
        ("straight",), ("wave",), ("soft_shift",), ("wave_shift",),
        ("wave_above", "wave_below"), ("late_above", "late_below"))])

    direct = json.loads((exps / "structure-bge-19/run.json").read_bytes())["runs"]
    factor = json.loads((exps / "factor-bge-19/run.json").read_bytes())["runs"]
    structure = []
    for runs, mode in ((factor, "G0"), (direct, "G1"), (factor, "G1"), (factor, "G2"), (factor, "G3")):
        metrics = [r["metrics"] for r in runs if r["mode"] == mode]
        require(len(metrics) == 3, "结构场训练种子数不符")
        structure.append([f"{mean(m[k][name] for m in metrics):.1%}"
                          for name, keys in (("match", ("canonical", "fresh", "negation", "swapped")),
                                             ("held_match", ("canonical", "fresh"))) for k in keys])
    compare(12, structure)

    flow = json.loads((exps / "real-flow-20/run.json").read_bytes())
    directions = []
    for keys in (("vertical",), ("photo",), ("smooth",), ("42", "1024", "2026")):
        row = []
        for area, n in (("hair", 19), ("side", 4)):
            values = [a for k in keys for a in flow[area]["scores"][k] if a is not None]
            require(len(values) == n*len(keys), "有效方向样本不符")
            row.append(f"{mean(values):.2f}")
        directions.append(row)
    compare(13, directions)

    finish = json.loads((exps / "finish-1/run.json").read_bytes())
    require(finish["source"] == sha256((exps.parent / "compose-val/report.json").read_bytes()).hexdigest(),
            "材质与源作品不匹配")
    with (exps / "finish-1/cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    materials = []
    groups = [("add20", m) for m in ("pencil", "watercolor", "comic")]
    groups.extend((key, "") for key in ("light", "depth", "fullness", "shine"))
    for key, medium in groups:
        valid = [r for r in cases if r[key+"_area"] and (not medium or r["medium"] == medium)]
        if medium:
            sign = -1 if medium == "pencil" else 1
            require(all(sign*float(r["add20_signed"]) > 0 for r in valid), f"{medium} 追加笔画方向不符")
        area, mae, signed = (median(float(r[key+"_"+k]) for r in valid) for k in ("area", "mae", "signed"))
        materials.append([str(len(valid)), f"{area:.2f}%", f"{mae:.2f}", f"{signed:+.2f}".replace("-", "−")])
    compare(14, materials)


def check_glaze(exps: Path, val: list[str], text: str) -> None:
    """38 份素描按作品配对；侧发只统计有效稿，不丢弃另一种子或另一画法。"""
    checks = json.loads((exps / "glaze-29/checks.json").read_bytes())
    source = (exps.parent / "compose-val/report.json").read_bytes()
    require(checks["source"] == sha256(source).hexdigest(), "罩染与六配方源作品不匹配")
    widths = checks["widths"]
    require(len(widths) == 38 and {(r["frame"], r["style"]) for r in widths}
            == {(f, style) for f in val for style in ("pencil", "soft")}, "图 18 验证人物或配方不符")
    for r in widths:
        require(r["pens"] == 160 and r["clear"]["pixels"] == r["direct"]["pixels"] != r["original"],
                "图 18 移除罩染没有保留改宽结果")
        require(all(r[key]["inside"] > 0 and r[key]["outside"] == r[key]["protected"] == 0
                    for key in ("glaze", "thin", "clear", "direct")), "图 18 无变化或越界")
    changes = [r["thin"]["inside"] for r in widths]
    require(f"{min(changes):,}–{max(changes):,}" in text, "图 18 缩线像素范围与正文不符")

    edges = checks["edges"]
    people = set(val) - {"f1-014-01", "m-010-01", "f1-001-01", "f-037-01"}
    expected = {(f, f"{method}-{seed}") for f in people for method in ("straight", "wave") for seed in (42, 1024)}
    require(len(edges) == len(expected) == 60 and {(r["frame"], r["case"]) for r in edges} == expected
            and [(r["frame"], r["case"]) for r in edges if r["filtered"]] == [("m1-011-01", "straight-1024")],
            "图 23 侧发分母或过滤项不符")
    valid = [r for r in edges if not r["filtered"]]
    require(all(r["edge_pixels"] > 0 and r["outer_pixels"] > 0 and r["outer_changed"] == 0 for r in valid),
            "图 23 收色观察区为空或外侧发生变化")
    before, after = (mean(r[k] for r in valid) for k in ("standard_mae", "tapered_mae"))
    require(f"由 {before:.2f} 降至 {after:.2f} 色阶" in text, "图 23 逐图平均色差与正文不符")
    print(f"罩染：{len(widths)} 份素描移除颜色后与直接缩线相同，{len(valid)} 张侧发内缘 {before:.2f} → {after:.2f}")


def check_strokes(exps: Path, compare) -> None:
    brush = json.loads((exps / "brush-19/run.json").read_bytes())
    inverse = json.loads((exps / "s1-delta-eval/metrics.json").read_bytes())
    errors = []
    for mode in ("supervised", "gan"):
        runs = [r for r in brush["runs"] if r["name"] == mode]
        errors.append([f"{mean(r[k] for r in runs):.4f}" for k in ("reconstruction", "unseen_mae", "response")])
    for mode in ("base", "double", "edit", "response"):
        hard = [r["hard"] for r in inverse["runs"] if r["mode"] == mode]
        errors.append([f"{mean(r['mae'][0] for r in hard):.4f}",
                       *[f"{mean(r[k] for r in hard):.4f}" for k in ("unseen_mae", "unseen_response")]])
    compare(15, errors)

    tone = json.loads((exps.parent / "e3-tone-final/metrics.json").read_bytes())
    paths = json.loads((exps / "profile-final/metrics.json").read_bytes())
    require(tone["scene_seed"] == 4102 and paths["seed"] == 4104, "灰底与接线场景种子不符")
    compare(16, [[f"{mean(r['synthetic'][name][k] for r in tone['runs']):.{places}f}"
                  for k, places in (("active", 2), ("recon", 3), ("edit", 3), ("response", 3))]
                 for name in ("white", "q90", "joint", "joint_ink", "norm_ink", "norm_budget", "norm_soft")])
    samples = [row for run in paths["runs"] for row in run["rows"]]
    compare(17, [[format(mean(r[name][k] for r in samples), spec)
                  for k, spec in (("recon", ".3f"), ("response", ".3f"), ("gap", ".2%"))]
                 for name in ("independent", "distance", "tangent", "profile", "overlap")])

    edits = json.loads((exps / "edits-20/run.json").read_bytes())
    trials = [t for person in edits["rows"] for t in person["trials"]]
    require(len(trials) == 105 and sum(t["count"] for t in trials) == 24354
            and sum(t["discarded"] for t in trials) == 901 and median(t["inside"] for t in trials) == 30829
            and all(t["outside"] == t["protected"] == 0 for t in trials), "学习笔层改宽记录不符")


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
        check_evidence(root, groups[1], groups[2])


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
