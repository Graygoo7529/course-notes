"""从本次检索与重建结果生成独立实验附录，不改已提交的课程报告。"""

import json
from pathlib import Path

from markdown import markdown
import pandas as pd

from .audit import PROJECT


def publish(out: Path, final: Path, manifest: dict, effects: dict, judged: pd.DataFrame):
    ranks = pd.read_csv(out / "probe_ranks.csv")
    retrieval = json.loads((out / "retrieval.json").read_text())
    old = ranks[ranks["type"] == "known_variant"].pivot(index=["query", "neighbor"], columns="method", values="rank")
    opposite = ranks[ranks["type"] == "opposite_claim"].set_index("method")
    methods = ["tfidf", "embedding-3"]
    hits = [int(old[m].le(20).sum()) for m in methods]
    by_method = judged.groupby(["a", "b", "decision"])["method"].agg(lambda m: "+".join(sorted(set(m))))
    accepted = by_method.xs("merge", level="decision").value_counts()
    n = manifest["templates"]
    cabinet = pd.read_parquet(out / "neighbors.parquet", filters=[
        ("query", "==", "T07124"), ("neighbor", "==", "T07111")]).set_index("method")
    lines = [
        "# 词面还是语义：哪种检索更能找回同稿？",
        "**全量检索实验 · 独立于正式作业**",
        f"同一批 {n:,} 篇规范化正文，在字符 TF-IDF 与智谱 Embedding-3 下各取 20 个近邻。"
        f"六个已知改写从变体寻找代表稿，前者命中 **{hits[0]}/6**，后者 **{hits[1]}/6**。"
        "相似度只用于推荐，不直接用来归并模板或判断账号。",
        "## 1. 对照条件",
        f"固定首轮建图池（9,905 条记录）。两种方法均使用同一遮蔽后文本："
        f"{manifest['masked_templates']} 个模板含命中的显式标识；折叠完全相同的请求后，"
        f"实际向智谱发送 **{manifest['unique_inputs']:,} 种正文**，以索引还原全部精确模板。"
        "不发送昵称列、账号代号、时间、行号、人工标签或工作簿；自由文本不等于不可识别的匿名数据。",
        f"Embedding-3 使用 {manifest['dimensions']} 维；词面基线为字符 2–4 gram、次线性词频的 TF-IDF。"
        "两路都做 L2 归一化和分块穷举余弦检索，排除自身，同分按模板 ID 排序。"
        f"两种方法每篇的前 20 项平均重合 **{retrieval['top20_mean_overlap']:.2f} 项**，"
        f"第一名相同的有 {retrieval['same_first']:,}/{n:,} 篇。这是推荐差异，不是正确率。",
        "## 2. 六个已核读的改写，正确代表稿排第几？",
        "|查询 → 代表稿|字面排名|嵌入排名|\n|---|---:|---:|",
    ]
    lines[-1] += "".join(f"\n|{q} → {r}|{row['tfidf']}|{row['embedding-3']}|" for (q, r), row in old.iterrows())
    neg = opposite.loc["embedding-3"]
    lines += [
        f"**反例。** 大润发货架中缺货品牌互换的 T03375/T03369 不能合并，嵌入却给出 "
        f"**{neg['cosine']:.4f}**，列第 **{int(neg['rank'])}**。TF-IDF 也将其排第 "
        f"{int(opposite.loc['tfidf','rank'])}。高分可以说明句式或话题接近，不能证明主张方向相同。"
        "六个正例来自以往的定向核读，不能据此估计全库召回率。",
        "## 3. 同样的核读预算，哪路提供更多新增同稿？",
        f"随机抽取 24 个非台账查询，另取按直接讨论中覆盖昵称数排序的前 12 个查询。每路每题推荐 "
        f"1 个尚未归入同一家族的近邻；共 **{len(judged)} 次推荐、{len(by_method)} 个不同文案对**。"
        "本轮由助手在不看推荐来源和分数的列表上核读，只判断是否足以认作同一文案家族，"
        "不验证其中新闻主张的真实性。这不是独立双人金标准。",
        "|抽样层|方法|可归并|不同稿|待定|\n|---|---|---:|---:|---:|",
    ]
    for s, title in [("random", "随机正文"), ("high_coverage", "高覆盖正文")]:
        for m in methods:
            c = judged.loc[judged["stratum"].eq(s) & judged["method"].eq(m), "decision"].value_counts()
            lines[-1] += f"\n|{title}|{m}|{c.get('merge', 0)}|{c.get('different', 0)}|{c.get('uncertain', 0)}|"
    lines += [
        f"按去重文案对计：本次 Top-1 核读中，两路均推荐且可归并的有 **{accepted.get('embedding-3+tfidf', 0)} 对**，"
        f"仅嵌入推荐的 **{accepted.get('embedding-3', 0)} 对**，仅字面推荐的 **{accepted.get('tfidf', 0)} 对**。"
        "这是各自第一推荐的互补量，不等于另一方法在 Top-20 或全库中搜不到，也不是每百篇全库的收益。",
        f"一个受益的例子是 T07124 → T07111：两篇都叙述店主表态、展柜被撤、另一厂家送柜，"
        f"措辞不同。它在字面检索中排第 {cabinet.loc['tfidf','rank']}，嵌入排第 "
        f"{cabinet.loc['embedding-3','rank']}。这减少了找到这一对要读的篇数，而不是证明叙述的事件本身属实。",
        "## 4. 重新切 30／60 分钟事件，正式结论变了吗？",
        "只加入盲核中可归并且直接指向固定代表的映射，不串联相似边。冻结原文档主题口径、账号、时间和筛选门槛，"
        "对直接讨论的记录完整重切事件、重新投影；分开统计曾相遇与至少在两种可区分内容上相遇。"
        "不同窗要用双方实际原行核对，三家族优先关系还需跨日。",
        "|实验臂|新增变体映射|曾相遇（30 / 60 分钟）|可区分重复对（30 / 60）|跨日（30 / 60）|60 分钟重复对增 / 减|"
        "\n|---|---:|---:|---:|---:|---:|",
    ]
    for arm, r in effects.items():
        a, b = r["windows"][30], r["windows"][60]
        lines[-1] += (f"\n|{arm}|{r['new_merges']}|{a['candidate_edges']} / {b['candidate_edges']}|"
                      f"{a['distinguishable']} / {b['distinguishable']}|{a['cross_day']} / {b['cross_day']}|"
                      f"+{b['gained']} / −{b['lost']}|")
    single = pd.read_csv(final / "交付/候选账号.csv")
    single = single.loc[single["复核线索"].eq("单账号批量重发"), "账号代号"].tolist()
    core = effects["union"]
    lines += [
        f"两路核读并集重建后，两个窗口均通过的关系为 **{core['both_windows']} 对**。优先协同候选："
        f"**{'、'.join(core['priority_accounts'])}**。"
        f"单号批量重发按规范化正文完全一致筛查，本实验未更改这条规则，沿用 **{'、'.join(single)}**。",
        "**建议：保留字面基线，把嵌入作为第二个候选来源。** 全量的是向量化和近邻检索，核读与归并不是全量。"
        "在当前预算下，不宜说嵌入全面更准，也不能推断所有未核读的新近邻都不会改变网络。",
        f"**运行记录。** {manifest['batches']} 个成功缓存批次，接口累计返回 {manifest['tokens']:,} tokens。"
        f"按[官方标价](https://docs.bigmodel.cn/cn/guide/models/embedding/embedding-3) 0.5 元／百万 tokens，"
        f"折算约 **¥{manifest['estimated_yuan_at_list_price']:.3f}**（不等于账单）。"
        "精确向量、私有候选和四臂图表留在本机被忽略的 `outputs/embedding_experiment/`。",
    ]
    article = "\n\n".join(lines) + "\n"
    (out / "实验结果.md").write_text(article, "utf-8")
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Embedding-3 · 文案检索对照</title><style>'
            'body{max-width:900px;margin:32px auto;padding:0 18px;background:#fafbf8;color:#223637;'
            'font:16px/1.85 system-ui,sans-serif}h1,h2{line-height:1.4;color:#185e59}h2{margin-top:2em}'
            'table{display:block;overflow:auto;border-collapse:collapse;font-size:.9em}td,th{padding:.4em .8em;'
            'border-bottom:1px solid #ccd9d5}th{background:#e6f1ec}a{color:#146e66}</style><main>'
            + markdown(article, extensions=["tables"]) + "</main></html>")
    report = PROJECT / "report/Embedding-3对照实验.html"
    report.parent.mkdir(exist_ok=True)
    report.write_text(page, "utf-8")
