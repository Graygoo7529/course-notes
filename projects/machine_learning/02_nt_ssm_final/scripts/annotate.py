"""Apply our line notes to local reading copies, never to upstream itself."""

import ast
import hashlib

from scripts.prepare import ROOT

NOTES = {
    "data/ui_graph.py": {
        23: "先从训练边建 ID 字典；验证与测试不扩充词表，因此无法评价训练时不存在的节点。",
        27: "左、右各乘一次度的负二分之一次幂。该矩阵在训练中不学习，不是注意力权重。",
        47: "双向索引：从用户查已知物品以便负采样及推荐屏蔽，从物品查已有用户以便反向采样。",
        49: "跳过冷节点后，一名用户可能没有剩余目标；宏平均只统计仍有有效目标的用户。",
        62: "邻接矩阵形状 (U+I) × (U+I)。默认不加自环，节点自身由传播第 0 层保留。",
        68: "物品的局部编号从零开始。加 U 后才能和用户共用一张节点表，避免编号冲突。",
        71: "每条训练边权重为 1，学习的是隐式偏好，不以评分为回归目标。",
        74: "上三角只有用户到物品的边；加转置恢复双向传播，两个对角块仍为零。",
    },
    "util/sampler.py": {
        7: "每轮打乱正交互。这里的随机性会改变批内候选集合，复现实验需要控制随机流。",
        15: "顺序对应的用户和物品组成正例，因此两个列表在同一下标处必须保持配对。",
        24: "拒绝训练中已观测物品。显式负样本直接用于 BPR，但不是 SSM 的分母列。",
        28: "即使使用 SSM，也会取出 j_idx 对应的初始向量计算正则项。",
        30: "这是 BPR 双向采样路径；双向 SSM 通过对同一批正交互互换行列角色构造反向任务。",
    },
    "model/graph/LightGCN.py": {
        48: "一批有 B 个正交互。每次更新之前先在完整训练图上重新传播，不是只传播这 B 条边。",
        56: "SSM 只接收用户和正物品的 B×d 矩阵，其他行的物品在本行中充当竞争候选。",
        58: "正则基于第 0 层表。l2_reg_loss 对每批张量求整体二范数而不是平方和，并另除实际批长。",
        69: "上游每轮也计算测试结果；本项目改为所有配置冻结后才评测，选轮只用验证集。",
        92: "按默认 10,20,40 顺序，每个 K 五项，索引 9 才是 NDCG@20。不要随意改顺序。",
        95: "这里保存学到的 ID 表，未做传播。载入后直接用这两张表打分会漏掉图上的信息。",
        120: "固定用户，对同一批物品做 B 分类；本批即使有重复 ID，也没有额外去重。",
        124: "先按行归一化，再算批内所有用户与物品的内积；B×B 的每一行对应一个以用户为锚点的选择题。",
        127: "分子保留对角线。分母包含全部列，包括正例；等价于以行号为标签做交叉熵。",
        138: "预测对全部候选取未经归一化的内积，和训练时的余弦不同。",
        160: "每跳做一次稀疏邻接乘稠密特征。第 0 层也在列表里，最后一共 L+1 层取平均。",
    },
    "model/graph/LightGCN_NT.py": {
        22: "四个配置值是超参数。实际信息来源要跟踪调用顺序和候选侧奇偶层，不能只看名称。",
        53: "显式反向负用户只有 BPR 分支使用；SSM 用相同批次中的其他行构造竞争。",
        63: "用户偶层来自用户、奇层来自物品；物品偶层来自物品、奇层来自用户。",
        82: "正向：候选是物品。alpha_iu 乘候选奇层（用户来源），alpha_ii 乘偶层（物品来源）。",
        84: "反向：候选改为用户。alpha_uu 乘候选奇层（物品来源），alpha_ui 乘偶层（用户来源）。",
        86: "两个方向取均值而非求和。全 1 时仍有反向竞争，不是标准单向 SSM。",
        88: "正则项不参与两个方向的平均，保留本行中额外的 batch_size 因子。",
        99: "奇偶层相加恢复完整表示。评估时不再用训练阶段的四个系数。",
        123: "默认以验证集 NDCG@20 严格改善为准，连续 10 次未改善才停。",
        126: "最优参数保存的是初始层 ID 表，不是第 99 行用于检索的最终表示。",
        165: "这里的 user 和 item 是函数形参；反向调用时第一个参数组实际上是物品。",
        172: "先算普通余弦，但下文重建了 ratings，pos_ratings 并未用于最终损失。",
        179: "四个 B×B 乘法把两侧来源交叉展开。反向调用时这些局部变量名不再等同于物理节点类型。",
        185: "四项共享完整向量的范数乘积；分母在计算图中，没有 detach。常数 1e-8 避免除零。",
        196: "同下标视为正。掩码按位置区分，不检查相同 ID 或图上的其他已知交互。",
        199: "对角线不缩放；负列中 alpha_u 总是乘候选奇层，alpha_i 总是乘偶层。",
        207: "减行最大值不改变 Softmax 概率。对角 logit 减去行 logsumexp 后取负均值。",
        221: "推理走未归一化内积。训练目标的改变通过学到的 ID 表影响排序。",
        242: "拼接两张初始表得到 (U+I)×d。层号从 0 开始，对应图上走过的步数。",
        253: "把同一奇偶性的层相加。这里只做两份来源聚合，没有显式枚举多跳邻居对。",
        259: "两份都除以 L+1，而不是各自的层数。这样再相加才等于基线的层平均。",
    },
    "base/graph_recommender.py": {
        44: "选择对应的有效目标集合，测试和验证都使用同一张训练图。",
        53: "调用模型的 predict 对完整物品表打分，不采样少量候选进行评价。",
        55: "只屏蔽训练中已交互的物品；测试时不另外屏蔽验证集。与训练时的批内竞争不同。",
        58: "一次取最大的 K 供多个截断位置共用。分数并列时堆排序和 GPU topk 有可能顺序不同。",
    },
    "util/evaluation.py": {
        50: "对每个用户分别计算命中数除以其有效目标数，再取均值；与所有命中数之和除以总目标数不同。",
        85: "二值相关性。推荐列表已按分数降序排好，循环下标 n 从零开始。",
        93: "排名为 n+1，折扣分母应为 log2(n+2)，第一名权重恰为 1。",
        94: "理想排序有 min(K, 目标数) 次连续命中，按每位用户自己的理想值归一化。",
        97: "官方对用户平均后保留 5 位小数；实验程序保存未舍入值，复评时单独记录差值。",
    },
}


def main() -> None:
    manifest = {name: oid for oid, name in (
        line.split() for line in (ROOT / "configs/upstream.txt").read_text().splitlines()
    )}
    for name, notes in NOTES.items():
        raw = (ROOT / "upstream" / name).read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != manifest[name]:
            raise ValueError(f"unexpected file revision: {name}")
        source = raw.decode("utf-8")
        lines = source.splitlines(keepends=True)
        for number, note in sorted(notes.items(), reverse=True):
            line = lines[number - 1]
            indent = line[:len(line) - len(line.lstrip())]
            lines.insert(number - 1, f"{indent}# 原 L{number}｜{note}\n")
        annotated = "".join(lines)
        if ast.dump(ast.parse(source)) != ast.dump(ast.parse(annotated)):
            raise ValueError(f"AST mismatch: {name}")
        dest = ROOT / "annotated/generated" / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(annotated, encoding="utf-8", newline="\n")
        print(f"{name}: {len(notes)} notes, identical AST")


if __name__ == "__main__":
    main()
