"""Jev 的小样本对照。preview 完全离线；send 仅接受人逐条确认可外发的同题正文。"""

import argparse
import hashlib
from http.client import HTTPSConnection
import json
from pathlib import Path
import re

import pandas as pd

from .audit import PROJECT
from .pilot import LABELS, frozen_cases

MODEL = "jev-1.14.0"
QUESTION = {
    "type": "choice",
    "instructions": "只依据给出的正文，判断它与农夫山泉和娃哈哈的这场争议是什么关系。不猜作者身份，不验证文中主张真假。",
    "criteria": dict(zip(LABELS, (
        "明确在讨论争议、评价双方或叙述针对争议的行动及市场反应。",
        "介绍或纪念事件相关人物、企业或经过，但未把它与品牌争议直接联系起来。",
        "有其他明确主题，例如只谈商品规格、促销、体育或其他日常话题。",
        "对象、行动原因或指代不清，正文不足以归入前三类。",
    ), strict=True)),
}
# 预筛不能识别所有个人信息（例如自然语言中的姓名、地址），绝不代替逐条许可。
IDENTIFIER = re.compile(r"@|https?://|www\.|\d{6,}|微信号|手机号|联系电话|二维码", re.I)


def candidates(cases: pd.DataFrame) -> dict:
    eligible = cases.loc[~cases["body"].str.contains(IDENTIFIER)]
    subset = eligible.groupby("stratum").head(3)
    return dict(zip(subset["id"], subset["body"]))


def approved_items(entries: list, allowed: dict) -> dict:
    approved = {}
    seen = set()
    for item in entries:
        case = item["id"]
        if (case not in allowed or case in seen or item["text"] != allowed[case]
                or not isinstance(item["approved"], bool)):
            raise ValueError("许可清单不符：只可删除条目或逐条更改 approved 布尔值")
        seen.add(case)
        if item["approved"]:
            approved[case] = item["text"]
    if not approved:
        raise ValueError("没有逐条许可的正文，不发送")
    return approved


def read_permission(path: Path, digest: str, allowed: dict) -> dict:
    raw = path.read_bytes()
    if not digest or hashlib.sha256(raw).hexdigest() != digest.lower():
        raise ValueError("需要提供已审核许可清单的准确校验值")
    return approved_items(json.loads(raw.decode("utf-8-sig")), allowed)


def ask(text: str, key: str) -> dict:
    payload = {"model": MODEL, "state": text, "questions": {"scope": QUESTION}}
    conn = HTTPSConnection("api.typesafe.ai", timeout=45)
    try:
        conn.request("POST", "/v1/systemone", body=json.dumps(payload).encode(),
                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Jev 返回 HTTP {response.status}，停止；不打印或保存错误正文")
        reply = json.load(response)
    finally:
        conn.close()
    answer = reply["answers"]["scope"]
    probs = answer["probabilities"]
    if (reply["model"] != MODEL or answer["type"] != "choice" or answer["choice"] not in LABELS
            or set(probs) != set(LABELS) or not all(0 <= p <= 1 for p in probs.values())):
        raise ValueError("Jev 返回值不符合冻结的四选一协议")
    return {"model": MODEL, "choice": answer["choice"], "confidence": answer["confidence"],
            "probabilities": probs, "usage": reply["usage"]}


def credential(path: Path) -> str:
    # 读取本地配置，不导入进程环境、不执行 shell，也不把内容写入报错。
    if not path.is_file():
        raise ValueError("项目 .env 不存在；请在本机复制 .env.example 为 .env 并填写密钥")
    keys = []
    for line in path.read_text("utf-8-sig").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name.strip() == "TYPESAFE_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            keys.append(value)
    key = keys[0] if len(keys) == 1 else ""
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("请在本机项目 .env 中填写唯一的非空 TYPESAFE_API_KEY")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "preview", "send"])
    parser.add_argument("--run", type=Path, help="preview/send 必填；smoke 不读取任何工作簿")
    parser.add_argument("--approved-sha256", help="逐条许可后本地许可清单的 SHA-256；send 必填")
    args = parser.parse_args()
    try:
        if args.action == "smoke":
            result = ask("这是一个合成的体育例句：两支校队周末举行了羽毛球友谊赛。", credential(PROJECT / ".env"))
            print(f"{result['model']} 返回 {result['choice']}；仅验证接口连通，不计入盲测")
            return
        if not args.run:
            parser.error("preview/send 需要 --run")
        allowed = candidates(frozen_cases(args.run))
        path = args.run / "jev-permission.json"
        if args.action == "preview":
            entries = [{"id": case, "text": text, "approved": False} for case, text in allowed.items()]
            with path.open("x", encoding="utf-8") as f:
                json.dump(entries, f, ensure_ascii=False, indent=2)
            print(f"{len(entries)} 个待审核条目；未联网")
            return
        digest = (args.approved_sha256 or "").lower()
        items = read_permission(path, digest, allowed)
        key = credential(PROJECT / ".env")
        dest = args.run / "sealed" / f"jev-{digest}"
        dest.mkdir(exist_ok=True)
        for case, text in items.items():
            result = dest / f"{case}.json"
            if not result.exists():
                answer = ask(text, key)
                result.write_text(json.dumps(answer, ensure_ascii=False), "utf-8")
        print(f"许可样本已完成：{len(items)}。结果保存在 sealed 中；未解盲")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
