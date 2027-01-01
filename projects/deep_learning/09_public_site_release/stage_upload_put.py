"""按 site_create_draft_upload 签发的临时上传票据向站点 PUT 原始字节并核对 SHA-256 回执（不携带任何站点凭据）。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from http.client import HTTPSConnection
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

TRUSTED_ORIGIN = "https://graygoo-site.com"


def sha256_of(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def put_one(job: tuple[str, Path, str]) -> None:
    upload_url, path, expected_sha = job
    parsed = urlsplit(upload_url)
    if (
        parsed.scheme != "https"
        or f"https://{parsed.netloc}" != TRUSTED_ORIGIN
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"/api/mcp/uploads/[A-Za-z0-9_-]{43}", parsed.path)
    ):
        raise ValueError(f"拒绝非预期上传端点：{upload_url}")
    data = path.read_bytes()
    conn = HTTPSConnection(parsed.netloc, timeout=90)
    try:
        conn.request("PUT", parsed.path, data, {"Content-Type": "application/octet-stream"})
        resp = conn.getresponse()
        body = resp.read(8192)
        if resp.status != 200:
            raise RuntimeError(f"PUT {path.name} 失败：HTTP {resp.status} {body.decode('utf-8', 'replace')}")
        receipt = json.loads(body)
        if not receipt.get("staged") or receipt.get("sha256") != expected_sha:
            raise RuntimeError(f"PUT {path.name} 回执校验不匹配：{receipt}")
    finally:
        conn.close()
    print(f"  [PUT 完成] {path.name} ({len(data)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket_json", type=Path, help="保存了 site_create_draft_upload 返回 JSON 的本地临时文件")
    parser.add_argument("assets_dir", type=Path, help="本地 bundle/assets 目录")
    args = parser.parse_args()

    batch = json.loads(args.ticket_json.read_text("utf-8"))
    jobs: list[tuple[str, Path, str]] = []
    for item in batch["uploads"]:
        role = item["role"]
        if role == "markdown":
            local_path = args.assets_dir.parent / "index.md"
        else:
            local_path = args.assets_dir / item["name"]
        actual_sha = sha256_of(local_path)
        if actual_sha != item["sha256"] or local_path.stat().st_size != item["bytes"]:
            raise ValueError(f"本地文件与签发票据摘要不一致：{local_path.name}")
        jobs.append((item["upload_url"], local_path, actual_sha))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(put_one, jobs))
    print(f"批次 {batch['upload_batch']} 共 {len(jobs)} 件文件已全部暂存。")


if __name__ == "__main__":
    main()
