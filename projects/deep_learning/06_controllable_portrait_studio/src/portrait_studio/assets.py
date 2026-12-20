"""固定验证包的只读入口。仅创建作品时需要输入文件，重开不访问 05。"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Canvas:
    base: np.ndarray
    hair: np.ndarray
    lock: np.ndarray
    source: dict
    background: np.ndarray | None = None
    paper_candidate: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.base.dtype != np.uint8 or self.base.ndim != 3 or self.base.shape[2] != 3:
            raise ValueError("底稿须为 RGB 8 位图")
        for mask in (self.hair, self.lock):
            if mask.shape != self.base.shape[:2] or mask.dtype != np.bool_:
                raise ValueError("掩膜必须是同一画布的布尔数组")
        if self.background is not None:
            if self.background.shape != self.hair.shape or self.background.dtype != np.bool_:
                raise ValueError("背景必须是同一画布上的布尔掩膜")
            if np.any(self.hair & self.background):
                raise ValueError("背景与发区不得重叠")
        if self.paper_candidate is not None:
            extra = self.paper_candidate
            if (self.background is None or extra.shape != self.hair.shape or extra.dtype != np.bool_
                    or not extra.any() or (extra & (self.background | self.hair | self.lock)).any()):
                raise ValueError("待核对背景必须是独立选区，不得覆盖发区、保护区或已授权背景")
        if not (self.hair & ~self.lock).any() and (
                self.background is None or not (self.background & ~self.lock).any()):
            raise ValueError("没有可写发区，请重新确认选区与保护区")


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in ("1", "L"):
            raise ValueError(f"请提供黑白或灰度 PNG 掩膜：{path}")
        pixels = np.asarray(im.convert("L"))
    if not np.all((pixels == 0) | (pixels == 255)):
        raise ValueError(f"掩膜只能包含 0 和 255：{path}")
    return pixels == 255


def synthetic() -> Canvas:
    """独立的波纹发束夹具，不使用人物或模型。中部锁区故意横穿允许区。"""
    y, x = np.indices((240, 320))
    hair = ((x-160)/150)**2 + ((y-120)/107)**2 < 1
    lock = (y >= 112) & (y < 128)
    field = y + 22*np.sin(x/48 + y/85)
    gray = np.where(hair, 160 + 37*np.cos(field/3) + 12*np.sin(field/11), 252)
    return Canvas(np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2), hair, lock,
                  {"frame_id": "synthetic-waves", "split": "synthetic", "version": 1})


# 05 的 compare-1200 存档，只接受登记的验证帧。成员路径来自本地清单，不采用输入 JSON 内的路径。
FRAME = "m-061-01"
SPLIT_HASH = "bb4c6b83ae64edce773a4ace28eb448e13ccd031e57968bc6855509ed5e47517"
FRAME_HASH = "9ef172896b611f218a33265671ea81baae0149d839a6d22e950b69e80d4ef9d4"
ADAPTER_HASH = "0d6934394ea5c1cfa731361f6baed57080918ef21e2f1e6ef0b327ecba30242c"


def validation_frame(root: Path) -> Canvas:
    root = root.resolve(strict=True)
    run_dir = Path("outputs/fs2k-extended/compare-1200")
    frame_file = run_dir / FRAME / "fs2k-1.png"

    def read(relative: Path) -> bytes:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("输入超出指定的基线目录")
        return path.read_bytes()

    split_bytes = read(Path("data/splits/cuhk_subject_splits.json")).replace(b"\r\n", b"\n")
    if sha256(split_bytes).hexdigest() != SPLIT_HASH:
        raise ValueError("CUHK 划分校验失败")
    split = json.loads(split_bytes)
    if FRAME not in {row["subject_id"] for row in split["val"]}:
        raise ValueError("只导入验证集人物")
    run = json.loads(read(run_dir / "run.json"))
    if (run["split_sha256"] != SPLIT_HASH or FRAME not in run["ids"]
            or run["adapters"]["fs2k-1"]["sha256"] != ADAPTER_HASH
            or {"id": FRAME, "style": "fs2k-1"} in run["filtered"]):
        raise ValueError("生成记录与验证帧不匹配")
    data = read(frame_file)
    if sha256(data).hexdigest() != FRAME_HASH:
        raise ValueError("FS2K-1 画稿哈希不符")
    with Image.open(BytesIO(data)) as image:
        if image.size != (384, 480) or image.mode != "RGB":
            raise ValueError("需要 384×480 RGB 画稿")
        base = np.array(image)
    hair = Image.new("1", (384, 480))
    # 手工选区绑定这张生成稿，不复用原照片的坐标，也不是模型预测标签。
    ImageDraw.Draw(hair).polygon([
        (57, 228), (54, 184), (65, 146), (85, 113), (111, 90), (143, 77), (181, 71),
        (226, 75), (258, 85), (283, 108), (307, 145), (322, 182), (316, 237),
        (303, 236), (293, 198), (276, 167), (249, 145), (217, 140), (180, 127),
        (152, 130), (126, 140), (109, 154), (89, 185), (75, 228),
    ], fill=1)
    lock = Image.new("1", hair.size)
    ImageDraw.Draw(lock).rectangle((83, 200, 292, 276), fill=1)
    return Canvas(base, np.array(hair), np.array(lock), {
        "frame_id": FRAME, "split": "val", "split_sha256": SPLIT_HASH,
        "baseline": "07a3858f173cbf25d2ff7c23ac8462fdca292288", "file": frame_file.as_posix(),
        "bytes": len(data), "sha256": FRAME_HASH, "adapter_sha256": ADAPTER_HASH,
        "size": list(hair.size), "region_source": "manual", "usage": "local course research",
    })
