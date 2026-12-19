"""LPIPS-Alex 与 pytorch-fid 的专用 Inception。只有准备入口可下载权重。"""

from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


ASSETS = {
    "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth":
        "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth":
        "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
}
CALIBRATION = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def verify(path: Path, expected: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path.name}，请先运行 scripts/prepare_metrics.py --download")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"感知权重校验失败：{path.name}")


def prepare(root: Path, *, download: bool = False) -> None:
    import lpips

    verify(Path(lpips.__file__).parent/"weights/v0.1/alex.pth", CALIBRATION)
    for url, expected in ASSETS.items():
        path = root/"checkpoints"/url.rsplit("/", 1)[-1]
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                temp = Path(tmp)/path.name
                torch.hub.download_url_to_file(url, str(temp), hash_prefix=expected, progress=False)
                temp.rename(path)
        verify(path, expected)


def fid(real: np.ndarray, fake: np.ndarray) -> float | None:
    """无偏样本协方差。用中心化特征交叉矩阵的核范数计算平方根迹，避免小样本奇异矩阵开方。"""
    a, b = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not a.shape[1]:
        raise ValueError("FID 需要特征维相同的两个样本矩阵")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("FID 特征非有限")
    if min(len(a), len(b)) < 2:
        return None
    ma, mb = a.mean(0), b.mean(0)
    x, y = (a-ma)/np.sqrt(len(a)-1), (b-mb)/np.sqrt(len(b)-1)
    cross = np.linalg.svd(x@y.T, compute_uv=False).sum()
    value = np.square(ma-mb).sum() + np.square(x).sum() + np.square(y).sum() - 2*cross
    if not np.isfinite(value) or value < -1e-8:
        raise FloatingPointError("FID 计算异常")
    return max(0., float(value))


class Perceptual:
    def __init__(self, root: Path, device: str):
        import lpips
        from pytorch_fid.inception import InceptionV3

        prepare(root)
        # 两个库都从 Torch Hub 的 checkpoints 子目录读固定文件，不能污染或依赖用户缓存。
        previous = torch.hub.get_dir()
        try:
            torch.hub.set_dir(str(root.resolve()))
            self.lpips = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(device).eval()
            self.inception = InceptionV3([3], use_fid_inception=True).to(device).eval()
        finally:
            torch.hub.set_dir(previous)
        self.device = device

    def rgb(self, gray: torch.Tensor) -> torch.Tensor:
        """输入 N×1×H×W，像素 [0,1]。不改变有效内容的长宽。"""
        if (gray.ndim != 4 or gray.shape[1] != 1 or not torch.isfinite(gray).all()
                or gray.min() < 0 or gray.max() > 1):
            raise ValueError("需要 [0,1] 单通道图像批次")
        return gray.to(device=self.device, dtype=torch.float32).repeat(1, 3, 1, 1)

    @torch.inference_mode()
    def distance(self, a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
        if a.shape != b.shape:
            raise ValueError("LPIPS 需要同形状配对")
        values = self.lpips(self.rgb(a), self.rgb(b), normalize=True).reshape(len(a))
        if not torch.isfinite(values).all():
            raise FloatingPointError("LPIPS 非有限")
        return values.cpu().numpy()

    @torch.inference_mode()
    def features(self, batch: torch.Tensor) -> np.ndarray:
        values = self.inception(self.rgb(batch))[0].flatten(1)
        if values.shape != (len(batch), 2048) or not torch.isfinite(values).all():
            raise FloatingPointError("FID pool3 形状或数值异常")
        return values.cpu().numpy()
