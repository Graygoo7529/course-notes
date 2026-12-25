"""保留操作时间轴，只取应用窗口和视频流。"""

from hashlib import file_digest
from pathlib import Path
import subprocess

import imageio_ffmpeg

from layout import LOCAL, ROOT

VIDEO = ROOT.parents[2] / "references/演示视频.mp4"
ORIGINAL = "1640c41a09fa1edcd146a3159db857810f87290327a1948d9a51f4da760bec42"


def transcode(target: Path) -> None:
    with VIDEO.open("rb") as src:
        if file_digest(src, "sha256").hexdigest() != ORIGINAL:
            raise ValueError("录屏已变化，须重新核对窗口范围、时间点和素材来源")
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n", "-i", str(VIDEO),
        "-map", "0:v:0", "-an", "-map_metadata", "-1", "-map_chapters", "-1",
        "-vf", "crop=2800:1820:510:120,scale=1800:1170:flags=lanczos",
        "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ], check=True)


if __name__ == "__main__":
    LOCAL.mkdir(exist_ok=True)
    transcode(LOCAL / "画室.mp4")
