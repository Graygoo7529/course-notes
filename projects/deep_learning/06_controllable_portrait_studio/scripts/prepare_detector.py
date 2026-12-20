"""显式取得 OpenCV Zoo YuNet 与原许可；不读取照片，不在推理时联网。"""

from hashlib import sha256
from urllib.request import urlopen

from portrait_studio.capture import YUNET, YUNET_SHA
from portrait_studio.stroke_io import verify


REVISION = "f12e12798e8314f7c074a6656816c048dcc95b7a"
FOLDER = f"opencv/opencv_zoo/{REVISION}/models/face_detection_yunet/"
LICENSE_SHA = "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958"


def main() -> None:
    YUNET.parent.mkdir(parents=True, exist_ok=True)
    license_path = YUNET.with_name("LICENSE")
    if not license_path.exists():
        with urlopen(f"https://raw.githubusercontent.com/{FOLDER}LICENSE", timeout=30) as response:
            license_text = response.read(8192)
        if sha256(license_text).hexdigest() != LICENSE_SHA:
            raise ValueError("未取得原始许可")
        with license_path.open("xb") as stream:
            stream.write(license_text)
    verify(license_path, LICENSE_SHA)
    if not YUNET.exists():
        with urlopen(f"https://media.githubusercontent.com/media/{FOLDER}{YUNET.name}", timeout=60) as response:
            data = response.read(1_000_000)
        if sha256(data).hexdigest() != YUNET_SHA:
            raise ValueError("YuNet 权重摘要不符")
        with YUNET.open("xb") as stream:
            stream.write(data)
    verify(YUNET, YUNET_SHA)
    print(YUNET, YUNET_SHA)


if __name__ == "__main__":
    main()
