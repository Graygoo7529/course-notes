# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright>=1.50,<2"]
# ///
"""浏览器与虚拟摄像头全链路验收：无需物理摄像头即可验证实时预览、自然语言联动、离屏定格与画室精修。"""

import argparse
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import urllib.request

from playwright.sync_api import sync_playwright  # ty: ignore[import-not-found]


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PNG = ROOT.parent / "04_unet_face_cartoon/data/public/eileen_collins.jpg"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_chromium(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    return next((p for p in candidates if p.is_file()), None)


def _build_y4m_from_image(venv_python: Path, image_path: Path, y4m_out: Path) -> None:
    code = (
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "from portrait_studio.capture import capture\n"
        f"src = capture(Path(r'{image_path}')).image\n"
        "w, h = 480, 600\n"
        "k = max(w / src.width, h / src.height)\n"
        "resized = src.resize((round(src.width * k), round(src.height * k)), Image.Resampling.BICUBIC)\n"
        "x0, y0 = (resized.width - w) // 2, (resized.height - h) // 2\n"
        f"with open(r'{y4m_out}', 'wb') as out:\n"
        "    out.write(f'YUV4MPEG2 W{w} H{h} F15:1 Ip A1:1 C420jpeg\\n'.encode('ascii'))\n"
        "    for shift in (-2, -1, 0, 1, 2, 1, 0, -1):\n"
        "        cx = max(0, min(resized.width - w, x0 + shift))\n"
        "        frame = resized.crop((cx, y0, cx + w, y0 + h)).convert('YCbCr')\n"
        "        y, cb, cr = frame.split()\n"
        "        cb2 = cb.resize((w // 2, h // 2), Image.Resampling.BILINEAR)\n"
        "        cr2 = cr.resize((w // 2, h // 2), Image.Resampling.BILINEAR)\n"
        "        out.write(b'FRAME\\n' + y.tobytes() + cb2.tobytes() + cr2.tobytes())\n"
    )
    subprocess.run([str(venv_python), "-c", code], check=True)


def _wait_ready(port: int, timeout: float = 25.0) -> None:
    deadline = time.monotonic() + timeout
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/options",
        headers={"X-Portrait-Studio": "1", "Host": f"127.0.0.1:{port}"},
    )
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("画室后端未在预期时间内就绪")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path, help="指定 Chromium / Edge 可执行文件")
    parser.add_argument("--video", type=Path, help="可选的本地 Y4M 模拟摄像头源")
    parser.add_argument("--paint", action="store_true", help="连同真实 GPU 定格成画与画室多轮精修一并验收")
    parser.add_argument("--llm", action="store_true", help="在浏览器中实测切换在线 LLM 与独立盲审模型")
    args = parser.parse_args()

    venv_py = ROOT / ".venv/Scripts/python.exe"
    if not venv_py.is_file():
        venv_py = Path(sys.executable)

    with TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        studio_out = tmp / "studio"
        y4m = args.video
        if y4m is None and SAMPLE_PNG.is_file():
            y4m = tmp / "portrait.y4m"
            _build_y4m_from_image(venv_py, SAMPLE_PNG, y4m)

        port = _free_port()
        server = subprocess.Popen(
            [
                str(venv_py), "-m", "portrait_studio.api",
                "--root", str(studio_out),
                "--port", str(port),
                "--web",
            ],
            cwd=str(ROOT),
        )
        try:
            _wait_ready(port)
            flags = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
            if y4m is not None:
                flags.append(f"--use-file-for-fake-video-capture={y4m.resolve(strict=True)}")

            exe = _find_chromium(args.chromium)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=str(exe) if exe else None, args=flags)
                page = browser.new_page(viewport={"width": 1140, "height": 860})
                errors: list[str] = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.set_default_timeout(45000)

                page.goto(f"http://127.0.0.1:{port}/studio/")
                page.wait_for_function("document.querySelectorAll('#style-strip button').length === 8")
                page.wait_for_function("document.querySelectorAll('#create-bubbles .inspire-chip').length === 5")
                page.wait_for_function("document.querySelector('#create-veil').hidden")
                assert page.evaluate(
                    "document.querySelector('#style-strip').scrollWidth <= document.querySelector('#style-strip').clientWidth"
                )
                assert page.evaluate(
                    "[...document.querySelectorAll('#create-bubbles .chip-tag')].every(el => el.textContent.trim().length === 2)"
                )
                assert page.evaluate("document.querySelector('#btn-delay').hidden")
                assert page.evaluate("document.querySelector('#video').srcObject === null")

                # 0. 检查模型浮层（配置 .env 时默认选中 OpenAI）与气泡角标填入交互
                page.click("#btn-models")
                assert page.is_visible("#model-popover")
                if (ROOT / ".env").is_file():
                    assert page.evaluate("!document.querySelector(\"#select-adviser option[value='openai']\").disabled")
                    assert page.evaluate("document.querySelector('#select-adviser').value === 'openai'")
                    assert page.evaluate("!document.querySelector(\"#select-adviser option[value='gemini']\").disabled")
                    assert page.evaluate("!document.querySelector(\"#select-decision option[value='jev']\").disabled")
                    if not args.llm:
                        page.select_option("#select-adviser", "qwen")
                if args.llm:
                    page.set_default_timeout(60000)
                    page.select_option("#select-adviser", "openai")
                    page.select_option("#select-decision", "jev")
                    assert page.evaluate("!document.querySelector('#model-active-dot').hidden")
                    page.keyboard.press("Escape")
                    page.fill("#create-input", "冬日清晨一样清冽安静的画面，带着一点雾蓝与留白")
                    page.press("#create-input", "Enter")
                    page.wait_for_function("document.querySelector('#design-source').textContent === 'OpenAI'")
                    assert page.evaluate("!document.querySelector('#audit-flag').hidden")
                    page.click("#btn-models")
                    page.select_option("#select-adviser", "qwen")
                    page.select_option("#select-decision", "off")
                    page.set_default_timeout(20000)
                page.keyboard.press("Escape")
                assert page.evaluate("document.querySelector('#model-popover').hidden")

                # 验证气泡右上角 ↗ 填入输入框微调不直接提交，且点击气泡后整组气泡保持稳定不跳变
                initial_bubbles = page.evaluate(
                    "[...document.querySelectorAll('#create-bubbles .chip-text')].map(el => el.textContent)"
                )
                page.click("#create-bubbles .inspire-chip .chip-fill")
                assert page.evaluate("document.querySelector('#create-input').value.length >= 6")
                page.fill("#create-input", "")
                page.click("#create-bubbles .inspire-chip")
                page.wait_for_function("document.querySelector('#design-card').dataset.loading === 'false'")
                after_click_bubbles = page.evaluate(
                    "[...document.querySelectorAll('#create-bubbles .chip-text')].map(el => el.textContent)"
                )
                assert after_click_bubbles == initial_bubbles
                assert page.evaluate(
                    "document.querySelector('#create-bubbles .inspire-chip').dataset.active === 'true'"
                )

                # 1. 开启虚拟摄像头，确认无音频轨道、3 秒延时快门可启停与取消、原画面 ⇄ 风格预览可双向秒切
                page.click("#btn-camera")
                page.wait_for_function("document.querySelector('#create-badge').textContent === '实时取景'")
                assert page.evaluate("document.querySelector('#video').srcObject.getAudioTracks().length === 0")
                assert page.evaluate("!document.querySelector('#btn-delay').hidden")
                page.click("#btn-delay")
                assert page.evaluate("document.querySelector('#btn-delay').getAttribute('aria-pressed') === 'true'")
                page.click("#btn-paint")
                page.wait_for_function("!document.querySelector('#countdown-overlay').hidden")
                assert page.evaluate("document.querySelector('#countdown-num').textContent === '3'")
                page.click("#btn-paint")
                assert page.evaluate("document.querySelector('#countdown-overlay').hidden")
                page.click("#btn-delay")
                assert page.evaluate("document.querySelector('#btn-delay').getAttribute('aria-pressed') === 'false'")
                page.click("#btn-orig-toggle")
                assert page.evaluate(
                    "document.querySelector('#btn-orig-toggle').getAttribute('aria-pressed') === 'true'"
                )
                page.click("#design-card")
                assert page.evaluate(
                    "document.querySelector('#btn-orig-toggle').getAttribute('aria-pressed') === 'false'"
                )

                # 2. 自然语言驱动实时风格预览（先定在清雅素描，再依次切松绿水彩 -> 抽象秋日意境 -> 古典暖纸素描）
                page.click("#style-strip button[data-id='sketch_artist']")
                page.wait_for_function("document.querySelector('#design-title').textContent === '清雅画师素描'")
                before_canvas = page.evaluate("document.querySelector('#preview-canvas').toDataURL()")
                page.fill("#create-input", "雨后森林般清透的松绿水彩，笔触松弛多留白")
                page.press("#create-input", "Enter")
                page.wait_for_function(
                    "document.querySelector('#design-card').dataset.loading === 'false' && "
                    "document.querySelector('#design-title').textContent !== '清雅画师素描'"
                )
                after_color_canvas = page.evaluate("document.querySelector('#preview-canvas').toDataURL()")
                assert after_color_canvas != before_canvas
                prev_title = page.evaluate("document.querySelector('#design-title').textContent")

                page.fill("#create-input", "一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳")
                page.press("#create-input", "Enter")
                page.wait_for_function(
                    "prev => document.querySelector('#design-card').dataset.loading === 'false' && "
                    "document.querySelector('#design-title').textContent !== prev",
                    arg=prev_title,
                )

                page.fill("#create-input", "像旧书页里安静的铅笔肖像，换用古典暖米纸")
                page.press("#create-input", "Enter")
                page.wait_for_function(
                    "document.querySelector('#design-card').dataset.loading === 'false' && "
                    "['素描', '铅笔', '擦笔', '速写', '暖米'].some(k => "
                    "document.querySelector('#design-title').textContent.includes(k))"
                )

                # 3. 切换主题（暖纸 -> 玄石 -> 星夜 -> 暖纸）
                page.click("#btn-theme")
                assert page.evaluate("document.documentElement.dataset.theme === 'stone'")
                page.click("#btn-theme")
                assert page.evaluate("document.documentElement.dataset.theme === 'luminous'")
                page.click("#btn-theme")
                assert page.evaluate("document.documentElement.dataset.theme === 'paper'")

                # 4. 可选完整 GPU 定格成画与画室多轮连续精修验收
                if args.paint and y4m is not None:
                    page.set_default_timeout(120000)
                    page.click("#btn-paint")
                    page.wait_for_function(
                        "!document.querySelector('#view-edit').hidden && document.querySelector('#edit-veil').hidden"
                    )
                    assert page.evaluate("document.querySelector('#video').srcObject === null")
                    page.wait_for_function("document.querySelectorAll('#edit-bubbles .inspire-chip').length >= 3")
                    assert page.evaluate(
                        "[...document.querySelectorAll('#edit-bubbles .chip-tag')].every(el => el.textContent.trim().length === 2)"
                    )

                    page.fill("#edit-input", "顺着发束添一层细腻的铅笔排线")
                    page.press("#edit-input", "Enter")
                    page.wait_for_function(
                        "!document.querySelector('#decision-bar').hidden && document.querySelector('#edit-veil').hidden"
                    )
                    assert page.is_visible("#split-line")
                    page.click("#btn-confirm-edit")
                    page.wait_for_function(
                        "document.querySelector('#edit-version-pill').textContent === 'V1' && "
                        "document.querySelector('#edit-veil').hidden"
                    )

                    page.fill("#edit-input", "把刚才这些发丝画细 35%，保持间距不变")
                    page.press("#edit-input", "Enter")
                    page.wait_for_function(
                        "!document.querySelector('#decision-bar').hidden && document.querySelector('#edit-veil').hidden"
                    )
                    page.click("#btn-confirm-edit")
                    page.wait_for_function(
                        "document.querySelector('#edit-version-pill').textContent === 'V2' && "
                        "document.querySelector('#edit-veil').hidden"
                    )

                    page.click("#btn-undo")
                    page.wait_for_function("document.querySelector('#edit-version-pill').textContent === 'V1'")
                    page.wait_for_function("document.querySelector('#edit-veil').hidden")

                    # 按住对比原照与松手恢复
                    hold_box = page.locator("#btn-hold-orig").bounding_box()
                    assert hold_box is not None
                    page.mouse.move(hold_box["x"] + hold_box["width"] / 2, hold_box["y"] + hold_box["height"] / 2)
                    page.mouse.down()
                    assert page.evaluate("document.querySelector('#edit-version-pill').textContent === '原照对照'")
                    page.mouse.up()
                    assert page.evaluate("document.querySelector('#edit-version-pill').textContent === 'V1'")

                    # 作品集抽屉打开、缩略图渐显就绪与 Escape 关闭
                    page.click("#btn-works")
                    page.wait_for_function("!document.querySelector('#works-drawer').hidden")
                    page.wait_for_function(
                        "document.querySelector('#works-grid .work-thumb-wrap')?.dataset.ready === 'true'"
                    )
                    page.keyboard.press("Escape")
                    assert page.evaluate("document.querySelector('#works-drawer').hidden")

                    with page.expect_download() as dl:
                        page.click("#btn-save")
                    assert dl.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

                    page.click("#tab-create")
                    page.wait_for_function("!document.querySelector('#view-create').hidden")

                # 5. 迟到权限授予在用户取消后必须立即停轨
                if page.evaluate("document.querySelector('#video').srcObject !== null"):
                    page.click("#btn-camera")
                page.evaluate("""() => {
                    navigator.mediaDevices.getUserMedia = () => new Promise(r => window.__grant = r);
                    window.__late = document.createElement('canvas').captureStream(1);
                }""")
                page.click("#btn-camera")
                page.click("#btn-camera")
                page.evaluate("window.__grant(window.__late)")
                page.wait_for_function("window.__late.getVideoTracks()[0].readyState === 'ended'")

                # 6. 无摄像头设备时温和降级
                page.evaluate("""() => {
                    navigator.mediaDevices.getUserMedia = async () => {
                        throw new DOMException('No camera', 'NotFoundError');
                    };
                }""")
                page.click("#btn-camera")
                page.wait_for_function("!document.querySelector('#toast').hidden")
                assert page.evaluate("document.querySelector('#video').srcObject === null")

                # 7. 窄屏移动端无横向溢出
                page.set_viewport_size({"width": 375, "height": 812})
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                assert not errors, errors
                browser.close()
            print("Virtual camera & studio frontend verification passed!")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
