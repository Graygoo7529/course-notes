# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright>=1.50,<2"]
# ///
"""可选浏览器验收。强制 Chromium 使用模拟设备，不访问物理摄像头。"""

import argparse
import base64
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright  # ty: ignore[import-not-found]  # 独立脚本依赖


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path, help="已安装的 Chromium 可执行文件")
    parser.add_argument("--video", type=Path, help="可选的本地 Y4M 模拟源")
    args = parser.parse_args()
    flags = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]
    if args.video:
        flags.append(f"--use-file-for-fake-video-capture={args.video.resolve(strict=True)}")
    web = Path(__file__).resolve().parents[1] / "web"
    handler = partial(SimpleHTTPRequestHandler, directory=str(web))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as playwright:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = playwright.chromium.launch(executable_path=args.chromium, args=flags)
        page = browser.new_page(viewport={"width": 980, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(8000)
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.wait_for_function("document.querySelector('#state').textContent === '示例'")
        assert page.evaluate("video.srcObject === null")
        page.click("#camera")
        page.wait_for_function("document.querySelector('#fps').textContent.length > 0")
        assert page.evaluate("stream.getAudioTracks().length === 0")
        assert page.is_hidden("#frame")
        page.evaluate("window.track = stream.getVideoTracks()[0]")
        print("pencil", page.inner_text("#fps"))
        page.get_by_role("button", name="换成彩漫", exact=True).click()
        assert page.evaluate("recipe.style === 'comic' && stream !== null")
        page.wait_for_timeout(1200)
        print("comic", page.inner_text("#fps"))
        page.click("#capture")
        assert page.evaluate("window.track.readyState === 'ended' && video.srcObject === null")
        frozen = page.evaluate("screenCanvas.toDataURL()")
        page.fill("#prompt", "换成素描，排线更密")
        page.press("#prompt", "Enter")
        assert page.evaluate("recipe.style === 'pencil' && recipe.dense")
        assert page.evaluate("screenCanvas.toDataURL()") != frozen
        page.fill("#prompt", "只改眼睛，换成木刻")
        page.press("#prompt", "Enter")
        assert page.evaluate("recipe.style === 'pencil' && recipe.dense")
        page.click("#undo")
        assert page.evaluate("screenCanvas.toDataURL()") == frozen
        page.click("[data-style='wash']")
        page.click("#capture")
        page.locator("#strip button").last.click()
        assert page.evaluate("screenCanvas.toDataURL()") == frozen
        with page.expect_download() as download:
            page.click("#download")
        assert download.value.path().read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        with page.expect_download() as raw:
            page.click("#frame")
        encoded = page.evaluate("""() => {
            const c = canvas(W,H);
            c.getContext('2d').putImageData(lastStill.pixels,0,0);
            return c.toDataURL().split(',')[1];
        }""")
        assert raw.value.path().read_bytes() == base64.b64decode(encoded)
        assert raw.value.path().read_bytes() != download.value.path().read_bytes()
        page.click("#clear")
        assert page.is_hidden("#frame")
        assert page.locator("#strip button").count() == 0
        # A permission grant arriving after cancel must not restart the camera.
        page.evaluate("""() => {
            navigator.mediaDevices.getUserMedia = () => new Promise(r => window.grant = r);
            window.late = document.createElement('canvas').captureStream(1);
        }""")
        page.click("#camera")
        page.click("#camera")
        page.evaluate("window.grant(window.late)")
        page.wait_for_function("window.late.getVideoTracks()[0].readyState === 'ended'")
        page.evaluate("""() => {
            navigator.mediaDevices.getUserMedia = async () => {
                throw new DOMException('Denied','NotAllowedError')
            };
        }""")
        page.click("#camera")
        assert page.is_visible("#notice") and page.evaluate("video.srcObject === null")
        page.set_viewport_size({"width": 375, "height": 812})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()
        server.shutdown()
        print("Camera smoke checks passed")


if __name__ == "__main__":
    main()
