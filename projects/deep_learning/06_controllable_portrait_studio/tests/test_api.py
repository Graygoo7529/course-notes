"""单人画室 API 实测；使用合成工程，网络顾问只用替身。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from portrait_studio.adviser import ask
from portrait_studio.application import Workshop
from portrait_studio.decisions import audit
from portrait_studio.studio import Studio
if __package__:
    from .test_refinement import QUIET, paper
else:
    from test_refinement import QUIET, paper


class RoutingTest(unittest.TestCase):
    def test_decision_is_independent_and_does_not_authorize(self):
        def reply(endpoint, payload):
            self.assertEqual(endpoint, "decisions")
            self.assertNotIn("旧方案", str(payload))
            self.assertEqual(len(payload["questions"]), 8)
            answers = [{"type": "choice", "name": q["name"], "choice": q["choices"][0]["value"]}
                       for q in payload["questions"]]
            return {"answers": answers}, {"model": "gpt-6-luna", "input_tokens": 100, "output_tokens": 0}

        with patch("portrait_studio.decisions._post", side_effect=reply) as call:
            result = audit("春风里的花", "openai", "层次水彩")
            self.assertTrue(result["needs_review"])
            self.assertIn("style", result["differences"])
            for text in ("水彩，淡彩，浓彩", "暮色水彩"):
                self.assertNotIn("audit", Workshop.propose(text, decision="openai"))
            self.assertEqual(call.call_count, 1)

    def test_named_choices_and_invalid_replies(self):
        for provider in ("gemini", "jev"):
            def reply(service, endpoint, payload):
                self.assertEqual(service, provider)
                self.assertEqual("state" in payload, provider == "jev")
                self.assertEqual(len(payload["questions"]), 8)
                answers = {k: {"choice": "c0"} for k in payload["questions"]}
                return {"answers": answers, "model": payload["model"],
                        "usage": {"input_tokens": 1, "total_input_tokens": 2}}, 0.5

            with patch("portrait_studio.decisions.post_text", side_effect=reply):
                result = audit("夏日", provider, "铅笔素描")
                self.assertEqual(result["opinion"]["scope"], "提案")
            with patch("portrait_studio.decisions.post_text", return_value=({"answers": {}}, 1)):
                with self.assertRaises(RuntimeError):
                    audit("夏日", provider, "铅笔素描")
        with self.assertRaises(ValueError):
            Workshop.propose("秋天", decision="deepseek")

    def test_deepseek_only_reads_text_and_catalogue(self):
        plan = {"command": "透明水彩，淡彩", "pair": "", "id": 0, "reason": "色彩清淡"}
        reply = {"model": "deepseek-v4-pro", "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                 "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"plans": [plan]})}}]}
        with patch("portrait_studio.adviser.post_text", return_value=(reply, 1)) as service:
            result, _ = ask("deepseek", [{"text": "晨雾", "image": "私人照片"}])
            self.assertEqual(result, [plan])
            self.assertNotIn("私人照片", str(service.call_args))


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx2"), "需要 api 与 media 中的测试客户端")
class ApiTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from portrait_studio.api import create_app

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workshop = Workshop(Path(temp.name))
        self.name = "a"*32
        self.work = "/v1/works/"+self.name
        Studio.create(Path(temp.name)/self.name, paper())
        self.api = create_app(self.workshop)
        self.client = TestClient(self.api, base_url="http://127.0.0.1:8765", headers={"X-Portrait-Studio": "1"})
        self.addCleanup(self.client.close)

    def test_local_only_and_consent(self):
        url = "/v1/designs"
        for header in ({"Origin": "null"}, {"Host": "example.org"}, {"X-Portrait-Studio": ""}):
            self.assertEqual(self.client.post(url, json={"text": "水彩"}, headers=header).status_code, 403)
        self.assertEqual(self.client.get("/v1/options").headers["cache-control"], "no-store")
        self.assertEqual(self.client.get("/v1/works/invalid").status_code, 422)
        self.assertEqual(self.client.post(url, json={"text": "素描", "path": "x"}).status_code, 422)
        self.assertEqual(self.client.post("/v1/frames", json={"photo": "local"}).status_code, 415)
        self.assertEqual(self.client.post(url, json={"text": "a"*9000}).status_code, 413)
        with patch("portrait_studio.api.configured", return_value=False), patch(
                "portrait_studio.adviser.ask", side_effect=AssertionError("不能联网")):
            body = {"adviser": "gemini", "decision": "jev", "text": "像秋日的午后"}
            self.assertEqual(self.client.post(url, json=body).status_code, 403)
            self.assertEqual(self.client.post(url, json=dict(body, share_text=True)).status_code, 503)
            self.assertEqual(self.client.post(url, json=dict(body, text="漫画")).json()["source"], "rules")

    def test_same_origin_static_files_do_not_open_api(self):
        from fastapi.testclient import TestClient
        from portrait_studio.api import create_app

        with TestClient(create_app(self.workshop, serve_web=True), base_url="http://127.0.0.1:8765") as client:
            self.assertEqual(client.get("/studio/").status_code, 200)
            self.assertEqual(client.get("/studio/pyproject.toml").status_code, 404)
            self.assertEqual(client.get("/v1/options").status_code, 403)
            self.assertEqual(client.get("/studio/", headers={"Host": "example.org"}).status_code, 403)
        with self.assertRaises(ValueError):
            create_app(Workshop(Path("web/private")), serve_web=True)

    def test_design_and_frame_bound_sketch(self):
        fake_image = Image.new("RGB", (384, 480), "white")
        c = self.client
        with (patch.object(self.workshop, "prepare", return_value="same"),
              patch.object(self.workshop, "frame_image", return_value=fake_image),
              patch.object(self.workshop, "sketch", return_value=({"design": [], "review": []}, fake_image)),
              patch.object(self.workshop, "create", return_value={"filtered": True, "artwork": None}) as paint):
            def freeze():
                return c.post("/v1/frames", content=b"pixel", headers={"Content-Type": "image/png"}).json()["frame"]

            frame = freeze()
            plan = c.post("/v1/designs", json={"text": "暮色水彩"}).json()["design_id"]
            body = {"frame": frame, "design": plan}
            sketch = c.post("/v1/sketch", json=body).json()["sketch"]
            new = c.post("/v1/designs", json={"text": "多留白", "previous": plan}).json()
            self.assertEqual(new["changed"], ["paper"])
            self.assertEqual(c.post("/v1/paint", json=dict(body, sketch=sketch)).status_code, 409)
            frame2 = freeze()
            self.assertNotEqual(frame, frame2)
            self.assertEqual(c.post("/v1/release", json={"frame": frame}).status_code, 409)
            body = {"frame": frame2, "design": new["design_id"]}
            body["sketch"] = c.post("/v1/sketch", json=body).json()["sketch"]
            self.assertTrue(c.post("/v1/paint", json=body).json()["filtered"])
            self.assertEqual(c.post("/v1/paint", json=body).status_code, 409)
            self.assertEqual(paint.call_count, 1)
            self.assertEqual(c.post("/v1/release", json={"frame": frame2}).status_code, 200)
            self.assertEqual(c.post("/v1/paint", json=body).status_code, 409)

    def test_review_preview_and_reopen(self):
        c, url = self.client, self.work
        self.assertEqual(c.get("/v1/works").json()["works"], [self.name])
        before = c.get(url+"/image").content
        self.assertEqual(c.post(url+"/feedback", json={"base": True}).status_code, 422)
        review = c.post(url+"/paper", json={"base": 0}).json()
        data = dict(base=0, text=QUIET, review_id=review["review_id"])
        pending = c.post(url+"/preview", json=data).json()["candidate"]
        self.assertEqual(c.get(url+"/image").content, before)
        self.assertEqual(c.post(url+"/paper", json={"base": 0}).status_code, 409)
        self.assertEqual(c.post(url+"/preview", json=data).status_code, 409)
        token = {"candidate": pending["id"]}
        self.assertEqual(c.post(url+"/cancel", json=token).status_code, 200)
        self.assertEqual(c.post(url+"/preview", json=data).status_code, 409)
        self.assertEqual(c.get(url+"/image", params=token).status_code, 409)
        pending = c.post(url+"/preview", json=dict(base=0, text=QUIET)).json()["candidate"]
        token = {"candidate": pending["id"]}
        image = c.get(url+"/image", params=token).content
        self.assertNotEqual(image, before)
        self.assertEqual(c.post(url+"/confirm", json=token).json()["current"], 1)
        self.assertEqual(c.post(url+"/confirm", json=token).json()["current"], 1)
        self.assertEqual(c.get(url+"/image").content, image)
        self.assertEqual(c.post(url+"/undo", json={"base": 1}).json()["current"], 0)
        self.assertEqual(c.get(url+"/image").content, before)

    def test_atelier_design_suggestions_and_act_routes(self):
        c = self.client
        opts = c.get("/v1/options").json()
        self.assertIn("atelier", opts)
        self.assertGreaterEqual(len(opts["atelier"]["presets"]), 8)

        d1 = c.post("/v1/atelier/design", json={"text": "像旧书页里安静的铅笔肖像，换用古典暖米纸"}).json()
        self.assertEqual(d1["status"], "proposal")
        self.assertEqual(d1["medium"], "pencil")
        self.assertEqual(d1["design"]["paper_tint"], "warm")

        sug_c = c.post("/v1/suggestions", json={"mode": "create", "design_id": d1["design_id"]}).json()
        self.assertGreaterEqual(len(sug_c["items"]), 4)

        w_url = "/v1/atelier/works/" + self.name
        info0 = c.get(w_url).json()
        self.assertEqual(info0["current"], 0)

        sug_e = c.post("/v1/suggestions", json={"mode": "edit", "artwork": self.name}).json()
        self.assertGreaterEqual(len(sug_e["items"]), 2)

        act = c.post(w_url + "/act", json={"base": 0, "text": "背景安静一点，弱化底纹"}).json()
        self.assertEqual(act["status"], "preview")
        cand_id = act["candidate"]["id"]
        cand_png = c.get(w_url + "/layer", params={"kind": "candidate", "candidate": cand_id}).content
        self.assertTrue(cand_png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(c.post(self.work + "/confirm", json={"candidate": cand_id}).json()["current"], 1)
        self.assertEqual(c.post(self.work + "/undo", json={"base": 1}).json()["current"], 0)
