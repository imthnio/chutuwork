import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from webui import gem_backend, gem_setup, gem_worker
from webui.app import AppState, create_app


class GemTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)

    def test_skip(self):
        with patch("webui.gem_setup.engine") as engine:
            self.assertFalse(self.client.get("/api/gem/status").json()["ready"])
            self.assertEqual(
                self.client.post("/api/gem/start", json={"prompt": "cat"}).status_code,
                409,
            )
            self.assertFalse((self.root / "extensions/gem-comfy").exists())
            self.assertEqual(self.client.get("/gem.js").status_code, 200)
            self.assertIn("安装 Anima-Gem", self.client.get("/").text)
            engine.assert_not_called()

    def test_install_is_opt_in(self):
        with patch.object(AppState, "run_worker") as worker:
            self.assertEqual(self.client.post("/api/gem/install").status_code, 200)
            worker.assert_called_once()
            self.assertEqual(self.client.post("/api/gem/install").status_code, 409)
            status = self.client.get("/api/gem/status").json()
            self.assertTrue(status["busy"])
            self.assertEqual(status["mode"], "install")

    def test_shared_reuse_and_repair(self):
        src = self.root / "sd-models/anima/a.safetensors"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"abc")
        local = self.root / "sd-models/anima-gem"
        entry = ("vae", src.name, 3, hashlib.sha256(b"abc").hexdigest())
        with patch.object(gem_setup, "download") as fetch:
            gem_setup.prepare_asset(self.root, local, entry)
            target = local / "vae" / src.name
            self.assertTrue(target.samefile(src))
            gem_setup.prepare_asset(self.root, local, entry)
            fetch.assert_not_called()
            src.write_bytes(b"bad")
            gem_setup.prepare_asset(self.root, local, entry)
            fetch.assert_called_once()
            self.assertEqual(src.read_bytes(), b"bad")
            target.write_bytes(b"old")
            with self.assertRaises(RuntimeError):
                gem_setup.prepare_asset(self.root, local, entry)
            self.assertEqual(target.read_bytes(), b"old")

    def test_beginner_defaults_are_consistent(self):
        job = gem_backend.Job(prompt="1girl, solo")
        self.assertEqual(
            (job.size, job.steps, job.cfg, job.count, job.weight, job.denoise, job.upscale),
            ("1344x768", 28, 4.0, 2, 0.65, 0.5, 1),
        )
        training = gem_backend.Training(name="hero", trigger="sora", images=["x"])
        self.assertEqual((training.steps, training.resolution, training.rank, training.lr), (240, 768, 8, 0.0001))
        html = self.client.get("/").text
        for pattern in (
            r'id="gemCfg" type="number" step="0.1" min="1" max="10" value="4\.0"',
            r'id="gemSteps" type="number" min="8" max="50" value="28"',
            r'id="gemWeight" type="number" min="0\.05" max="1\.5" step="0\.05" value="0\.65"',
            r'<input type="range" min="0\.1" max="1" step="0\.05" id="gemDenoise" value="0\.5">',
            r'<option value="1344x768" selected>',
            r'id="gemUpscale">\s*<option value="1" selected>',
            r'id="gemCount">\s*<option value="1">1 张</option>\s*<option value="2" selected>',
            r'id="gemTrainSteps" type="number" value="240"',
            r'<option value="768" selected>',
            r'id="gemRank">\s*<option>4</option>\s*<option selected>8</option>',
            r'id="gemLR"[^>]*value="0\.0001"',
        ):
            self.assertRegex(html, pattern)
        script = self.client.get("/gem.js").text
        self.assertIn("masterpiece, best quality, score_7, safe, anime illustration, delicate thin lineart", script)
        self.assertIn("score_1, score_2, score_3, artist name", script)
        self.assertNotIn("sketch, lineart,", script)
        workflow = json.loads((Path(gem_setup.__file__).parent / "gem_workflow.json").read_text())
        sampler = next(node for node in workflow["nodes"] if node["id"] == 7)["widgets_values"]
        self.assertEqual((sampler[2], sampler[3], sampler[4], sampler[5]), (28, 4.0, "euler", "sgm_uniform"))
        # 只勾画质词不会覆盖官方推荐负向词；后端、页面脚本和工作流保持同一份默认值。
        self.assertEqual(
            job.negative,
            "worst quality, low quality, score_1, score_2, score_3, artist name, "
            "blurry, jpeg artifacts, chromatic aberration, watermark, signature, text, "
            "sketch, monochrome, greyscale, unfinished, draft, flat white background, "
            "thick outlines, heavy lineart, bold lines, dark outlines, comic outlines, "
            "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, "
            "bad hands, extra fingers, fused fingers, missing fingers, mutated hands, "
            "deformed eyes",
        )
        self.assertIn(f'el("Neg").value="{job.negative}"', script)
        for node_id in (4, 5):
            node = next(node for node in workflow["nodes"] if node["id"] == node_id)
            expected = "score_7, safe" if node_id == 4 else "score_1, score_2, score_3, artist name"
            self.assertIn(expected, node["widgets_values"][0])
        negative = next(node for node in workflow["nodes"] if node["id"] == 5)["widgets_values"][0]
        self.assertEqual(negative, job.negative)

    def test_legacy_png_settings_are_reusable(self):
        output = self.root / "output/Anima-Gem"
        output.mkdir(parents=True)
        graph = json.loads((Path(gem_setup.__file__).parent / "gem_workflow.json").read_text())
        info = PngImagePlugin.PngInfo()
        info.add_text("workflow", json.dumps(graph))
        name = "studio-0123456789abcdef_00001_.png"
        Image.new("RGB", (8, 8), "blue").save(output / name, pnginfo=info)
        with patch("webui.gem_backend.configured", return_value={"comfy": str(self.root)}):
            row = self.client.get("/api/gem/settings/" + name).json()
        self.assertEqual(
            (row["Size"], row["Steps"], row["Cfg"], row["Upscale"], row["hadReference"]),
            ("1024x1024", 28, 4.0, "1", False),
        )

    def test_bad_inputs(self):
        with patch(
            "webui.gem_backend.configured", return_value={"comfy": str(self.root)}
        ):
            for job in [
                {"prompt": " "},
                {"prompt": "a", "size": "256x256"},
                {"prompt": "x", "steps": 400},
                {"prompt": "x", "denoise": 0},
            ]:
                self.assertEqual(
                    self.client.post("/api/gem/start", json=job).status_code, 422
                )
            self.assertEqual(
                self.client.post(
                    "/api/gem/start", json={"prompt": "x", "reference": "../x"}
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.post(
                    "/api/gem/start", json={"prompt": "x", "lora": "../x"}
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.post(
                    "/api/gem/train",
                    json={"name": "../foo", "trigger": "cat", "images": ["x"]},
                ).status_code,
                422,
            )
            self.assertEqual(
                self.client.post("/api/gem/upload", json={"data": "abc"}).status_code,
                422,
            )

    def test_caption_alignment_and_trigger(self):
        job = {"trigger": "cat", "captions": ["女生微笑", "", "背面", "女生微笑"]}
        calls = []
        def encode(text):
            calls.append(text)
            return [text]
        self.assertEqual(gem_worker.training_conditions(job, encode),
                         [["cat, 女生微笑"], ["cat"], ["cat, 背面"], ["cat, 女生微笑"]])
        self.assertEqual(calls, ["cat, 女生微笑", "cat", "cat, 背面"])
        for captions in ([], ["", ""], ["cat", "cat"]):
            self.assertEqual(gem_worker.training_conditions(dict(job, captions=captions), encode), [["cat"]])
        for bad in (["x", "y"], ["x" * 501]):
            payload = {"name": "test", "trigger": "cat", "images": ["x"], "captions": bad}
            self.assertEqual(self.client.post("/api/gem/train", json=payload).status_code, 422)

    @patch("webui.gem_backend.configured", return_value={"comfy": "test"})
    def test_upload_cleanup_is_limited_to_managed_files(self, _configured):
        folder = self.root / "config/gem-inputs"
        folder.mkdir()
        owned = folder / ("a" * 32 + ".jpg")
        personal = folder / "personal.jpg"
        for path in (owned, personal):
            path.touch()
            os.utime(path, (0, 0))
        buf = io.BytesIO()
        Image.new("RGB", (64, 64)).save(buf, "PNG")
        data = {"data": base64.b64encode(buf.getvalue()).decode()}
        url = "/api/gem/upload"
        with patch.object(gem_backend, "INPUT_QUOTA", 1):
            self.assertEqual(self.client.post(url, json=data).status_code, 413)
        self.assertEqual(list(folder.iterdir()), [personal])
        plan = self.client.post("/api/uninstall/preview", json={"model": "gem"}).json()
        self.assertNotIn("临时参考图", plan["groups"])
        other = folder.rename(self.root / "outside")
        folder.symlink_to(other)
        self.assertEqual(self.client.post(url, json=data).status_code, 409)
        self.assertEqual(list(other.iterdir()), [other / personal.name])

    @patch("webui.gem_backend.configured", return_value={"comfy": "test"})
    def test_invalid_second_reference_cleans_temp_upload(self, _configured):
        folder = self.root / "config/gem-inputs"
        folder.mkdir()
        first = folder / ("a" * 32 + ".jpg")
        first.write_bytes(b"jpg")
        response = self.client.post(
            "/api/gem/start",
            json={
                "prompt": "x",
                "ref_engine": "snapref",
                "reference": first.name,
                "reference_2": "b" * 32 + ".jpg",
            },
        )
        self.assertEqual(response.status_code, 404)
        self.assertFalse(first.exists())

    def test_upload_and_training(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "orange").save(buf, "PNG")
        with (
            patch(
                "webui.gem_backend.configured", return_value={"comfy": str(self.root)}
            ),
            patch.object(AppState, "run_worker") as run,
        ):
            key = self.client.post(
                "/api/gem/upload",
                json={"data": base64.b64encode(buf.getvalue()).decode()},
            ).json()["id"]
            self.assertTrue((self.root / "config/gem-inputs" / key).is_file())
            data = {"name": "skycat", "trigger": "cat", "images": [key], "steps": 2}
            self.assertEqual(
                self.client.post("/api/gem/train", json=data).status_code, 200
            )
            self.assertEqual(run.call_args.args[0], "gem")
            self.assertEqual(
                self.client.post("/api/gem/start", json={"prompt": "x"}).status_code,
                409,
            )

    def test_workflow_connections(self):
        graph = json.loads(
            (Path(gem_setup.__file__).parent / "gem_workflow.json").read_text()
        )
        by_id = {node["id"]: node for node in graph["nodes"]}
        for i, (_, name, _, _) in enumerate(gem_setup.FILES, 1):
            self.assertEqual(by_id[i]["widgets_values"][0], name)
        for link, origin, slot, target, index, kind in graph["links"]:
            self.assertIn(link, by_id[origin]["outputs"][slot]["links"])
            self.assertEqual(by_id[target]["inputs"][index]["type"], kind)
            self.assertEqual(by_id[target]["inputs"][index]["link"], link)

    def test_autodl_public_models(self):
        src = (
            self.root
            / "public/circlestone-labs/Anima/split_files/vae/qwen_image_vae.safetensors"
        )
        src.parent.mkdir(parents=True)
        src.write_bytes(b"vae")
        models = self.root / "sd-models/anima-gem"
        entry = ("vae", src.name, 3, hashlib.sha256(b"vae").hexdigest())
        with (
            patch.object(gem_setup, "AUTODL", self.root / "public"),
            patch.object(gem_setup, "download") as fetch,
        ):
            gem_setup.prepare_asset(self.root, models, entry)
            self.assertTrue((models / "vae" / src.name).samefile(src))
            fetch.assert_not_called()

    def test_segmented_download_integrity(self):
        dest = self.root / "model.safetensors"
        digest = hashlib.sha256(b"gem").hexdigest()
        partial = dest.with_suffix(".aria.part")
        partial.write_bytes(b"gem")
        self.assertTrue(gem_setup.segmented(dest, "unused", 3, digest))
        self.assertEqual(dest.read_bytes(), b"gem")
        self.assertFalse(partial.exists())

    def test_private_model_dir(self):
        src = self.root / "private/vae/example.safetensors"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"vae")
        entry = ("vae", src.name, 3, hashlib.sha256(b"vae").hexdigest())
        with (
            patch.dict("os.environ", {"GEM_MODEL_DIR": str(src.parent.parent)}),
            patch.object(gem_setup, "download") as fetch,
        ):
            gem_setup.prepare_asset(self.root, self.root / "managed", entry)
            self.assertTrue((self.root / "managed/vae" / src.name).samefile(src))
            fetch.assert_not_called()

    def test_manage_images(self):
        import zipfile

        output = self.root / "output/Anima-Gem"
        output.mkdir(parents=True)
        name = "studio-0123456789abcdef_00001_.png"
        sample = output / name
        Image.new("RGB", (8, 8), "blue").save(sample)
        other = output / "unrelated.png"
        other.write_bytes(b"keep")
        with patch(
            "webui.gem_backend.configured", return_value={"comfy": str(self.root)}
        ):
            url = "/api/gem/images/"
            self.assertEqual(self.client.get("/api/gem/settings/" + name).status_code, 422)
            self.assertEqual(
                self.client.get("/api/gem/status?all_images=true").json()["images"],
                [name],
            )
            self.assertEqual(
                self.client.post(
                    url + "rename", json={"old_name": name, "new_name": "../x"}
                ).status_code,
                422,
            )
            renamed = self.client.post(
                url + "rename", json={"old_name": name, "new_name": "星空"}
            ).json()["name"]
            self.assertTrue(renamed.startswith("星空--"))
            selected = {"filenames": [renamed]}
            response = self.client.post(url + "zip", json=selected)
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                self.assertEqual(archive.namelist(), [renamed])
            self.assertEqual(
                self.client.post(
                    url + "batch_delete", json={"filenames": [renamed, other.name]}
                ).status_code,
                404,
            )
            self.assertTrue((output / renamed).exists())
            self.assertEqual(
                self.client.post(url + "batch_delete", json=selected).json()["deleted"],
                1,
            )
            self.assertFalse((output / renamed).exists())
            self.assertEqual(other.read_bytes(), b"keep")

    def test_navigation(self):
        html = self.client.get("/").text
        self.assertIn("<title>出图工作台</title>", html)
        nav = html.split('<nav role="tablist"')[1].split("</nav>")[0]
        self.assertEqual(nav.count('role="tab"'), 5)
        self.assertIn('id="tabBtnAudio"', nav)
        self.assertNotIn("tabBtnGen", nav)
        self.assertIn('id="kreaModes"', html)
        self.assertNotIn('id="genGallery"', html)
        self.assertIn('id="mgrImgGallery"', html)
        self.assertIn('id="installPercent"', html)
