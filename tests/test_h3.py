import base64
import io
import json
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from webui import gem_setup
from webui import h3_backend as h3
from webui.app import AppState, create_app


class H3Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "blue").save(buf, "PNG")
        self.job = {"prompt": "转身", "images": [base64.b64encode(buf.getvalue()).decode()]}

    def file(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0123456789")
        return path

    def preview(self, model, **kwargs):
        data = dict(model=model, **kwargs)
        response = self.client.post("/api/uninstall/preview", json=data)
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        return dict(data, token=report["token"], confirm="卸载"+report["name"])

    def remove(self, data, code=200):
        response = self.client.post("/api/uninstall/confirm", json=data)
        self.assertEqual(response.status_code, code, response.text)

    def test_new_install_is_opt_in(self):
        with patch("webui.gem_setup.engine") as engine:
            self.assertTrue(self.client.get("/api/h3/status").json()["disabled"])
            self.assertFalse(self.client.get("/api/gem/status").json()["ready"])
            self.assertEqual(self.client.post("/api/h3/start", json=self.job).status_code, 409)
            self.assertFalse(any(m["present"] for m in self.client.get("/api/uninstall/models").json()))
            engine.assert_not_called()
        html = self.client.get("/").text
        self.assertIn('type="number" id="h3Duration" min="5"', html)
        self.assertIn('id="modelManager"', html.split('id="paneFiles"')[1])
        self.assertNotIn('id="removeModelBtn"', html)
        self.assertEqual(self.client.get("/h3.js").status_code, 200)

    def test_reference_video_lifecycle(self):
        url = "/api/h3/upload_ref_video?filename=test.mp4"
        folder = self.root / "config/h3-refs"
        data = b"\x00\x00\x00\x18ftypisom" + bytes(1024)
        self.assertEqual(self.client.post(url, content=bytes(1024)).status_code, 422)
        self.assertEqual(list(folder.iterdir()), [])
        key = self.client.post(url, content=data).json()["id"]
        self.assertEqual((folder / key).read_bytes(), data)
        with patch.object(h3, "REF_QUOTA", len(data)):
            self.assertEqual(self.client.post(url, content=data).status_code, 413)
        self.assertEqual(self.client.get("/api/update-status").status_code, 204)
        self.assertEqual(self.client.delete("/api/h3/ref_video/" + key).status_code, 200)
        self.assertFalse((folder / key).exists())
        key = self.client.post(url, content=data).json()["id"]
        other = self.file("config/h3-refs/ref-unrelated.mp4")
        self.remove(self.preview("h3"))
        self.assertFalse((folder / key).exists())
        self.assertTrue(other.is_file())

    def test_reference_folder_cannot_be_a_link(self):
        (self.root / "config/h3-refs").symlink_to(self.root)
        self.assertEqual(self.client.post("/api/h3/upload_ref_video", content=bytes(1024)).status_code, 409)

    def test_references_and_duration(self):
        self.assertEqual(h3.frame_count(5), 124)
        self.assertEqual(h3.frame_count(8), 192)
        for t in (5, 5.4, 6.1, 13, 15):
            frames = h3.frame_count(t)
            self.assertEqual(frames % 17, 5)
            self.assertGreaterEqual(frames, 124)
            self.assertLessEqual(abs(frames / 24 - t), 8.5/24)
        job = h3.Job(**dict(self.job, images=self.job["images"]*2))
        self.assertIn("<Picture 1>、<Picture 2>", h3.prompt(job))
        for params in ({"duration":4.9}, {"duration":16}, {"prompt":""}, {"images":["x"]*4}):
            self.assertEqual(self.client.post("/api/h3/start",json=dict(self.job, **params)).status_code,422)

    def test_beginner_video_and_training_defaults(self):
        from webui import h3_training, h3_worker

        job = h3.Job(prompt="测试")
        self.assertEqual(
            (job.size, job.hold, job.duration, job.steps, job.anime, job.audio, job.weight),
            ("640x352", 3, 5, 20, True, True, 0.8),
        )
        self.assertEqual((job.first_frame, job.last_frame), ("", ""))
        training = h3.Training(name="hero", trigger="sora", images=["a", "b"])
        self.assertEqual(
            (training.steps, training.rank, training.resolution, training.lr, training.task),
            (100, 16, 384, 0.0001, "t2va"),
        )
        self.assertEqual(h3_worker.SCHEDULER, "beta")
        source = Path(h3_training.__file__).read_text(encoding="utf-8")
        self.assertIn('"--optimizer_type", "adamw8bit"', source)
        self.assertIn('"--blocks_to_swap", "48"', source)
        html = self.client.get("/").text
        self.assertIn('id="h3Duration" min="5" max="15"', html)

    def test_keyframe_prompt_modes(self):
        both = h3.Job(prompt="少女回头微笑", first_frame=self.job["images"][0], last_frame=self.job["images"][0])
        text = h3.prompt(both)
        self.assertIn("以第一帧为起始画面、最后一帧为结束画面", text)
        self.assertIn("少女回头微笑", text)
        self.assertNotIn("<Picture", text)
        first = h3.prompt(h3.Job(prompt="转身", first_frame=self.job["images"][0], anime=False))
        self.assertTrue(first.startswith("以第一帧作为起始画面"))
        self.assertNotIn("日式二维手绘动画", first)
        last = h3.prompt(h3.Job(prompt="走来", last_frame=self.job["images"][0]))
        self.assertIn("以最后一帧作为结束画面", last)
        self.assertIn("日式二维手绘动画", last)
        # Ref images still use the original Ref2VA prompt when no keyframe is present.
        self.assertIn("<Picture 1>", h3.prompt(h3.Job(prompt="转身", images=self.job["images"])))

    @patch("webui.h3_backend.engine", return_value=("comfy", "python"))
    @patch("webui.h3_backend.models", return_value={k: k for k in h3.FILES})
    @patch.object(AppState, "run_worker")
    def test_keyframe_validation(self, worker, *_):
        self.file("config/h3.enabled")
        frame = self.job["images"][0]
        url = "/api/h3/start"
        base = {"prompt": "从白天到夜晚", "size": "640x352"}
        self.assertEqual(self.client.post(url, json=dict(base, first_frame=frame, images=[frame])).status_code, 422)
        self.assertEqual(self.client.post(url, json=dict(base, last_frame=frame, ref_video="ref-0123456789abcdef.mp4")).status_code, 422)
        self.assertEqual(self.client.post(url, json=dict(base, first_frame="not-base64")).status_code, 422)
        self.assertEqual(self.client.post(url, json=dict(base, first_frame=frame)).status_code, 200)
        worker.assert_called_once()
        self.assertEqual(self.client.post("/api/h3/start", json=dict(base, last_frame=frame)).status_code, 409)

    @patch("webui.h3_backend.engine", return_value=("comfy", "python"))
    @patch("webui.h3_backend.models", return_value={k: k for k in h3.FILES})
    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_keyframe_job_parameters_and_worker_branch(self, *_):
        from webui import h3_worker
        self.file("config/h3.enabled")
        frame = self.job["images"][0]
        jobs = []

        def capture(kind, cmd, env):
            job = json.loads(Path(cmd[-1]).read_text())
            job["_frames_exist"] = [Path(job[key]).is_file() for key in ("first_frame", "last_frame") if job.get(key)]
            jobs.append(job)

        with patch.object(AppState, "launch", side_effect=capture):
            for extra in ({"first_frame": frame, "last_frame": frame}, {"first_frame": frame}):
                with closing(TestClient(create_app(self.root))) as client:
                    result = client.post("/api/h3/start", json=dict(prompt="白天到夜晚", size="640x352", **extra))
                    self.assertEqual(result.status_code, 200, result.text)
                job = jobs[-1]
                self.assertEqual(job["images"], [])
                self.assertEqual(job["_frames_exist"], [True] * (2 if len(extra) == 2 else 1))
                self.assertTrue(job["first_frame"].endswith("first_frame.png"))
                self.assertTrue(job["text"].startswith(("日式二维手绘动画", "以第一帧")))
                self.assertNotIn("<Picture", job["text"])
                self.assertNotIn("data:image", json.dumps({k: v for k, v in job.items() if k not in {"first_frame", "last_frame", "text"}}))
        source = Path(h3_worker.__file__).read_text(encoding="utf-8")
        self.assertIn("MiniMaxH3ImageToVideo.execute", source)
        self.assertIn("first_frame=first_frame, last_frame=last_frame", source)
        self.assertIn("MiniMaxH3ReferenceToVideo.execute", source)

    @patch("webui.h3_backend.engine", return_value=("comfy","python"))
    @patch("webui.h3_backend.models", return_value={k:k for k in h3.FILES})
    @patch.object(AppState,"run_worker")
    def test_isolation(self, worker, *_):
        self.file("config/h3.enabled")
        for change, code in [({"ref_video": "missing.mp4"}, 404), ({"lora": "../x"}, 404),
                             ({"images": ["bad"]}, 422), ({"size": "10x10"}, 422), ({}, 200)]:
            response = self.client.post("/api/h3/start", json=dict(self.job, **change))
            self.assertEqual(response.status_code, code)
        worker.assert_called_once()
        self.assertTrue(self.client.get("/api/gem/status").json()["busy"])
        self.assertEqual(self.client.post("/api/gem/install").status_code,409)
        self.assertEqual(self.client.post("/api/uninstall/preview",json={"model":"gem"}).status_code,409)
        self.assertEqual(self.client.post("/api/h3/stop").status_code,200)

    @patch("webui.h3_backend.engine", return_value=("comfy","python"))
    @patch("webui.h3_backend.models", return_value={k:k for k in h3.FILES})
    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_video_without_reference(self, *_):
        self.file("config/h3.enabled")
        lora = self.file("output_h3_loras/hero.safetensors")
        jobs = []

        def capture(kind, cmd, env):
            jobs.append(json.loads(Path(cmd[-1]).read_text()))

        for extra in ({}, {"images": [], "lora": lora.name, "anime": False}):
            with self.subTest(extra=extra), patch.object(AppState, "launch", side_effect=capture):
                with closing(TestClient(create_app(self.root))) as client:
                    result = client.post("/api/h3/start", json=dict(prompt="  海边日落  ", **extra))
                    self.assertEqual(result.status_code, 200, result.text)
                job = jobs[-1]
                self.assertEqual(job["images"], [])
                self.assertNotIn("<Picture", job["text"])
                self.assertNotIn("设定图", job["text"])
                if extra:
                    self.assertEqual(job["lora"], str(lora.resolve()))
                    self.assertEqual(job["text"], "海边日落")
                else:
                    self.assertTrue(job["text"].startswith("日式二维手绘动画"))
                    self.assertTrue(job["text"].endswith("海边日落"))

    def test_safari(self):
        name = "h3-1234567890abcdef.mp4"
        path = self.file("output_h3/"+name)
        url = "/api/h3/video/"+name
        for byte_range, data in [("0-1",b"01"),("5-",b"56789"),("-2",b"89")]:
            result = self.client.get(url, headers={"Range":"bytes="+byte_range})
            self.assertEqual(result.status_code,206)
            self.assertEqual(result.content,data)
        self.assertEqual(self.client.get(url, headers={"Range":"bytes=11-"}).status_code,416)
        self.assertIn("attachment",self.client.get(url+"?download=true").headers["content-disposition"])
        self.client.delete(url)
        self.assertFalse(path.exists())

    @patch("webui.chunks.PART", 2)
    def test_h3_transfer_worker_downloads(self):
        for name in ("h3-1234567890abcdef.mp4", "h3-1234567890abcdef-x3.mp4", "角色.safetensors"):
            with self.subTest(name=name):
                video = name.endswith(".mp4")
                path = self.file(("output_h3/" if video else "output_h3_loras/") + name)
                url = ("/api/h3/video/" if video else "/api/h3/lora/") + name
                params = {"download": "true"} if video else {}
                self.assertEqual(self.client.get(url, params=params).content, path.read_bytes())
                first = self.client.get(url, params=dict(params, start=0, version=""))
                self.assertEqual(first.headers["x-file-size"], "10")
                self.assertEqual(first.headers["x-file-offset"], "0")
                self.assertEqual(first.content, b"01234567")
                rest = dict(params, start=8, version=first.headers["x-file-version"])
                last = self.client.get(url, params=rest)
                self.assertEqual(last.headers["x-file-offset"], "8")
                self.assertEqual(first.content + last.content, path.read_bytes())
                path.write_bytes(b"replacement")
                self.assertEqual(self.client.get(url, params=rest).status_code, 409)

    def test_uninstall_preserves_vae_used_by_another_model(self):
        for owner, consumer in (("krea", "gem"), ("gem", "krea")):
            with self.subTest(owner=owner):
                dirs = {"krea": "krea2", "gem": "anima-gem/vae"}
                name = "qwen_image_vae.safetensors"
                source = self.file(f"sd-models/{dirs[owner]}/{name}")
                link = self.root / "sd-models" / dirs[consumer] / name
                link.parent.mkdir(parents=True, exist_ok=True)
                previous = self.preview(owner)
                link.symlink_to(source)
                self.remove(previous, 409)
                self.remove(self.preview(owner))
                self.assertTrue(link.samefile(source))
                self.remove(self.preview(consumer))
                self.assertFalse(link.is_symlink())
                self.assertTrue(source.exists())
                self.remove(self.preview(owner))
                self.assertFalse(source.exists())

    def test_h3_official_metadata_and_explicit_priority(self):
        for folder in ("MiniMaxAI/MiniMax-H3", "custom"):
            for name in ("processor/tokenizer.json", "processor/preprocessor_config.json",
                         "text_encoder/config.json"):
                self.file(f"{folder}/{name}")

        def local_path(base):
            return self.root if base == "/.autodl-model/data" else self.root / "absent"

        with (
            patch("webui.h3_training.Path", side_effect=local_path),
            patch.dict("os.environ", {"H3_CONFIG_DIR": ""}),
        ):
            self.assertEqual(h3.h3_training.metadata(), str((self.root / "MiniMaxAI/MiniMax-H3").resolve()))
        with patch.dict("os.environ", {"H3_CONFIG_DIR": str(self.root / "custom")}):
            self.assertEqual(h3.h3_training.metadata(), str((self.root / "custom").resolve()))

    def test_external_engine_survives_gem_upgrade_and_uninstall(self):
        self.file("external/nodes.py")
        self.file("external/comfy_extras/nodes_minimax_h3.py")
        comfy = str(self.root / "external")
        record = self.file("config/gem_runtime.json")
        record.write_text(json.dumps({"version": gem_setup.REV, "python": sys.executable,
                                      "comfy": comfy, "stamps": {}, "models": "missing"}))
        self.file("config/h3.enabled").write_bytes(b"")
        self.assertIsNone(gem_setup.configured(self.root))
        self.assertEqual(h3.engine(self.root), (comfy, sys.executable))
        self.remove(self.preview("gem"))
        self.assertFalse(record.exists())
        self.assertEqual(h3.engine(self.root), (comfy, sys.executable))
        self.remove(self.preview("h3"))
        self.assertIsNone(h3.engine(self.root))

    def test_uninstall_gem(self):
        public = self.file("public/gem")
        link = self.root / "sd-models/anima-gem/diffusion_models" / gem_setup.FILES[0][1]
        link.parent.mkdir(parents=True)
        link.symlink_to(public)
        local = self.file("sd-models/anima/"+link.name)
        keep = self.file("output_anima_loras/mine.safetensors")
        h3_flag = self.file("config/h3.enabled")
        venv = self.file("extensions/gem-comfy/.venv/pyvenv.cfg")
        data = self.preview("gem")
        self.remove(dict(data, confirm="卸载Krea 2"),400)
        self.remove(dict(data, runtime=True),409)
        self.remove(dict(data, personal=True),409)
        self.remove(data)
        self.assertFalse(local.exists() or link.is_symlink())
        self.assertTrue(all(x.exists() for x in (public,keep,h3_flag,venv)))

    def test_uninstall_krea_personal_removes_previews_and_state(self):
        lora = self.file("output/run.safetensors")
        preview = self.file("output/sample/run_e000001_01_20261223010101_0_000.png")
        state = self.file("output/run-000004-state/optimizer.bin")
        note = self.file("output/notes.md")
        generated = self.file("output_images/run.png")
        self.remove(self.preview("krea"))
        self.assertTrue(all(x.exists() for x in (lora, preview, state, note, generated)))
        self.remove(self.preview("krea", personal=True))
        self.assertFalse(any(x.exists() for x in (lora, preview, state, generated)))
        self.assertTrue(note.is_file())

    def test_delete_own_runtime_and_media(self):
        video = self.file("output_h3/h3-1234567890abcdef.mp4")
        record = self.file("config/h3.enabled")
        venv = self.file("extensions/gem-comfy/.venv/pyvenv.cfg")
        unrelated = self.file("outside/python")
        (venv.parent/"python").symlink_to(unrelated)
        self.remove(self.preview("h3", runtime=True, personal=True))
        self.assertFalse(video.exists() or record.exists() or venv.parent.exists())
        self.assertTrue(unrelated.exists())

    def test_check_changed_files_and_symlink_parents(self):
        w = self.file("sd-models/krea2/krea2_raw_bf16.safetensors")
        data = self.preview("krea")
        w.write_bytes(b"changed")
        self.remove(data,409)
        link = w.parent/"qwen3-vl-tokenizer"
        link.symlink_to(self.root)
        self.assertEqual(self.client.post("/api/uninstall/preview",json={"model":"krea"}).status_code,409)
        link.unlink()
        self.remove(self.preview("krea"))
        self.assertFalse(w.exists())

    @patch("webui.h3_training.metadata", return_value="/models")
    @patch("webui.h3_backend.engine", return_value=("comfy","python"))
    @patch("webui.h3_backend.models", return_value={k:k for k in h3.FILES})
    @patch.object(AppState,"run_worker")
    def test_training(self, worker, *_):
        self.file("config/h3.enabled")
        self.file("extensions/musubi_tuner/.venv/bin/python")
        payload = {"name": "my_hero", "trigger": "sora", "images": self.job["images"] * 3}
        for override in ({"name":"../out"}, {"rank":2}, {"images":[]}, {"captions":["x"]}):
            self.assertEqual(self.client.post("/api/h3/train",json=dict(payload,**override)).status_code,422)
        self.assertEqual(self.client.post("/api/h3/train",json=payload).status_code,200)
        worker.assert_called_once()
        self.assertEqual(self.client.get("/api/h3/status").json()["mode"],"train")
        self.assertEqual(self.client.post("/api/h3/start",json=self.job).status_code,409)

    @patch("webui.h3_training.metadata", return_value="/models")
    @patch("webui.h3_backend.engine", return_value=("comfy", "python"))
    @patch("webui.h3_backend.models", return_value={k:k for k in h3.FILES})
    @patch.object(AppState, "run_worker")
    def test_trigger_only_accepts_two_targets_without_reference(self, worker, *_):
        self.file("config/h3.enabled")
        self.file("extensions/musubi_tuner/.venv/bin/python")
        payload = {"name": "hero", "trigger": "abc", "targets_only": True, "images": self.job["images"] * 2,
                   "captions": ["正面", "背面"]}
        url = "/api/h3/train"
        self.assertEqual(self.client.post(url, json=dict(payload, task="ref2va")).status_code, 422)
        self.assertEqual(self.client.post(url, json=dict(payload, captions=["正面"])).status_code, 422)
        self.assertEqual(self.client.post(url, json=payload).status_code, 200)
        worker.assert_called_once()

    def test_shared_training_environment(self):
        self.file("extensions/musubi_tuner/.venv/pyvenv.cfg")
        self.file("config/h3.enabled")
        self.assertFalse(self.client.post("/api/uninstall/preview",json={"model":"krea"}).json()["runtime"])

    def test_reference_frame_rate_conversion(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV (av) is not installed in the active test interpreter")
        import numpy as np

        from webui.h3_worker import reference_frames

        for fps in (12, 24, 30, 60):
            path = self.root / f"{fps}.mp4"
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=fps)
                stream.width, stream.height = 96, 64
                for index in range(fps * 2):
                    pixels = np.full((64, 96, 3), index * 2, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    for packet in stream.encode(frame):
                        out.mux(packet)
                for packet in stream.encode():
                    out.mux(packet)
            frames = reference_frames(str(path), 124, 640, 352)
            self.assertEqual(frames.shape, (48, 64, 96, 3))
            self.assertGreater(frames[-1].mean(), frames[0].mean())

    def test_animation_timing(self):
        from webui.h3_cadence import position
        for hold in (1, 2, 3, 4):
            self.assertEqual(len({position(i,hold) for i in range(24)}),24//hold)
        self.assertEqual([position(i,3) for i in range(8)],[0,0,0,3,3,3,6,6])
        self.assertEqual(h3.Job(**self.job).hold,3)
        name = "h3-1234567890abcdef.mp4"
        held = name.replace(".mp4","-x3.mp4")
        self.file("output_h3/"+name)
        self.file("output_h3/"+held)
        self.assertEqual(self.client.post("/api/h3/cadence/"+name+"/3").json()["name"],held)
        self.assertEqual(self.client.post("/api/h3/cadence/"+name+"/5").status_code,422)
        self.assertEqual(self.client.post("/api/h3/cadence/"+held+"/2").status_code,422)
        self.assertIn(held,self.client.get("/api/h3/status").json()["videos"])

    def test_file_categories(self):
        html = self.client.get("/").text
        files = html.split('id="paneFiles"')[1].split('</main>')[0]
        for kind, panel, content in (
            ("krea","filesKrea","mgrImgGallery"), ("gem","filesGem","gemFileImages"),
            ("h3","filesH3","h3History"), ("manage","filesManage","modelManager")
        ):
            self.assertIn(f'data-category="{kind}" aria-controls="{panel}"',html)
            group=files.split(f'data-area="{kind}"')[1].split("data-area=")[0]
            self.assertIn(f'id="{content}"',group)
            self.assertEqual('id="privacyOpen"' in group,kind=="manage")
