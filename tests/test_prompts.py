"""Prompt composition, training handoff and reference jobs on isolated data."""

import base64
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from webui.app import AppState, TrainPayload, create_app
from webui.epoch_control import update_progress
from webui.reference import reference_schedule


class PromptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.state = AppState(self.root)
        self.project = self.state.project_img_dir("snow", create=True)
        (self.project / "one.png").touch()
        (self.project / "one.txt").write_text("snow7, 蓝眼、侧身")
        self.settings = {
            "project": "snow",
            "trigger_word": "snow7",
            "character_enabled": True,
            "gender": "女性",
            "age": "21",
            "features": "棕发、蓝眼",
            "fixed_traits": "蓝眼",
            "variable_traits": "白衬衫",
            "sample_enabled": True,
            "sample_scenes": "正面\nsnow7, 侧身",
            "sample_interval": 2,
            "sample_seed": 0,
            "epochs": 8,
            "save_every_n_epochs": 4,
        }
        models = self.state.check_models()
        models.update(ready=True, shared_ready=True)
        models["turbo_bf16"]["exists"] = True
        for key, value in (
            ("hardware_info", {"vram_mb": 32000}),
            ("missing_runtime", []),
            ("check_models", models),
        ):
            mock = patch.object(AppState, key, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_preview_and_manifest_agree(self):
        preview = self.client.post("/api/prompts/preview", json=self.settings).json()
        expected = "snow7, 女性, 21岁, 棕发, 白衬衫, 侧身"
        self.assertEqual(preview["captions"]["one.png"], expected)
        with patch.object(AppState, "run_worker"):
            response = self.client.post("/api/start_train", json=self.settings)
        self.assertEqual(response.status_code, 200, response.text)
        data = tomllib.loads((self.project.parent / "dataset.toml").read_text())
        record = json.loads(Path(data["datasets"][0]["image_jsonl_file"]).read_text())
        self.assertEqual(record, {"image_path": str(self.project / "one.png"), "caption": expected})
        self.assertEqual((self.project / "one.txt").read_text(), "snow7, 蓝眼、侧身")
        scenes = json.loads((self.project.parent / "sample.json").read_text())
        self.assertEqual([s["prompt"] for s in scenes], ["snow7, 正面", "snow7, 侧身"])
        self.assertTrue(all(s["seed"] == 0 and s["sample_steps"] == 24 for s in scenes))

    def test_manual_and_disabled(self):
        settings = TrainPayload(**self.settings, manual_prompt="插画, 蓝眼")
        self.assertEqual(settings.global_caption(), "snow7, 插画, 白衬衫")
        settings.character_enabled = False
        self.assertEqual(settings.compose([{"caption": "A, A"}]), [{"caption": "A, A"}])
        settings.use_turbo_dit = True
        settings.blocks_to_swap = 0
        self.assertEqual(settings.samples(self.state.resolve_train_params(settings), "")[0]["sample_steps"], 8)

    def test_invalid_prompts(self):
        for changed in (
            {"variable_traits": "蓝眼"},
            {"trigger_word": ""},
            {"sample_interval": 9},
            {"sample_scenes": "场景\n" * 7},
        ):
            res = self.client.post("/api/validate_train", json=self.settings | changed)
            self.assertEqual(res.status_code, 400, res.text)

    def test_preview_steps_leave_training_progress_intact(self):
        status = {"epoch": 8, "total_epochs": 16, "step": 400, "total_steps": 800}
        update_progress(status, "Denoising steps:  50%|████    | 12/24 [01:00<01:00, 5.0s/it]")
        self.assertEqual(status["sample_progress"], 50)
        self.assertEqual((status["step"], status["total_steps"]), (400, 800))
        update_progress(status, "epoch 9/16")
        self.assertNotIn("sample_progress", status)

    def test_gallery_matches_only_project(self):
        folder = self.state.output_dir / "sample"
        folder.mkdir()
        for prefix in ("snow", "snow_20261218_111212_a012", "snow_other"):
            (folder / f"{prefix}_e000008_01_20261218120304_0_000.png").write_bytes(b"sample")
        samples = self.client.get("/api/status?project=snow").json()["samples"]
        self.assertEqual(len(samples), 2)
        for im in samples:
            self.assertEqual((im["epoch"], im["scene"], im["seed"]), (8, 2, 0))
            self.assertEqual(self.client.get(im["url"]).content, b"sample")

    def test_reference_validation_and_schedule(self):
        for ref in (
            {"image": "bad", "aspects": ["pose"]},
            {"image": "", "aspects": []},
            {"image": "", "aspects": ["other"]},
            {"mode": "x", "image": "", "aspects": ["pose"]},
        ):
            res = self.client.post("/api/generate", json={"prompt": "", "reference": ref})
            self.assertEqual(res.status_code, 400, res.text)
        self.assertEqual(reference_schedule([1, 0.6, 0.25, 0], 50), [0.5, 0.25, 0])
        self.assertEqual(reference_schedule([1, 0.6, 0.25, 0], 75), [0.25, 0])

    def test_reference_inference_and_cleanup(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "green").save(buf, "JPEG")
        for mode in ("normal", "deep"):
            ref = {
                "image": base64.b64encode(buf.getvalue()).decode(),
                "mode": mode,
                "strength": 75,
                "aspects": ["style"],
            }
            describe = MagicMock(returncode=0)
            describe.communicate.return_value = ("[KREA-CAPTION] watercolor\n", None)
            generate = MagicMock()
            generate.wait.return_value = 0
            with (
                patch.object(AppState, "run_worker", lambda _, kind, run: run()),
                patch.object(AppState, "launch", side_effect=[describe, generate]) as launch,
            ):
                res = self.client.post("/api/generate", json={"prompt": "tree", "reference": ref})
                self.assertEqual(res.status_code, 200, res.text)
            first, second = launch.call_args_list
            self.assertIn("art style and rendering", first.args[1])
            self.assertEqual(second.args[1][-1], "tree, watercolor")
            self.assertEqual("KREA_REFERENCE" in second.args[2], mode == "deep")
            self.assertFalse(Path(first.args[1][-4]).exists())
            self.assertEqual(self.client.get("/api/status").json()["generate"]["state"], "done")
