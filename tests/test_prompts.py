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

from webui.app import Adapter, AppState, TrainPayload, create_app
from webui.epoch_control import update_progress
from webui.generation import (
    filter_caption,
    reference_aspects,
    trained_triggers,
    trigger_for,
    with_triggers,
)
from webui.musubi_runner import cache_prompt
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
        self.assertTrue(all(s["seed"] == 0 and s["sample_steps"] == 28 for s in scenes))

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
        for steps in (1, 8, 24):
            for k in (1.7, 3.158):
                ts = [k * i / (steps - i + k * i) for i in range(steps, -1, -1)]
                for priority in (False, True):
                    prev = 1
                    for strength in (1, 20, 50, 75, 90, 95):
                        result = reference_schedule(ts, strength, priority)
                        self.assertEqual(len(result), steps + 1)
                        self.assertLess(result[0], prev)
                        self.assertEqual(result[-1], 0)
                        self.assertEqual(result, sorted(set(result), reverse=True))
                        prev = result[0]
                    if priority:
                        self.assertAlmostEqual(reference_schedule(ts, 75)[0], 0.889)
                    elif steps > 1:
                        self.assertAlmostEqual(reference_schedule(ts, 75, False)[0], k / (3 + k))

    def test_known_trigger_and_custom_override(self):
        history = [
            {"project": "snow9", "config": {"trigger_word": "snow7"}},
            {"project": "snow9", "output_name": "snow9_20261218_101010_0000", "config": {"trigger_word": "new"}},
        ]
        known = trained_triggers(history)
        self.assertEqual(trigger_for("output:snow9_20261218_101010_0000-000004.safetensors", known), "new")
        self.assertEqual(trigger_for("uploaded:snow9.safetensors", known), "")
        self.assertEqual(trigger_for("output:snow99.safetensors", known), "")
        a = Adapter(id="output:snow9-000008.safetensors")
        self.assertEqual(with_triggers("snow77", [a], known), "snow7, snow77")
        self.assertEqual(with_triggers("Snow7, test", [a], known), "Snow7, test")
        a.trigger_word = ""
        self.assertEqual(with_triggers("winter", [a], known), "winter")
        a.trigger_word = "manual"
        self.assertEqual(with_triggers("winter", [a], known), "manual, winter")
        a.strength = 0
        self.assertEqual(with_triggers("winter", [a], known), "winter")

    def test_prompt_conflicts(self):
        keys = ["pose", "angle", "composition", "clothing", "style", "expression", "background"]
        for prompt in [
            "blue eyes, anime illustration, closed-mouth smile, pink knitwear in a snowy forest",
            "蓝眼睛，动漫插画，闭嘴微笑，粉色针织衫，雪地森林",
        ]:
            self.assertEqual(reference_aspects(keys, prompt, True), keys[:3])
            self.assertEqual(reference_aspects(keys, prompt, False), keys)
        self.assertEqual(
            filter_caption("tilted head, blonde hair, pink eyes, white coat, grinning, close-up", keys[:3]),
            "tilted head, close-up",
        )
        self.assertEqual(filter_caption("NONE", keys), "")
        self.assertEqual(filter_caption("eye-level camera, low angle", ["angle"]), "eye-level camera, low angle")

    def test_geometry_drops_unrequested_details(self):
        description = "Close-up shot, leaning forward, snowflakes falling, warm light glow, centered composition, slight tilt, sitting down"
        self.assertEqual(
            filter_caption(description, ["pose", "composition", "angle"], "standing in a snowy forest"),
            "Close-up shot, leaning forward, centered composition, slight tilt",
        )

    def test_prompt_cache_does_not_mix_inputs(self):
        encode = MagicMock()
        cached = cache_prompt(encode)
        encoder = object()
        for prompt in ("first", "first", "second"):
            cached(encoder, [prompt], [""], False, "cpu")
        self.assertEqual(encode.call_count, 2)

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

            def save_batch(mode=mode):
                cmd = launch.call_args.args[1]
                folder = Path(cmd[cmd.index("--save_path") + 1])
                for seed in (5, 6):
                    (folder / f"{mode}_{seed}.png").write_bytes(buf.getvalue())
                return 0

            generate.wait.side_effect = save_batch
            with (
                patch.object(AppState, "run_worker", lambda _, kind, run: run()),
                patch.object(AppState, "launch", side_effect=[describe, generate]) as launch,
            ):
                res = self.client.post("/api/generate", json={"prompt": "tree", "reference": ref})
                self.assertEqual(res.status_code, 200, res.text)
            first, second = launch.call_args_list
            self.assertIn("art style and rendering", first.args[1])
            for seed in (5, 6):
                record = self.client.get(f"/api/gen_images/{mode}_{seed}.png/prompt").json()
                self.assertEqual(record["prompt"], "tree, watercolor")
                self.assertEqual(record["reference_caption"], "watercolor")
            self.assertEqual(second.args[1][-1], "tree, watercolor")
            self.assertEqual("KREA_REFERENCE" in second.args[2], mode == "deep")
            self.assertFalse(Path(first.args[1][-4]).exists())
            self.assertEqual(self.client.get("/api/status").json()["generate"]["state"], "done")

    def test_explicit_target_skips_redundant_analysis_and_respects_opt_out(self):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "green").save(buf, "JPEG")
        ref = {
            "image": base64.b64encode(buf.getvalue()).decode(),
            "mode": "deep",
            "aspects": ["expression", "clothing"],
        }
        for priority in (True, False):
            ref["subject_priority"] = priority
            describe = MagicMock(returncode=0)
            describe.communicate.return_value = ("[KREA-CAPTION] white coat, grinning\n", None)
            generate = MagicMock()
            generate.wait.return_value = 0
            with (
                patch.object(AppState, "run_worker", lambda _, kind, run: run()),
                patch.object(
                    AppState, "launch", side_effect=[generate] if priority else [describe, generate]
                ) as launch,
            ):
                target = "closed-mouth smile, pink knitwear"
                res = self.client.post("/api/generate", json={"prompt": target, "reference": ref})
                self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(launch.call_count, 1 if priority else 2)
            self.assertEqual(launch.call_args.args[2]["KREA_SUBJECT_PRIORITY"], "1" if priority else "0")
            status = self.client.get("/api/status").json()["generate"]
            self.assertEqual(status["effective_prompt"], target if priority else target + ", white coat, grinning")
            self.assertEqual(status["steps"], 8)
