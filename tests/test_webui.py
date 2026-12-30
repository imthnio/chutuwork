"""在临时目录测试，既不依赖 GPU 也不读取正式训练数据。"""

import base64
import io
import json
import re
import tempfile
import threading
import time
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from webui.app import AppState, GeneratePayload, TrainPayload, create_app
from webui.check_files import complete
from webui.generation import hires_target_size, resolve_hires_schedule_params
from webui.musubi_runner import local_tokenizer, sequential
from webui.reference import hires_schedule


def tensor():
    header = json.dumps({"weight": {"dtype": "U8", "shape": [1024], "data_offsets": [0, 1024]}}).encode()
    return len(header).to_bytes(8, "little") + header + bytes(1024)


class WebTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.hw = self.root / "config/krea2_hardware.json"
        self.hw.write_text('{"vram_mb":32768,"recommended_fp8":false}')
        self.output = self.root / "output"
        self.gallery = self.root / "output_images"

    def post(self, endpoint, **kwargs):
        return self.client.post("/api/" + endpoint, json=kwargs)

    def status(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def upload(self, *names):
        files = []
        for name in names:
            buffer = io.BytesIO()
            Image.new("RGB", (32, 32), "blue").save(buffer, "JPEG" if name.endswith(".jpg") else "PNG")
            data = base64.b64encode(buffer.getvalue()).decode()
            files.append({"name": name, "data_url": "data:image;base64," + data})
        return self.post("upload_images", files=files, trigger_word="cat").json()

    def test_version_is_fixed_until_restart(self):
        with patch("webui.app.UI_DIR", self.root):
            version = self.root / "VERSION"
            version.write_text("first")
            client = TestClient(create_app(self.root))
            self.addCleanup(client.close)
            version.write_text("second")
            self.assertEqual(client.get("/api/status").json()["ui_version"], "first")
            self.assertEqual(AppState(self.root).ui_version(), "second")
        self.assertIn('id="uiVersion"', self.client.get("/").text)

    def test_status_read_only(self):
        self.assertFalse(self.status()["models"]["ready"])
        self.assertFalse(list((self.root / "data/krea2_easy").iterdir()))
        self.assertIn("Krea 2", self.client.get("/").text)

    def test_redesign_assets_are_served(self):
        html = self.client.get("/").text
        self.assertIn('href="/app.css"', html)
        self.assertIn('src="/ui.js"', html)
        self.assertNotIn("<style>", html)
        style = self.client.get("/app.css")
        self.assertEqual(style.status_code, 200)
        self.assertIn("text/css", style.headers["content-type"])
        # Atelier Grid / UI/UX Pro Max “Neutral canvas + creative pink” tokens.
        self.assertIn("--color-accent: #EC4899", style.text)
        self.assertIn("--canvas: #FAFAFA", style.text)
        self.assertIn("@media (prefers-reduced-transparency: reduce)", style.text)
        self.assertIn("@media (prefers-contrast: more)", style.text)
        self.assertIn("@media (prefers-reduced-motion: reduce)", style.text)
        self.assertNotIn("#6A57F2", style.text)
        self.assertNotIn("!important", re.sub(r"/\*.*?\*/", "", style.text, flags=re.DOTALL))
        self.assertNotIn(".rail-nav", style.text)
        self.assertNotIn("background: var(--glass-bg)", style.text.split(".sheet {")[1].split("}")[0])
        script = self.client.get("/ui.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("javascript", script.headers["content-type"])
        self.assertIn("onpageNav", script.text)
        self.assertIn('id="onpageNav"', html)
        for legacy_id in ("paneTrain", "paneGen", "gemForm", "h3Monitor", "mgrImgGallery", "privacyDialog", "imagePromptDialog"):
            self.assertIn(f'id="{legacy_id}"', html)

    def test_preset_plates_are_the_four_uploaded_illustrations_in_order(self):
        html = self.client.get("/").text
        expected = [
            ("anime", "preset-single.jpg", "二次元人物单人"),
            ("anime_duo", "preset-duo.jpg", "二次元人物双人"),
            ("anime_group", "preset-group.jpg", "二次元人物3人-10人"),
            ("style", "preset-style.jpg", "笔触光影画风"),
        ]
        positions = []
        for key, filename, label in expected:
            pattern = rf'<button class="preset-card" data-preset="{key}"[^>]*>\s*<img class="preset-art" src="/preset-art/{re.escape(filename)}"[^>]*>.*?<b>{re.escape(label)}</b>'
            match = re.search(pattern, html, re.DOTALL)
            self.assertIsNotNone(match, f"{key} plate missing")
            positions.append(match.start())
            response = self.client.get("/preset-art/" + filename)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/jpeg")
            self.assertTrue(response.content.startswith(b"\xff\xd8\xff"))
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn('<button class="preset-card" data-preset="anime" aria-pressed="true" onclick="selectPreset(\'anime\')">\n            <svg', html)
        self.assertEqual(self.client.get("/preset-art/..%2Fapp.css").status_code, 404)
        self.assertEqual(self.client.get("/preset-art/unknown.jpg").status_code, 404)

    def test_adaptive_presets_and_training_payload_agree(self):
        self.upload(*(f"sample{i}.png" for i in range(14)))
        presets = self.status()["presets"]
        self.assertEqual(set(presets), {"anime", "anime_duo", "anime_group", "style"})
        self.assertEqual(
            {key: preset["label"] for key, preset in presets.items()},
            {"anime": "二次元人物单人", "anime_duo": "二次元人物双人",
             "anime_group": "二次元人物3人-10人", "style": "笔触光影画风"},
        )
        for key, preset in presets.items():
            result = self.post("validate_train", preset=key).json()
            config = tomllib.loads(result["toml_preview"])
            self.assertEqual(config["timestep_sampling"], "krea2_shift")
            self.assertEqual(config["network_dim"], preset["network_dim"])
            self.assertEqual(config["network_alpha"], preset["network_alpha"])
            self.assertEqual(config["learning_rate"], float(preset["learning_rate"]))
            self.assertEqual(config["num_repeats"], preset["num_repeats"])
            self.assertEqual(config["max_train_epochs"], preset["default_epochs"])
            self.assertEqual(config["save_every_n_epochs"], preset["save_every_n_epochs"])
        self.assertEqual(presets["anime"]["num_repeats"], 4)
        # 人数越多，学习率越低、Rank/Alpha 越高；笔触光影画风用最大容量和最长曝光。
        self.assertEqual(
            (presets["anime"]["learning_rate"], presets["anime"]["network_dim"], presets["anime"]["network_alpha"]),
            ("1e-4", 32, 32),
        )
        self.assertEqual(
            (presets["anime_duo"]["learning_rate"], presets["anime_duo"]["network_dim"], presets["anime_duo"]["network_alpha"]),
            ("9e-5", 48, 48),
        )
        self.assertEqual(
            (presets["anime_group"]["learning_rate"], presets["anime_group"]["network_dim"], presets["anime_group"]["network_alpha"]),
            ("8e-5", 64, 64),
        )
        # 笔触光影画风 LoRA：高容量 Rank/Alpha 64/64、单图最多重复 8 次、最多 24 轮、约 1800 步。
        style = presets["style"]
        self.assertEqual(
            (style["learning_rate"], style["network_dim"], style["network_alpha"],
             style["timestep_sampling"], style["discrete_flow_shift"], style["save_every_n_epochs"],
             style["num_repeats"], style["default_epochs"], style["estimated_updates"], style["style_default"]),
            ("1e-4", 64, 64, "krea2_shift", 2.5, 5, 6, 21, 1764, True),
        )
        self.assertFalse(presets["anime"]["style_default"])
        self.upload(*(f"more{i}.png" for i in range(86)))
        large = self.status()["presets"]["anime"]
        self.assertEqual(large["num_repeats"], 1)
        self.assertEqual(large["default_epochs"], 12)

    def test_generation_api_defaults_match_page(self):
        payload = GeneratePayload(prompt="1girl, blue sky")
        self.assertEqual(
            (payload.aspect, payload.num_images, payload.steps, payload.guidance_scale, payload.dit_mode),
            ("1024x576", 2, 0, 0.0, "auto"),
        )
        self.assertEqual(
            (payload.hires_enabled, payload.hires_scale, payload.hires_steps, payload.hires_start_step),
            (True, 1.5, 0, None),
        )
        self.assertEqual((payload.lora_strength, payload.negative_prompt), (0.85, ""))
        html = self.client.get("/").text
        for pattern in (
            r'<option value="1024x576"[^>]*selected>',
            r'<option value="2" selected>2 张</option>',
            r'id="genHiresEnabled" checked',
            r'<option value="1\.5" selected>',
        ):
            self.assertRegex(html, pattern)
        aspect_select = html.split('id="genAspect"')[1].split("</select>")[0]
        options = re.findall(r'<option value="(\d+)x(\d+)"', aspect_select)
        self.assertEqual(len(options), 10)
        for w_str, h_str in options:
            w, h = int(w_str), int(h_str)
            tw, th = hires_target_size(w, h, 1.5)
            self.assertEqual((tw % 16, th % 16), (0, 0))
            self.assertEqual((tw, th), (round(w * 1.5), round(h * 1.5)))
            self.assertLessEqual(max(tw, th), 2048)

    def test_hires_helpers_and_schedule_math(self):
        import math

        self.assertEqual(hires_target_size(1024, 576, 1.5), (1536, 864))
        self.assertEqual(
            resolve_hires_schedule_params(is_turbo=True, enabled=True, scale=1.5, hires_steps=0, hires_start_step=None),
            (True, 1.5, 10, 6),
        )
        self.assertEqual(
            resolve_hires_schedule_params(is_turbo=False, enabled=True, scale=1.5, hires_steps=0, hires_start_step=None),
            (True, 1.5, 25, 15),
        )
        self.assertEqual(
            resolve_hires_schedule_params(is_turbo=True, enabled=False, scale=1.5, hires_steps=0, hires_start_step=None),
            (False, 1.0, 0, 0),
        )
        self.assertEqual(
            resolve_hires_schedule_params(is_turbo=True, enabled=True, scale=1.5, hires_steps=20, hires_start_step=None),
            (True, 1.5, 20, 12),
        )
        # 与 Musubi / ComfyUI ModelSamplingFlux(mu=1.15) 10 步 schedule 对齐：索引 6 起始，后 4 步精修。
        full = [
            0.0 if i == 10 else math.exp(1.15) / (math.exp(1.15) + (1.0 / (1.0 - i / 10.0) - 1.0))
            for i in range(11)
        ]
        tail = hires_schedule(full, 6)
        self.assertEqual(len(tail), 5)
        self.assertAlmostEqual(tail[0], 0.6779867, places=6)
        self.assertEqual(tail[-1], 0.0)

    def test_generate_endpoint_hires_modes_and_validation(self):
        def make_models(has_turbo: bool):
            models = AppState(self.root).check_models()
            models["shared_ready"] = True
            models["dit_bf16"]["exists"] = True
            models["turbo_bf16"]["exists"] = has_turbo
            return models

        def run_gen(has_turbo: bool, **kwargs):
            proc = MagicMock(stdout=[])
            proc.wait.return_value = 0
            with (
                patch.object(AppState, "check_models", return_value=make_models(has_turbo)),
                patch.object(AppState, "missing_runtime", return_value=[]),
                patch.object(AppState, "run_worker", lambda _, kind, run: run()),
                patch.object(AppState, "launch", return_value=proc) as launch,
            ):
                res = self.post("generate", prompt="1girl, soft light", **kwargs)
            return res, launch

        # 1. Turbo 默认：1024x576, 8步, CFG 1.0, mu=1.15 + Lanczos 1.5x 二次 10 步从第 6 步开始。
        res, launch = run_gen(True)
        self.assertEqual(res.status_code, 200, res.text)
        cmd, env = launch.call_args.args[1], launch.call_args.args[2]
        for flag, val in (("--width", "1024"), ("--height", "576"), ("--steps", "8"), ("--guidance_scale", "1.0"), ("--mu", "1.15")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)
        self.assertEqual(
            (env["KREA_HIRES_SCALE"], env["KREA_HIRES_STEPS"], env["KREA_HIRES_START_STEP"]),
            ("1.5", "10", "6"),
        )
        gen_status = self.status()["generate"]
        self.assertEqual(
            (gen_status["sampler"], gen_status["base_size"], gen_status["final_size"], gen_status["steps"], gen_status["guidance_scale"]),
            ("Euler / Simple", "1024×576", "1536×864", 8, 1.0),
        )
        self.assertEqual(
            (gen_status["hires_enabled"], gen_status["hires_scale"], gen_status["hires_steps"], gen_status["hires_start_step"]),
            (True, 1.5, 10, 6),
        )

        # 2. Raw 默认（无 Turbo）：28步, CFG 5.5, 无 --mu + 二次 25 步从第 15 步开始。
        res, launch = run_gen(False)
        self.assertEqual(res.status_code, 200, res.text)
        cmd, env = launch.call_args.args[1], launch.call_args.args[2]
        self.assertEqual(cmd[cmd.index("--steps") + 1], "28")
        self.assertEqual(cmd[cmd.index("--guidance_scale") + 1], "5.5")
        self.assertNotIn("--mu", cmd)
        self.assertEqual(
            (env["KREA_HIRES_SCALE"], env["KREA_HIRES_STEPS"], env["KREA_HIRES_START_STEP"]),
            ("1.5", "25", "15"),
        )

        # 3. 关闭高清放大：不传 KREA_HIRES_*，final_size == base_size。
        res, launch = run_gen(True, hires_enabled=False)
        self.assertEqual(res.status_code, 200, res.text)
        env = launch.call_args.args[2]
        for key in ("KREA_HIRES_SCALE", "KREA_HIRES_STEPS", "KREA_HIRES_START_STEP"):
            self.assertNotIn(key, env)
        self.assertEqual(self.status()["generate"]["final_size"], "1024×576")

        # 4. 边界校验与自定义步数/CFG 透传。
        self.assertEqual(run_gen(True, hires_steps=10, hires_start_step=10)[0].status_code, 400)
        self.assertEqual(run_gen(True, dit_mode="invalid")[0].status_code, 400)
        res, launch = run_gen(True, steps=12, guidance_scale=2.5, hires_steps=16, hires_start_step=10)
        self.assertEqual(res.status_code, 200, res.text)
        cmd, env = launch.call_args.args[1], launch.call_args.args[2]
        self.assertEqual(cmd[cmd.index("--steps") + 1], "12")
        self.assertEqual(cmd[cmd.index("--guidance_scale") + 1], "2.5")
        self.assertEqual((env["KREA_HIRES_STEPS"], env["KREA_HIRES_START_STEP"]), ("16", "10"))

    def test_file_manager_upload_buttons_and_shared_media_preview(self):
        html = self.client.get("/").text
        files = html.split('id="paneFiles"')[1].split('</main>')[0]
        for kind in ("krea", "gem", "h3"):
            self.assertIn(f'data-upload-kind="{kind}"', files)
        self.assertIn('id="filesLoraInput"', files)
        self.assertIn('id="filesUploadMsg"', files)
        self.assertIn('id="mediaPreview"', html)
        self.assertIn('id="mediaPreviewImage"', html)
        self.assertIn('id="mediaPreviewVideo"', html)
        script = self.client.get("/ui.js").text
        self.assertIn("window.openMediaPreview = openMediaPreview", script)
        self.assertIn("previewVideo.play()", script)
        self.assertNotIn("uiLightbox", script)
        h3 = self.client.get("/h3.js").text
        self.assertIn("window.openMediaPreview?.(\"video\"", h3)
        self.assertIn("h3-video-thumb", h3)
        self.assertNotIn("el(\"Models\").hidden=!names.length", h3)
        gem = self.client.get("/gem.js").text
        self.assertIn("lSec.hidden=false", gem)

    def test_style_preset_explicit_values_survive_planning(self):
        payload = TrainPayload(preset="style", epochs=16, num_repeats=3, learning_rate="8e-5", blocks_to_swap=0)
        plan = AppState(self.root).resolve_train_params(payload)
        self.assertEqual(
            (plan["lr"], plan["net_dim"], plan["net_alpha"], plan["ts"], plan["flow_shift"],
             plan["epochs"], plan["num_repeats"], plan["save_every"]),
            ("8e-05", 64, 64, "krea2_shift", 2.5, 16, 3, 4),
        )
        self.assertIn("learning_rate = 8e-05", plan["toml_preview"])

    def test_preset_defaults_reach_training_command(self):
        from webui.app import AppState as State
        for key, expected in {
            "anime": ("1e-4", 32, 32), "anime_duo": ("9e-5", 48, 48),
            "anime_group": ("8e-5", 64, 64), "style": ("1e-4", 64, 64),
        }.items():
            plan = State(self.root).resolve_train_params(TrainPayload(preset=key, blocks_to_swap=0))
            config = tomllib.loads(plan["toml_preview"])
            self.assertEqual((float(plan["lr"]), plan["net_dim"], plan["net_alpha"]), (float(expected[0]), expected[1], expected[2]))
            self.assertEqual((config["network_dim"], config["network_alpha"]), expected[1:])
            self.assertEqual(float(config["learning_rate"]), float(expected[0]))
            self.assertGreaterEqual(plan["epochs"] * plan["num_repeats"], 1)

    def test_removed_targets_fall_back_to_single_character(self):
        presets = self.status()["presets"]
        self.assertNotIn("character", presets)
        self.assertNotIn("object", presets)
        plan = AppState(self.root).resolve_train_params(TrainPayload(preset="object", blocks_to_swap=0))
        self.assertEqual(plan["preset"]["label"], "二次元人物单人")
        html = self.client.get("/").text
        for label in ("二次元人物单人", "二次元人物双人", "二次元人物3人-10人", "笔触光影画风"):
            self.assertIn(label, html)
        for removed in ("日漫角色", "通用人物", "商品物件", "学习真人长相", "保留造型与材质"):
            self.assertNotIn(removed, html)
        self.assertNotIn('data-preset="object"', html)
        self.assertNotIn('data-preset="character"', html)

    def test_style_target_swaps_character_fields_for_style_binding_controls(self):
        html = self.client.get("/").text
        profile = html.split('<details id="profile"')[1].split("</details>")[0]
        for marker in ('id="profileTitle"', 'id="characterProfile"', 'id="styleProfile"', 'id="style_bind_enabled"',
                       'id="style_anchor_prompt"', 'id="style_exclude"', 'id="commonCaptionTitle"', 'id="sampleScenesLabel"'):
            self.assertIn(marker, profile)
        self.assertRegex(profile, r'<div id="styleProfile"[^>]*hidden')
        self.assertRegex(profile, r'<input type="checkbox" id="style_bind_enabled" checked>')
        script = self.client.get("/studio.js").text
        for token in ("画风绑定与训练提示词", "style_bind_enabled", "style_anchor_prompt", "style_exclude",
                      "applyPresetMode", "isStyleMode", "不要重复写画风词", "DEFAULT_STYLE_ANCHOR_PROMPT"):
            self.assertIn(token, script)
        textarea = re.search(r'<textarea id="style_anchor_prompt"[^>]*>([^<]+)</textarea>', html).group(1)
        constant = re.search(r'const DEFAULT_STYLE_ANCHOR_PROMPT = "([^"]+)";', script).group(1)
        self.assertEqual(textarea, constant)
        self.assertTrue(textarea.startswith("Modern Japanese anime illustration style, delicate and ethereal aesthetic."))
        self.assertTrue(textarea.endswith("creating a dreamy, airy, and luminous mood."))
        for phrase in ("Ultra-fine colored lineart", "Hybrid cel-shading and soft painterly rendering",
                       "Dramatic backlighting and luminous glowing rim light", "bloom, halation, and radiant highlight bleed",
                       "warm pinkish saturation along the shadow boundaries", "cool desaturated lavender-gray shadows",
                       "warm creamy-gold highlights", "soft circular bokeh and floating light particles"):
            self.assertIn(phrase, textarea)
        self.assertIn("applyPresetMode(key)", html)
        self.assertIn('restorePrompts(cfg, currentPreset)', html)
        self.assertIn('restorePrompts({}, "anime")', html)

    def test_style_binding_preview_uses_trigger_anchor_and_excludes_style_words(self):
        self.upload("style-a.png", "style-b.png")
        self.post("captions/single", project="my_krea2_lora", filename="style-a.png", caption="厚涂, 逆光, 银发少女, 雪地, 微笑")
        self.post("captions/single", project="my_krea2_lora", filename="style-b.png", caption="厚涂, 逆光, 黑发少年, 窗边, 看书")
        form = {
            "project": "my_krea2_lora", "trigger_word": "my_artist_style", "preset": "style",
            "character_enabled": True, "manual_prompt": "my_artist_style, artist_brush", "fixed_traits": "厚涂、逆光",
            "variable_traits": "", "gender": "", "age": "", "character_type": "", "face": "", "mood": "", "features": "", "custom_prompt": "",
        }
        data = self.post("prompts/preview", **form).json()
        self.assertEqual(data["common"], "my_artist_style, artist_brush")
        self.assertEqual(data["draft"], "my_artist_style, artist_brush")
        self.assertEqual(data["captions"]["style-a.png"], "my_artist_style, artist_brush, 银发少女, 雪地, 微笑")
        self.assertEqual(data["captions"]["style-b.png"], "my_artist_style, artist_brush, 黑发少年, 窗边, 看书")
        for caption in data["captions"].values():
            self.assertNotIn("厚涂", caption)
            self.assertNotIn("逆光", caption)
        disabled = self.post("prompts/preview", **dict(form, character_enabled=False)).json()
        self.assertEqual(disabled["common"], "")
        self.assertIn("厚涂", disabled["captions"]["style-a.png"])
        # A style preset only uses its own binding fields; stale character traits must not leak in.
        clean = self.post("prompts/preview", **dict(form, manual_prompt="", gender="女性", features="红色眼睛", mood="温柔")).json()
        self.assertEqual(clean["common"], "my_artist_style")
        self.assertNotIn("红色眼睛", clean["captions"]["style-a.png"])
        self.assertNotIn("温柔", clean["captions"]["style-a.png"])
        self.assertEqual(clean["captions"]["style-a.png"], "my_artist_style, 银发少女, 雪地, 微笑")
        # Excluding style words without a trigger is rejected with a clear client error.
        missing_trigger = self.post("prompts/preview", **dict(form, manual_prompt="", trigger_word="", fixed_traits="厚涂"))
        self.assertEqual(missing_trigger.status_code, 400)
        self.assertIn("画风触发词", missing_trigger.json()["detail"])

    def test_prefilled_style_anchor_is_merged_with_trigger_for_training(self):
        html = self.client.get("/").text
        script = self.client.get("/studio.js").text
        default_prompt = re.search(r'const DEFAULT_STYLE_ANCHOR_PROMPT = "([^"]+)";', script).group(1)
        self.assertIn(default_prompt, html)
        self.upload("anchor.png")
        self.post("captions/single", project="my_krea2_lora", filename="anchor.png", caption="少女站在樱花树下")
        form = {"project": "my_krea2_lora", "trigger_word": "my_artist_style", "preset": "style",
                "character_enabled": True, "manual_prompt": default_prompt, "fixed_traits": ""}
        data = self.post("prompts/preview", **form).json()
        self.assertEqual(data["common"], "my_artist_style, " + default_prompt)
        self.assertEqual(data["captions"]["anchor.png"], "my_artist_style, " + default_prompt + ", 少女站在樱花树下")
        cleared = self.post("prompts/preview", **dict(form, manual_prompt="")).json()
        self.assertEqual(cleared["common"], "my_artist_style")
        self.assertEqual(cleared["captions"]["anchor.png"], "my_artist_style, 少女站在樱花树下")

    def test_manual_schedule_and_legacy_sampling_are_preserved(self):
        plan = AppState(self.root).resolve_train_params(TrainPayload(
            preset="character", epochs=14, num_repeats=2, timestep_sampling="sigmoid",
            network_alpha=16, save_every_n_epochs=2,
        ))
        self.assertEqual((plan["epochs"], plan["num_repeats"], plan["save_every"]), (14, 2, 2))
        self.assertEqual((plan["ts"], plan["net_alpha"]), ("sigmoid", 16))

    def test_preflight_reports_exact_duplicates_without_removing_images(self):
        self.upload("first.png", "copy.png", "other.jpg")
        checks = self.post("validate_train", preset="anime").json()["checks"]
        warnings = [check["title"] for check in checks if check["level"] == "warn"]
        self.assertIn("发现 1 张完全重复的图片", warnings)
        self.assertIn("每张图的描述都一样", warnings)
        self.assertEqual(len(self.status()["images"]), 3)

    def test_image_names_and_caption_isolation(self):
        result = self.upload("图 #1.png", "图 #1.jpg", "图 #1.png")
        self.assertEqual(result["saved"], 3)
        names = [item["name"] for item in result["images"]]
        self.assertEqual(len({Path(name).stem for name in names}), 3)
        for img in result["images"]:
            self.assertEqual(self.client.get(img["url"]).status_code, 200)
        self.post("captions/single", project="my_krea2_lora", filename=names[0], caption="wildcat")
        self.post("captions/batch", trigger_word="cat")
        self.assertEqual(self.status()["images"][0]["caption"], "cat, wildcat")
        self.client.delete(result["images"][0]["url"])
        self.assertEqual(len(self.status()["images"]), 2)

    def test_anime_default_caption(self):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "red").save(buffer, "PNG")
        data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        result = self.post("upload_images", files=[{"name": "anime.png", "data_url": data}]).json()
        self.assertEqual(result["images"][0]["caption"], "masterpiece, best quality, anime illustration")
        self.post("captions/batch", overwrite=True)
        self.assertEqual(self.status()["images"][0]["caption"], "masterpiece, best quality, anime illustration")

    def test_reject_broken_images(self):
        result = self.post("upload_images", files=[{"name": "a.png", "data_url": "data:,YWJj"}])
        self.assertEqual(result.json()["skipped"], 1)

    def test_file_management_and_counts(self):
        for n in range(42):
            (self.gallery / f"第{n}张.png").touch()
        self.assertEqual(len(self.status()["gen_images"]), 42)
        name = "O'Brien #1.png"
        response = self.post("gen_images/rename", old_name="第0张.png", new_name="O'Brien #1.jpg")
        self.assertEqual(response.json()["name"], name)
        url = next(i["download_url"] for i in self.status()["gen_images"] if i["name"] == name)
        self.assertEqual(self.client.get(url).status_code, 200)
        result = self.post("gen_images/batch_delete", filenames=[name, name, "missing.png"])
        self.assertEqual(result.json()["deleted"], 1)
        self.assertEqual(self.client.delete(url.replace("download_gen_image", "gen_images")).status_code, 404)

    def test_lora_upload_and_rename(self):
        url = "/api/upload_lora?filename=test.safetensors"
        self.assertEqual(self.client.post(url, content=bytes(1024)).status_code, 400)
        self.assertEqual(self.client.post(url, content=tensor()).status_code, 200)
        self.assertEqual(self.client.post(url, content=tensor()).status_code, 409)
        self.assertEqual(self.status()["loras"][0]["id"], "uploaded:test.safetensors")
        self.client.delete("/api/loras/uploaded/test.safetensors")
        self.assertFalse(self.status()["loras"])
        (self.output / "one.safetensors").write_bytes(tensor())
        self.post("outputs/rename", old_name="one.safetensors", new_name="two")
        self.assertEqual(self.client.get("/api/download_lora/two.safetensors").content, tensor())

    def test_toml_and_saved_config(self):
        result = self.post("import_toml", text='output_name = "蓝色"\nblocks_to_swap = 0\nsave_state = false')
        self.assertEqual(result.json(), {"output_name": "蓝色", "blocks_to_swap": 0, "save_state": False})
        self.assertEqual(self.post("import_toml", text="x = ??").status_code, 400)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda i: self.post("configs/save", name=str(i), config={"seed": i}), range(9)))
        self.assertEqual(len(self.status()["saved_configs"]), 9)
        self.client.delete("/api/configs/4")
        self.assertNotIn("4", self.status()["saved_configs"])

    def test_damaged_config_retained(self):
        config = self.root / "config/krea2_easy_configs.json"
        config.write_text("invalid")
        self.assertEqual(self.post("configs/save", name="x", config={}).status_code, 409)
        self.assertEqual(config.read_text(), "invalid")

    def test_validation_and_failure_recovery(self):
        for data in ({"blocks_to_swap": 27}, {"blocks_to_swap": 1, "use_turbo_dit": True},
                     {"learning_rate": "0"}, {"learning_rate": "nan"}, {"seed": -1}):
            self.assertEqual(self.post("validate_train", **data).status_code, 400)
        self.assertFalse(self.post("validate_train").json()["ok"])
        self.assertEqual(self.post("start_train").status_code, 400)
        self.assertEqual(self.status()["train"]["state"], "idle")

    def test_model_file_validation(self):
        path = self.root / "model.safetensors"
        path.write_bytes(tensor()[:-1])
        self.assertFalse(complete(path))
        path.write_bytes(tensor())
        self.assertTrue(complete(path))
        Path(f"{path}.aria2").touch()
        self.assertFalse(complete(path))

    def test_tokenizer_copy(self):
        config = self.root / "tokenizer_config.json"
        config.write_text('{"extra_special_tokens": ["abc"]}')
        with local_tokenizer(self.root) as tmp:
            self.assertEqual(json.loads((tmp / config.name).read_text())["additional_special_tokens"], ["abc"])
        self.assertFalse(tmp.exists())
        self.assertIn("extra_special_tokens", config.read_text())

    def test_sequential_seeds(self):
        args = SimpleNamespace(seed=42, num_images=3)
        self.assertEqual(sequential(lambda a: [(a.seed, a.num_images)], args), [(42, 1), (43, 1), (44, 1)])

    def test_dynamic_fp8_and_existing_output(self):
        (self.output / "art.safetensors").touch()
        plan = AppState(self.root).resolve_train_params(TrainPayload(project="art", vram_mode="low_vram"))
        self.assertNotEqual(plan["output_name"], "art")
        self.assertTrue(plan["use_fp8"])
        self.assertIn("bf16", plan["dit_path"])
        self.assertEqual(plan["blocks_to_swap"], 12)

    def test_stop_during_startup(self):
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        self.upload("example.png")
        models = AppState(self.root).check_models()
        models["ready"] = True

        def pause(*args):
            entered.set()
            release.wait(5)

        with patch.object(AppState, "check_models", return_value=models), \
             patch.object(AppState, "missing_runtime", return_value=[]), \
             patch.object(AppState, "launch", pause):
            self.assertEqual(self.post("start_train").status_code, 200)
            self.assertTrue(entered.wait(2))
            self.assertEqual(len(self.status()["history"]), 1)
            self.assertEqual(self.post("generate", prompt="blue").status_code, 409)
            self.post("stop_train")
            self.assertEqual(self.post("start_train").status_code, 409)
            self.assertEqual(self.post("captions/batch").status_code, 409)
            release.set()
            for _ in range(100):
                if self.status()["train"]["state"] == "stopped":
                    break
                time.sleep(0.01)
            self.assertEqual(self.status()["train"]["state"], "stopped")
