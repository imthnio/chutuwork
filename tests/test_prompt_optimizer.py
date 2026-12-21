import unittest

from fastapi.testclient import TestClient

from webui.app import create_app
from webui.prompt_optimizer import KREA_DEFAULT_STYLE, optimize_prompt


class PromptOptimizerTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.client = TestClient(create_app(Path(tmp.name)))
        self.addCleanup(self.client.close)

    def post(self, **payload):
        response = self.client.post("/api/prompt/optimize", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_krea_chinese_to_english_with_default_dreamy_style(self):
        data = self.post(prompt="银发红瞳的少女站在雪地里，黄昏，逆光，微笑", target="krea")
        self.assertEqual((data["target_label"], data["source_language"], data["output_language"]), ("Krea 2", "zh", "en"))
        out = data["optimized"]
        for tag in ("1girl", "silver hair", "red eyes", "snow", "sunset", "backlighting", "smile"):
            self.assertIn(tag, out)
        self.assertIn(KREA_DEFAULT_STYLE, out)
        self.assertIn("ultra-fine colored lineart", out)
        self.assertIn("warm reddish-brown contour outlines", out)
        self.assertIn("soft bloom", out)
        self.assertIn("warm pink subsurface scattering", out)
        self.assertIn("creamy warm golden", out)
        # Idempotent: clicking twice must not duplicate the style block.
        again = optimize_prompt(out, "krea")["optimized"]
        self.assertEqual(again.count("ultra-fine colored lineart"), 1)
        self.assertEqual(again.count("masterpiece"), 1)

    def test_krea_keeps_explicit_non_anime_style(self):
        data = optimize_prompt("a white cat by the window, morning light, watercolor", "krea")
        self.assertIn("watercolor", data["optimized"])
        self.assertNotIn("ultra-fine colored lineart", data["optimized"])

    def test_gem_translates_to_danbooru_tags_and_keeps_artist_weight(self):
        data = self.post(prompt="(@ebifurya:1.2), 银色长发少女，红瞳，白色连衣裙，站在樱花树下，微笑，逆光，8K", target="gem")
        out = data["optimized"]
        self.assertEqual((data["target_label"], data["output_language"]), ("Anima-Gem", "en"))
        for tag in ("@ebifurya", "1girl", "long silver hair", "red eyes", "white dress", "standing", "cherry blossoms", "smile", "backlighting", "8k"):
            self.assertIn(tag, out.lower())
        self.assertEqual(out.lower().count("1girl"), 1)
        self.assertNotIn("。", out)
        self.assertNotIn("，", out)

    def test_gem_accepts_english_and_reports_unknown_chinese(self):
        english = self.post(prompt="masterpiece, 1 girl, silver hair, silver hair, red eyes", target="gem")
        self.assertEqual(english["optimized"], "masterpiece, 1girl, silver hair, red eyes")
        mixed = self.post(prompt="少女站在雪地里，手拿一个超次元螺旋桨", target="gem")
        self.assertTrue(mixed["unknown"])
        self.assertIn("1girl", mixed["optimized"])
        self.assertIn("超次元螺旋桨", "".join(mixed["unknown"]))
        self.assertIn("未收录", mixed["summary"])

    def test_h3_storyboards_keep_language_and_complete_missing_beats(self):
        zh = self.post(prompt="银发少女在雪地里回头微笑", target="h3")
        self.assertEqual(zh["output_language"], "zh")
        for part in ("银发少女在雪地里回头微笑", "镜头运动平稳", "光影层次清晰", "动作连贯流畅", "环境音", "无对白", "无字幕"):
            self.assertIn(part, zh["optimized"])
        en = self.post(prompt="A silver-haired girl turns and smiles in the snow", target="h3")
        self.assertEqual(en["output_language"], "en")
        for part in ("A silver-haired girl turns and smiles in the snow", "camera moves smoothly", "cinematic lighting", "Consistent character design", "ambient sound", "No dialogue", "No subtitles"):
            self.assertIn(part, en["optimized"])
        complete = "镜头缓缓推近，暖金色逆光，少女回头微笑，角色外观保持一致、动作连贯流畅，风声与脚步声明晰，无对白，无字幕。"
        self.assertEqual(self.post(prompt=complete, target="h3")["optimized"], complete)

    def test_optimizer_asset_and_buttons_exist_for_every_model(self):
        script = self.client.get("/prompt-optimizer.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("/api/prompt/optimize", script.text)
        html = self.client.get("/").text
        for button in ('id="genOptimize"', 'id="gemOptimize"', 'id="h3Optimize"'):
            self.assertIn(button, html)
        self.assertIn('src="/prompt-optimizer.js"', html)
        self.assertEqual(self.client.post("/api/prompt/optimize", json={"prompt": "   ", "target": "krea"}).status_code, 400)
        self.assertEqual(self.client.post("/api/prompt/optimize", json={"prompt": "", "target": "krea"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
