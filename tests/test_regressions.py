"""回归测试：临时文件清理、边界输入和安装进度页容错。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui import epoch_control, install_view
from webui.app import create_app
from webui.chunks import Manifest, Uploads


class RegressionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)

    def test_install_progress_tolerates_missing_or_corrupt_files(self):
        self.assertEqual(
            install_view.report(self.root)["phase"], "正在准备安装环境"
        )
        phase = self.root / "phase"
        phase.write_text("正在下载模型")
        (self.root / "file").write_text("{broken")
        report = install_view.report(self.root)
        self.assertEqual(report["phase"], "正在下载模型")
        self.assertEqual(report["detail"], "正在准备…")
        (self.root / "file").write_text('["not", "an", "object"]')
        self.assertEqual(install_view.report(self.root)["phase"], "正在下载模型")

    def test_nonfinite_config_does_not_break_status_or_replace_original(self):
        for name, data in (
            ("krea2_hardware.json", '{"vram_mb":1e500}'),
            ("krea2_easy_history.json", '[{"config":{"value":NaN}}]'),
            ("krea2_easy_configs.json", '{"old":{"value":Infinity}}'),
        ):
            (self.root / "config" / name).write_text(data)
        self.assertEqual(self.client.get("/api/status").status_code, 200)
        url = "/api/configs/save"
        saved = self.root / "config/krea2_easy_configs.json"
        original = saved.read_bytes()
        self.assertEqual(self.client.post(url, json={"name":"new","config":{}}).status_code, 409)
        self.assertEqual(saved.read_bytes(), original)
        saved.write_text("{}")
        result = self.client.post(url, content=b'{"name":"new","config":{"v":1e500}}',
                                  headers={"Content-Type":"application/json"})
        self.assertEqual(result.status_code, 422)
        self.assertEqual(saved.read_text(), "{}")

    def test_upload_clear_removes_unfinished_part(self):
        uploads = Uploads(self.root)
        spec = Manifest(
            token="b" * 32, kind="lora", name="a.safetensors", size=8
        )
        item = uploads.begin(spec)
        item.path.write_bytes(b"1234")
        item.received = 4
        self.assertTrue(uploads.active())
        uploads.clear()
        self.assertFalse(item.path.exists())
        self.assertFalse(uploads.active())
        self.assertEqual(uploads.items, {})

    def test_empty_image_batch_delete_is_a_noop(self):
        project = self.root / "data/krea2_easy/x"
        project.mkdir(parents=True)
        manifest = project / "training_captions.jsonl"
        manifest.write_text("keep")
        res = self.client.post(
            "/api/images/batch_delete",
            json={"project": "x", "filenames": []},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"deleted": 0})
        self.assertTrue(manifest.exists())

    def test_progress_without_epoch_total_is_ignored(self):
        status = {}
        epoch_control.update_progress(status, "steps: 10%|█| 1/10 [00:01<00:09]")
        self.assertEqual(status, {})

    def test_gem_image_rename_accepts_uppercase_extension(self):
        folder = self.root / "output/Anima-Gem"
        folder.mkdir(parents=True)
        (folder / "verify-v1_1_.png").write_bytes(b"png")
        with patch("webui.gem_backend.configured", return_value={"comfy": str(self.root)}):
            res = self.client.post(
                "/api/gem/images/rename",
                json={"old_name": "verify-v1_1_.png", "new_name": "新名字.PNG"},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["name"], "新名字--verify-v1_1_.png")
        self.assertTrue((folder / res.json()["name"]).is_file())


if __name__ == "__main__":
    unittest.main()
