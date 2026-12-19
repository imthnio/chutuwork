"""Per-image prompts stay attached through restarts, renames and batch operations."""

import io
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

from fastapi.testclient import TestClient

from webui.app import create_app
from webui.gallery import publish_image, read_prompt, record_path, save_prompt


class GalleryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.gallery = self.root / "output_images"
        self.src = self.root / "20261218-045335-749_0.png"
        self.src.write_bytes(b"image bytes")
        self.target = self.gallery / self.src.name

    def test_persistent_prompt_and_rename(self):
        text = "snow7, 雪林\n蓝眼睛, <illustration>"
        publish_image(self.src, self.target, text, caption="illustration", negative="blur")
        renamed = "O'Brien #雪.png"
        res = self.client.post("/api/gen_images/rename", json={"old_name": self.src.name, "new_name": renamed})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(record_path(self.target).exists())
        with closing(TestClient(create_app(self.root))) as restarted:
            url = "/api/gen_images/" + quote(renamed)
            result = restarted.get(url + "/prompt")
            self.assertEqual(result.headers["cache-control"], "no-store")
            self.assertEqual(
                result.json(),
                {"prompt": text, "seed": 0, "negative_prompt": "blur", "reference_caption": "illustration"},
            )
            self.assertEqual(restarted.get(url).content, self.src.read_bytes())
            archive = restarted.post("/api/gen_images/zip", json={"filenames": [renamed]})
            with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
                self.assertEqual(z.namelist(), [renamed])
            restarted.delete(url)
            self.assertEqual(restarted.get(url + "/prompt").status_code, 404)
            self.assertEqual(list(self.gallery.iterdir()), [])

    def test_old_replaced_and_unreadable(self):
        self.target.write_bytes(b"old")
        url = "/api/gen_images/" + self.target.name + "/prompt"
        self.assertIsNone(self.client.get(url).json())
        save_prompt(self.target, "old prompt")
        self.target.write_bytes(b"new")
        self.assertIsNone(self.client.get(url).json())
        record_path(self.target).write_text("bad")
        self.assertIsNone(self.client.get(url).json())
        record_path(self.target).unlink()
        record_path(self.target).symlink_to(self.src)
        self.assertIsNone(self.client.get(url).json())

    def test_batch_and_collision(self):
        publish_image(self.src, self.target, "first")
        with self.assertRaises(FileExistsError):
            publish_image(self.src, self.target, "wrong")
        other = self.gallery / "B.png"
        other.write_bytes(b"another")
        save_prompt(other, "second")
        self.assertEqual(read_prompt(self.target)["prompt"], "first")
        self.assertEqual(read_prompt(other)["prompt"], "second")
        self.assertEqual(len(self.client.get("/api/status").json()["gen_images"]), 2)
        res = self.client.post("/api/gen_images/batch_delete", json={"filenames": [self.target.name, other.name]})
        self.assertEqual(res.json()["deleted"], 2)
        self.assertEqual(list(self.gallery.iterdir()), [])

    def test_failed_rename_preserves_record(self):
        publish_image(self.src, self.target, "first")
        move = Path.rename

        def fail_image(path, destination):
            if path == self.target:
                raise OSError("failed")
            return move(path, destination)

        with self.assertLogs("webui.app", level="ERROR"), patch.object(Path, "rename", fail_image):
            result = self.client.post(
                "/api/gen_images/rename", json={"old_name": self.target.name, "new_name": "B"}
            )
        self.assertEqual(result.status_code, 500)
        self.assertEqual(read_prompt(self.target)["prompt"], "first")
        self.assertFalse(record_path(self.gallery / "B.png").exists())
