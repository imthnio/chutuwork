"""Retries and partial transfers use isolated Studio data."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from webui.app import create_app
from webui.chunks import PART


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.base = "/api/uploads/" + "a" * 32
        self.spec: dict[str, object] = {"name":"角色.safetensors", "kind":"lora", "token":"a" * 32}
        header = json.dumps({"a": {"data_offsets": [0, 2048]}}).encode()
        self.data = len(header).to_bytes(8, "little") + header + bytes(2048)

    def start(self):
        return self.client.post("/api/uploads/begin", json=dict(self.spec, size=len(self.data)))

    def part(self, offset, data):
        return self.client.post(f"{self.base}/part?offset={offset}", content=data,
                                headers={"Content-Type": "application/octet-stream"})

    def finish(self):
        return self.client.post(self.base + "/finish", json={})

    def test_update_waits_for_upload(self):
        self.assertEqual(self.client.get("/api/update-status").status_code, 204)
        self.start()
        self.assertEqual(self.client.get("/api/update-status").status_code, 409)
        self.client.delete(self.base)
        self.assertEqual(self.client.get("/api/update-status").status_code, 204)

    def test_uppercase_lora_checked_and_listed(self):
        self.spec.update(kind="h3_lora", name="Hero.SAFETENSORS")
        self.start()
        self.part(0, bytes(len(self.data)))
        self.assertEqual(self.finish().status_code, 400)
        self.client.delete(self.base)
        self.start()
        self.part(0, self.data)
        self.assertEqual(self.finish().status_code, 200)
        self.assertIn(self.spec["name"], self.client.get("/api/h3/status").json()["loras"])

    def test_ack_replay_and_commit(self):
        self.assertEqual(self.start().json()["received"], 0)
        self.assertEqual(self.part(0, self.data[:512]).json()["received"], 512)
        self.assertEqual(self.start().json()["received"], 512)
        self.assertEqual(self.part(0, self.data[:512]).json()["received"], 512)
        self.assertEqual(self.part(0, b"wrong").status_code, 409)
        self.assertEqual(self.part(513, self.data[513:]).status_code, 409)
        self.assertEqual(self.finish().status_code, 409)
        self.assertEqual(self.client.get("/api/status").json()["loras"], [])
        self.assertEqual(self.part(512, self.data[512:]).json()["received"], len(self.data))
        for _ in range(2):
            self.assertEqual(self.finish().json()["id"], "uploaded:角色.safetensors")
        self.assertEqual((self.root / "loras_uploaded/角色.safetensors").read_bytes(), self.data)
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.client.get("/api/privacy/preview").json()["count"], 1)

    def test_invalid_and_abandoned(self):
        self.spec["token"] = "../" + "a" * 29
        self.assertEqual(self.start().status_code, 400)
        self.spec["token"] = "a" * 32
        self.start()
        self.assertEqual(self.part(0, bytes(PART + 1)).status_code, 413)
        self.part(0, bytes(len(self.data)))
        self.assertEqual(self.finish().status_code, 400)
        self.assertEqual(self.client.get("/api/privacy/preview").status_code, 409)
        self.client.delete(self.base)
        self.assertEqual(self.client.get("/api/privacy/preview").json()["count"], 0)
        self.start()
        self.part(0, self.data[:512])
        with patch("webui.chunks.TTL", -1):
            self.assertEqual(self.client.get("/api/privacy/preview").json()["count"], 0)
        self.assertEqual(self.finish().status_code, 410)

    def test_image_receipt_and_caption(self):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, "PNG")
        self.data = buf.getvalue()
        self.spec.update(kind="image", name="图.png", project="alice", trigger="示例")
        self.start()
        self.part(0, self.data)
        self.assertEqual(self.finish().json()["saved"], 1)
        self.assertEqual(self.finish().json()["name"], "图.png")
        folder = self.root / "data/krea2_easy/alice/img"
        self.assertEqual(len(list(folder.iterdir())), 2)
        self.assertEqual((folder / "图.png").read_bytes(), self.data)
        self.assertEqual((folder / "图.txt").read_text(), "示例")

    def test_filename_caption_uses_original_name_before_numbering(self):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, "PNG")
        self.data = buf.getvalue()
        self.spec.update(kind="image", name="女生.微笑.PNG", project="alice", trigger="sora")
        folder = self.root / "data/krea2_easy/alice/img"
        for token, enabled, expected in (("a", False, "sora"), ("b", True, "sora, 女生.微笑")):
            self.spec.update(token=token * 32, caption_from_filename=enabled)
            self.base = "/api/uploads/" + token * 32
            self.start()
            self.part(0, self.data)
            result = self.finish().json()
            self.assertEqual((folder / result["name"]).with_suffix(".txt").read_text(), expected)
        self.assertEqual((folder / "女生.微笑.txt").read_text(), "sora")

    def test_download_version_and_single_request(self):
        path = self.root / "output/test.safetensors"
        path.write_bytes(self.data)
        url = "/api/download_lora/test.safetensors"
        with patch("webui.chunks.PART", 256):
            first = self.client.get(url + "?start=0")
            self.assertEqual(first.content, self.data[:1024])
            tag = first.headers["x-file-version"]
            self.assertEqual(first.headers["x-file-size"], str(len(self.data)))
            part = f"{url}?start=1024&version={tag}"
            self.assertEqual(self.client.get(part).content, self.data[1024:2048])
            self.assertEqual(self.client.get(url).content, self.data)
            path.write_bytes(self.data + b"changed")
            self.assertEqual(self.client.get(part).status_code, 409)
