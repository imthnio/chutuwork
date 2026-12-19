"""资源读数和模型存储位置只用临时目录或模拟数据验证。"""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui.app import create_app, model_storage
from webui.resource_usage import GpuMonitor, cpu_capacity, disk_usage, memory_usage


class ResourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @patch("webui.resource_usage.shutil.disk_usage")
    def test_disk_updates_with_static_install_report(self, usage):
        with closing(TestClient(create_app(self.root))) as client:
            (self.root / "config/krea2_hardware.json").write_text(
                '{"gpu_name":"GPU","vram_mb":30000,"disk_free_gb":999}'
            )
            for gb in (15, 2, 0):
                usage.return_value = SimpleNamespace(total=30 * 1024**3, free=gb * 1024**3)
                status = client.get("/api/status").json()
                disks = status["resources"]["disks"]
                self.assertEqual(status["hardware"]["disk_free_gb"], gb)
                self.assertEqual(disks[0]["free"], gb * 1024**3)
                self.assertIn("models", disks[0]["roles"])
                self.assertIn("dataset", disks[0]["roles"])
                self.assertIn("outputs", disks[0]["roles"])

    def test_model_directory_follows_links_and_handles_unavailable_disk(self):
        target = self.root / "data"
        target.mkdir()
        link = self.root / "sd-models"
        link.symlink_to(target)
        with patch("webui.resource_usage.shutil.disk_usage", side_effect=OSError) as usage:
            disk = disk_usage({"models": link / "krea2"})[0]
            usage.assert_called_once_with(target.resolve())
            self.assertIsNone(disk["free"])

    @patch("webui.resource_usage.psutil.virtual_memory")
    def test_container_limits(self, memory):
        memory.return_value = SimpleNamespace(total=500, available=400)
        (self.root / "memory.max").write_text("62")
        (self.root / "memory.current").write_text("36")
        (self.root / "memory.stat").write_text("inactive_file 30\nanon 6\n")
        (self.root / "cpu.max").write_text("150000 100000")
        self.assertEqual(memory_usage(self.root), {"free": 56, "total": 62})
        self.assertEqual(cpu_capacity(self.root), 1.5)
        (self.root / "memory.max").write_text("max")
        self.assertEqual(memory_usage(self.root), {"free": 400, "total": 500})

    @patch("webui.resource_usage.subprocess.check_output")
    def test_gpu_zero_free_unknown_and_cached_samples(self, command):
        command.return_value = "GPU, 32760, 0, 100\n"
        gpu = GpuMonitor()
        self.assertEqual(gpu.read()["free"], 0)
        self.assertEqual(gpu.read()["load"], 100)
        self.assertEqual(command.call_count, 1)
        command.side_effect = FileNotFoundError()
        self.assertIsNone(GpuMonitor().read())

    def test_public_candidate_local_copy_and_invalid_link(self):
        public = self.root / "public"
        target = public / "krea/Krea-2-Turbo/turbo.safetensors"
        target.parent.mkdir(parents=True)
        local = self.root / "krea2_turbo_bf16.safetensors"
        private = self.root / "private.safetensors"
        header = json.dumps({"w": {"data_offsets": [0, 2]}}).encode()
        with patch("webui.app.PUBLIC_ROOT", public.resolve()):
            self.assertEqual(model_storage(local, False, 1), "download")
            target.write_bytes(len(header).to_bytes(8, "little") + header + bytes(2))
            self.assertEqual(model_storage(local, False, 1), "public_available")
            local.symlink_to(target)
            self.assertEqual(model_storage(local, True, 1), "public")
            private.write_bytes(target.read_bytes())
            self.assertEqual(model_storage(private, True, 1), "local")
            local.unlink()
            local.symlink_to(private)
            self.assertEqual(model_storage(local, True, 1), "local")
            private.unlink()
            self.assertEqual(model_storage(local, False, 1), "broken_link")
