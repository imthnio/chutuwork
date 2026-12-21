"""Model progress tests use temporary files and never contact a model hub."""

import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui.app import AppState, create_app
from webui.transfers import ModelTransfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = AppState(self.root).check_models()
        self.job = ModelTransfer(self.models, both=False, turbo=False)
        self.part = self.root / "krea2_raw_bf16.safetensors.part"
        self.start = f"[下载][hub] example -> {self.part}"

    @patch("webui.transfers.time.monotonic")
    def test_sparse_aria_stall_and_retry(self, now):
        now.return_value = 10
        with self.part.open("wb") as file:
            file.truncate(2097152)
        self.job.feed(self.start)
        self.assertTrue(self.job.feed("[#1faa80 475136B/2097152B(22%) CN:1 DL:237212B ETA:6s]"))
        self.assertEqual(self.job.snapshot(), {
            "name": "krea2_raw_bf16.safetensors", "loaded": 475136, "total": 2097152,
            "speed": 237212, "later_bytes": 0,
        })
        now.return_value += 6
        self.assertEqual(self.job.snapshot()["speed"], 0)
        self.job.feed(self.start)
        self.assertEqual(self.job.snapshot()["loaded"], 0)
        self.assertEqual(self.job.snapshot()["total"], 0)

    @patch("webui.transfers.time.monotonic")
    def test_curl_resume_and_unknown_length(self, now):
        now.return_value = 1
        self.job.feed(self.start)
        self.job.feed("KREA_CURL 1024")
        self.assertEqual(self.job.snapshot()["total"], 0)
        self.job.feed("KREA_LENGTH 4096")
        self.part.write_bytes(bytes(3072))
        now.return_value += 2
        self.assertTrue(self.job.feed(" 50 4096 50 2048 0 0 1024 0 0:00:04 0:00:02 0:00:02 1024"))
        snap = self.job.snapshot()
        self.assertEqual((snap["loaded"], snap["total"], snap["speed"]), (3072, 5120, 1024))
        self.job.feed("KREA_CURL 3072")
        self.assertEqual(self.job.snapshot()["speed"], 0)
        self.assertEqual(self.job.snapshot()["total"], 0)

    def test_pending_only_counts_later_missing_models(self):
        job = ModelTransfer(self.models, both=False, turbo=True)
        job.feed(self.start)
        self.assertGreater(job.snapshot()["later_bytes"], 0)
        self.models["turbo_bf16"]["exists"] = True
        job = ModelTransfer(self.models, both=False, turbo=True)
        job.feed(self.start)
        self.assertEqual(job.snapshot()["later_bytes"], 0)

    def test_variant_and_pending_sizes(self):
        job = ModelTransfer(self.models, both=False, turbo=True, fp8_only=True)
        self.assertEqual(job.pending["krea2_turbo_fp8_scaled.safetensors"], 13141730784)
        self.assertNotIn("krea2_raw_bf16.safetensors", job.pending)
        self.assertNotIn("krea2_turbo_bf16.safetensors", job.pending)
        script = self.root / "krea2_easy_scripts/download_models.sh"
        script.parent.mkdir(exist_ok=True)
        script.write_text('echo "$1 $2" > args')
        with closing(TestClient(create_app(self.root))) as client, patch("webui.app.subprocess.Popen") as popen:
            response = client.post("/api/download_models", json={"variant": "bad"})
            self.assertEqual(response.status_code, 422)
            popen.assert_not_called()
            with patch.object(AppState, "run_worker", lambda self, kind, worker: worker()):
                popen.return_value.wait.return_value = 0
                response = client.post("/api/download_models", json={"variant": "fp8", "include_turbo": True})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(popen.call_args.args[0][-2:], ["fp8", "1"])

    def test_download_worker_reports_while_running_then_clears(self):
        script = self.root / "krea2_easy_scripts/download_models.sh"
        script.parent.mkdir(exist_ok=True)
        Path(self.models["models_dir"]).mkdir(parents=True, exist_ok=True)
        script.write_text(
            "echo '[下载][test] example -> model.part'\n"
            "echo '[#abcd12 400B/1000B(40%) CN:1 DL:200B ETA:3s]'\n"
            'for i in {1..100}; do test -f "$KREA2_MODELS_DIR/end" && exit 0; sleep 0.05; done\n'
            "exit 1\n"
        )
        with closing(TestClient(create_app(self.root))) as client:
            response = client.post("/api/download_models", json={})
            self.assertEqual(response.status_code, 200)
            for _ in range(100):
                dl = client.get("/api/status").json()["download"]
                if (dl.get("transfer") or {}).get("loaded") == 400:
                    break
                time.sleep(0.02)
            self.assertEqual(dl["state"], "running")
            self.assertEqual(dl["transfer"]["speed"], 200)
            self.assertNotIn("DL:", str(dl["logs"]))
            (Path(self.models["models_dir"]) / "end").touch()
            for _ in range(100):
                dl = client.get("/api/status").json()["download"]
                if dl["state"] != "running":
                    break
                time.sleep(0.02)
            self.assertEqual(dl["state"], "done")
            self.assertNotIn("transfer", dl)
