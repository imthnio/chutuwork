"""Integration checks with isolated Studio directories, no GPU required."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from webui.app import Adapter, AppState, create_app
from webui.epoch_control import enable_epoch_stop, update_progress


class SampleTrainer:
    def train(self, args):
        num_train_epochs = 4
        epoch_to_start = 0
        metadata = {}
        network = ckpt_name = None
        global_step = 0

        def save_model(_name, _model, steps, epochs):
            args["result"] = steps, epochs, metadata.get("ss_num_epochs")

        for epoch in range(epoch_to_start, num_train_epochs):
            global_step += 3
            if epoch == 1:
                args["flag"].write_text("2")
        save_model(ckpt_name, network, global_step, num_train_epochs)


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.state = AppState(self.root)

    def test_epoch_and_eta(self):
        t = {}
        update_progress(t, "epoch 7/16")
        update_progress(t, "steps:  39%|██    | 618/1600 [30:54<49:06, 3.00s/it]")
        self.assertEqual(t["epoch_progress"], 18)
        self.assertEqual(t["eta_seconds"], 2946)
        self.assertEqual(t["epoch_seconds"], 246)
        self.assertEqual(t["progress"], 50)
        update_progress(t, "steps: 100%|██| 1600/1600 [1:20:00<00:00, 3.00s/it]")
        self.assertEqual(t["eta_seconds"], 0)

    def test_finish_epoch(self):
        args = {"flag": self.root / "stop"}
        self.assertTrue(enable_epoch_stop(SampleTrainer, args["flag"]))
        SampleTrainer().train(args)
        self.assertEqual(args["result"], (6, 2, "2"))
        self.assertEqual(self.client.post("/api/finish_epoch", json={"epoch": 2}).status_code, 409)

    def test_archive_and_training_selection(self):
        gallery = self.state.gen_output_dir
        project = self.state.project_img_dir("alice", create=True)
        for f in ["a.png", "b.jpg", "c.png"]:
            (gallery / f).write_bytes(f.encode())
            (project / f).touch()
            (project / f).with_suffix(".txt").touch()
        cache = project.parent / "cache"
        cache.mkdir()
        for name in ["a_0320x1019_kr2", "a_kr2_te", "aa_kr2_te", "b_kr2_te"]:
            (cache / (name + ".safetensors")).touch()
        selection = {"filenames": ["c.png", "a.png", "c.png"], "project": "alice"}
        res = self.client.post("/api/gen_images/zip", json=selection)
        with zipfile.ZipFile(io.BytesIO(res.content)) as archive:
            self.assertEqual(archive.namelist(), ["c.png", "a.png"])
            self.assertEqual(archive.read("a.png"), b"a.png")
        self.assertEqual(self.client.post("/api/images/batch_delete", json=selection).json()["deleted"], 2)
        self.assertEqual({p.name for p in project.iterdir()}, {"b.jpg", "b.txt"})
        self.assertEqual({p.stem for p in cache.iterdir()}, {"aa_kr2_te", "b_kr2_te"})
        selection["filenames"] = ["b.jpg", "../c.png"]
        for url in ("/api/gen_images/zip", "/api/images/batch_delete"):
            self.assertEqual(self.client.post(url, json=selection).status_code, 400)
        self.assertTrue((project / "b.jpg").exists())

    def test_stack_and_uploaded_files(self):
        state = self.state
        paths = [state.output_dir / "a.safetensors", state.custom_loras_dir / "b.safetensors",
                 state.custom_loras_dir / "style.safetensors"]
        for path in paths:
            path.write_bytes(b"test")
        adapters = [Adapter(id="output:a.safetensors"), Adapter(id="uploaded:b.safetensors", strength=.7),
                    Adapter(id="uploaded:style.safetensors", strength=.45)]
        with patch("webui.app.complete", return_value=True):
            self.assertEqual(state.adapter_args(adapters),
                             ["--lora_weight", *map(str, paths), "--lora_multiplier", "0.8", "0.7", "0.45"])
            with self.assertRaises(HTTPException):
                state.adapter_args(adapters * 2)
        self.assertEqual(self.client.get("/api/download_uploaded/b.safetensors").content, b"test")
        self.assertEqual(self.client.post("/api/uploaded/rename", json={
            "old_name": paths[1].name, "new_name": "new"}).status_code, 200)
        result = self.client.post("/api/uploaded/batch_delete", json={
            "filenames": ["new.safetensors", "style.safetensors"]})
        self.assertEqual(result.json()["deleted"], 2)
        self.assertTrue(paths[0].exists())

    def test_privacy_scope_and_confirmation(self):
        s = self.state
        s.models_dir.mkdir(parents=True)
        kept = [s.models_dir / "model.safetensors", s.config_dir / "krea2_hardware.json",
                s.output_dir / "notes.md", self.root / "private.png"]
        private = [s.output_dir / "x.safetensors", s.output_dir / "x-000004-state" / "optimizer.bin",
                   s.output_dir / "sample" / "x.png", s.custom_loras_dir / "a.safetensors", s.history_file,
                   s.saved_configs_file, s.gen_output_dir / "a.png", s.datasets_root / "one/img/a.txt",
                   s.datasets_root / "two/img/b.png", s.datasets_root / "two/cache/b_kr2.safetensors"]
        for path in kept + private:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        link = s.datasets_root / "link"
        link.symlink_to(s.models_dir)
        preview = "/api/privacy/preview"
        clear = "/api/privacy/clear"
        self.assertEqual(self.client.get(preview).status_code, 409)
        link.unlink()
        data = self.client.get(preview).json()
        self.assertEqual(data["count"], len(private))
        body = {"token": data["token"]}
        self.assertEqual(self.client.post(clear, json=body).status_code, 400)
        body["confirm"] = "清除隐私"
        private[0].write_text("changed")
        self.assertEqual(self.client.post(clear, json=body).status_code, 409)
        self.assertTrue(all(f.exists() for f in private))
        body["token"] = self.client.get(preview).json()["token"]
        with patch.object(AppState, "busy", return_value=True):
            self.assertEqual(self.client.post(clear, json=body).status_code, 409)
        self.assertEqual(self.client.post(clear, json=body).json()["deleted"], len(private))
        self.assertTrue(all(f.exists() for f in kept))
        self.assertFalse(any(f.exists() for f in private))
        self.assertEqual(self.client.get(preview).json()["count"], 0)
