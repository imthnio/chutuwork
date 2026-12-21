"""Offline release checks for the scheduled Anima-Gem updater."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import update_anima_gem as sync
from webui import gem_setup


class AnimaUpdateTests(unittest.TestCase):
    def test_select_latest_numeric_stable_release(self):
        def item(version):
            return {
                "rfilename": f"Anima-Gem-2.9B-v{version}.safetensors",
                "size": 20,
                "lfs": {"size": 20, "sha256": "a" * 64},
            }

        files = [item(v) for v in ("9", "10.10", "10.2", "11-beta", "11-fp8")]
        files += [
            {"rfilename": "other/Anima-Gem-2.9B-v12.safetensors"},
            {"rfilename": "Anima-Gem-3.8B-v15.safetensors"},
        ]
        self.assertEqual(sync.latest(files)[0], item("10.10")["rfilename"])
        files[1]["lfs"]["sha256"] = "invalid"
        with self.assertRaises(ValueError):
            sync.latest(files)

    def test_no_downgrades_or_silent_replacements(self):
        current = gem_setup.FILES[0][1:]
        self.assertFalse(sync.update(sync.ROOT, current, current))
        for name in (current[0], "Anima-Gem-2.9B-v1.safetensors"):
            with self.assertRaises(ValueError):
                sync.update(sync.ROOT, current, (name, 20, "a" * 64))

    def test_reject_incompatible_or_truncated_header(self):
        for data in (b"", (2).to_bytes(8, "little") + b"{}"):
            with self.assertRaises(ValueError):
                sync.verify_header(data, 20)

    def check_references(self, root, filename):
        graph = json.loads((root / "webui/gem_workflow.json").read_text())
        nodes = {node["id"]: node for node in graph["nodes"]}
        version = Path(filename).stem.rsplit("-", 1)[1]
        label = "Anima-Gem 2.9B · " + version
        self.assertEqual(nodes[1]["widgets_values"][0], filename)
        self.assertEqual(nodes[1]["title"], label)
        self.assertEqual(
            nodes[9]["widgets_values"][0], "Anima-Gem/Anima-Gem-" + version
        )
        self.assertGreaterEqual((root / "webui/index.html").read_text().count(label), 3)
        self.assertIn(filename, (root / "README.md").read_text())

    def test_release_updates_all_references(self):
        current = gem_setup.FILES[0][1:]
        self.check_references(sync.ROOT, current[0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "webui").mkdir()
            for file in (
                "webui/gem_setup.py",
                "webui/gem_workflow.json",
                "webui/index.html",
                "README.md",
            ):
                shutil.copyfile(sync.ROOT / file, root / file)
            name = Path(current[0]).stem + ".1.safetensors"
            release = (name, current[1] + 1, "b" * 64)
            self.assertTrue(sync.update(root, current, release))
            self.check_references(root, name)
            setup = (root / "webui/gem_setup.py").read_text()
            compile(setup, "gem_setup.py", "exec")
            for value in release:
                self.assertIn(str(value), setup)
