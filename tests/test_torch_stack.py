import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webui import torch_stack


class WheelTests(unittest.TestCase):
    def test_wheel_validation_and_reuse(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch_stack.subprocess, "run") as run,
        ):
            cache = Path(tmp)
            spec = "torch-2.8.0"

            def download(args, **_):
                out = next(v[6:] for v in args if v.startswith("--out="))
                (cache / out).write_bytes(b"test")

            run.side_effect = download
            with self.assertRaises(ValueError):
                torch_stack.fetch(cache, spec, "bad")
            self.assertFalse(list(cache.glob("*.whl")))
            digest = hashlib.sha256(b"test").hexdigest()
            wheel = torch_stack.fetch(cache, spec, digest)
            self.assertEqual(torch_stack.fetch(cache, spec, digest), wheel)
            self.assertEqual(run.call_count, 2)

    def test_skip_installed(self):
        pinned = {"torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128"}
        with patch.object(torch_stack, "version", side_effect=pinned.__getitem__):
            self.assertTrue(torch_stack.install("2.8.0", "unused", False))
