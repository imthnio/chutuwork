import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webui import shared_models as shared


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        self.pool = self.root / "provider/pool"
        self.pool.mkdir(parents=True)
        self.target = self.root / "instance/krea2"

    def test_unknown_mount(self):
        result = set(
            shared.mount_roots(
                [
                    r"1 0 0:1 / /vendor/Model\040Library ro,nosuid - fuse demo ro",
                    "2 1 0:2 / /vendor/custom ro - nfs provider ro",
                    "3 2 0:3 / /volume rw - nfs provider rw",
                    "4 3 0:4 / /proc/xyz ro - proc proc ro",
                    "5 4 0:5 / / ro - ext4 root ro",
                ]
            )
        )
        self.assertIn(Path("/vendor/Model Library"), result)
        self.assertIn(Path("/vendor/custom"), result)
        self.assertIn(Path("/volume/models"), result)
        self.assertNotIn(Path("/proc/xyz"), result)
        self.assertNotIn(Path("/"), result)

    def test_missing_and_partial(self):
        self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
        src = self.pool / "some-provider/Krea-2-Raw/raw.safetensors"
        src.parent.mkdir(parents=True)
        header = json.dumps({"weight": {"data_offsets": [0, 3]}}).encode()
        src.write_bytes(len(header).to_bytes(8, "little") + header + b"abc")
        self.assertFalse(shared.matches(src, shared.RAW))
        with (
            patch.dict(shared.SIZES, {shared.RAW: (src.stat().st_size,)}),
            patch.dict(
                shared.FIRST_TENSOR, {shared.RAW: hashlib.sha256(b"abc").hexdigest()}
            ),
        ):
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 1)
            self.assertTrue((self.target / shared.RAW).samefile(src))
            self.assertFalse((self.target / shared.TEXT).exists())
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
            (self.target / shared.RAW).unlink()
            (self.target / shared.RAW).write_bytes(b"keep")
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
            self.assertEqual((self.target / shared.RAW).read_bytes(), b"keep")

    def test_krea_vae_comfy_and_diffusers_layouts(self):
        for name, key in (
            ("qwen_image_vae.safetensors", "decoder.conv1.weight"),
            ("diffusion_pytorch_model.safetensors", "decoder.conv_in.weight"),
        ):
            src = self.pool / name
            for channels in (8, 16):
                with self.subTest(name=name, channels=channels):
                    tensor = {"shape": [384, channels, 3, 3, 3], "data_offsets": [0, 3]}
                    header = json.dumps({key: tensor}).encode()
                    src.write_bytes(len(header).to_bytes(8, "little") + header + b"abc")
                    with patch.dict(shared.SIZES, {shared.VAE: (src.stat().st_size,)}):
                        self.assertEqual(shared.matches(src, shared.VAE), channels == 16)

    def test_explicit_and_no_recursive_links(self):
        folder = self.pool / "shared/split_files/text_encoders"
        folder.mkdir(parents=True)
        asset = folder / "qwen_3_06b_base.safetensors"
        asset.touch()
        (folder / "loop").symlink_to(self.pool)
        with patch.dict("os.environ", {"KREA2_MODEL_ROOTS": str(self.pool)}):
            self.assertEqual(next(shared.find_files([asset.name])), asset)
        self.assertEqual(list(shared.find_files([asset.name], [self.pool])), [asset])
